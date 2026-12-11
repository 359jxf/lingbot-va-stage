"""Encode graph-defined recovery stages from converted LeRobot RGB videos."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import pyarrow.parquet as pq
import torch

from wan_va.configs import VA_CONFIGS
from wan_va.modules.utils import load_text_encoder, load_tokenizer, load_vae
from wan_va.stage_condition import encode_stage_texts

RGB_STRIDE = 4
RGB_PER_LATENT = 4
ACTIONS_PER_LATENT = RGB_STRIDE * RGB_PER_LATENT


def read_frames(path, indices, size):
    height, width = size
    frame_bytes = height * width * 3
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-threads", "2",
               "-i", str(path), "-vf", f"scale={width}:{height}:flags=bilinear",
               "-threads", "1", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        current = 0
        try:
            for index in indices:
                while current <= index:
                    frame = process.stdout.read(frame_bytes)
                    if len(frame) != frame_bytes:
                        raise ValueError(f"{path} ended before frame {index}")
                    current += 1
                yield np.frombuffer(frame, dtype=np.uint8).reshape(height, width, 3)
        finally:
            process.stdout.close()
            if process.poll() is None:
                process.kill()
            process.wait()


def stage_indices(start, end):
    """Select an initial RGB observation and four samples per action cell."""
    cells = (end - start + ACTIONS_PER_LATENT - 1) // ACTIONS_PER_LATENT
    return [min(start + i * RGB_STRIDE, end - 1) for i in range(1 + cells * RGB_PER_LATENT)]


@torch.inference_mode()
def encode_camera(vae, video, segments, size, device):
    indices = [stage_indices(seg["start_frame"], seg["end_frame"]) for seg in segments]
    unique = sorted({i for group in indices for i in group})
    frames = dict(zip(unique, read_frames(video, unique, size)))
    mean = torch.as_tensor(vae.config.latents_mean, device=device).view(1, -1, 1, 1, 1)
    std = torch.as_tensor(vae.config.latents_std, device=device).view(1, -1, 1, 1, 1)
    output = []
    for group in indices:
        pixels = torch.from_numpy(np.stack([frames[i] for i in group])).permute(0, 3, 1, 2)
        pixels = pixels.permute(1, 0, 2, 3).unsqueeze(0).to(device, dtype=vae.dtype)
        pixels = pixels.div_(127.5).sub_(1)
        vae.clear_cache()
        latent = vae.encode(pixels).latent_dist.mean
        if latent.shape[2] != 1 + (len(group) - 1) // RGB_PER_LATENT:
            raise ValueError(f"Unexpected VAE time dimension for {video}: {latent.shape}")
        output.append(((latent.float() - mean) / std)[0].to("cpu", dtype=torch.bfloat16))
    return output


def atomic_save(value, path):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--config-name", default="robotwin")
    parser.add_argument("--limit-episodes", type=int, default=None, help="Encode a subset for a smoke run")
    args = parser.parse_args()
    config = VA_CONFIGS[args.config_name]
    if config.env_type != "robotwin_tshape" or config.action_per_frame != ACTIONS_PER_LATENT:
        raise ValueError("This RGB/action layout currently supports RobotWin 16-step cells")
    info = json.loads((args.dataset / "meta/info.json").read_text())
    episodes = [json.loads(line) for line in (args.dataset / "meta/episodes.jsonl").read_text().splitlines()]
    episodes = episodes[:args.limit_episodes]
    if not episodes or any(not episode.get("stage_config") for episode in episodes):
        raise ValueError("Run the LeRobot converter with --backfill-stages before encoding recovery")
    stage_texts = sorted({seg["stage_text"] for episode in episodes for seg in episode["stage_config"]})
    text_ids = {text: idx for idx, text in enumerate(stage_texts)}
    tokenizer = load_tokenizer(args.model_root / "tokenizer")
    encoder = load_text_encoder(args.model_root / "text_encoder", torch.bfloat16, "cpu").eval()
    vectors = encode_stage_texts(tokenizer, encoder, stage_texts).cpu()
    del encoder
    vae = load_vae(args.model_root / "vae", torch.bfloat16, args.device).eval()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    artifact_root = args.output.with_suffix(".latents")
    artifact_root.mkdir(exist_ok=True)
    index = {}
    for episode in episodes:
        ep = episode["episode_index"]
        segments = episode["stage_config"]
        artifact = artifact_root / f"episode_{ep:06d}.pt"
        if artifact.exists():
            saved = torch.load(artifact, map_location="cpu", weights_only=True)
            if saved["segments"] != segments:
                raise ValueError(f"Phase definition changed. Use a new output path for {artifact}")
        else:
            cameras = []
            for i, camera in enumerate(config.obs_cam_keys):
                path = args.dataset / info["video_path"].format(
                    episode_chunk=ep // info["chunks_size"], episode_index=ep, video_key=camera)
                scale = 2 if i else 1
                size = (config.height // scale, config.width // scale)
                cameras.append(encode_camera(vae, path, segments, size, args.device))
            latents = [torch.cat((torch.cat((left, right), dim=-1), head), dim=-2)
                       for head, left, right in zip(*cameras)]
            action_path = args.dataset / info["data_path"].format(
                episode_chunk=ep // info["chunks_size"], episode_index=ep)
            raw = torch.tensor(pq.read_table(action_path, columns=["action"])["action"].to_pylist())
            if len(raw) != episode["length"]:
                raise ValueError(f"Parquet length does not match episode {ep}")
            actions = [raw[s["start_frame"]:s["end_frame"]].clone() for s in segments]
            atomic_save({"segments": segments, "latents": latents, "actions": actions}, artifact)
        index[ep] = {"stage_config": segments,
                     "text_ids": [text_ids[s["stage_text"]] for s in segments]}
        print(f"Encoded episode {ep}: {len(segments)} independent VAE segments", flush=True)

    atomic_save({"episodes": index, "stage_texts": stage_texts, "embeddings": vectors,
                 "dataset": str(args.dataset.resolve()), "isolated_vae": True}, args.output)
    print(f"Saved {len(episodes)} episodes to {args.output}", flush=True)


if __name__ == "__main__":
    main()
