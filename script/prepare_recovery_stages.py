"""Build a stage sidecar for converted stack_blocks_two recovery episodes."""

import argparse
import json
from itertools import groupby
from pathlib import Path

import h5py

from wan_va.stage_condition import (
    STACK_STAGE_COMPLETION,
    STACK_STAGE_TEXTS,
    encode_stage_texts,
)


def composed_stages(trajectory):
    metadata = json.loads((trajectory / "metadata.json").read_text())
    demo = Path(metadata["source_demo"])
    anchor_file = demo.parent.parent / "meta" / "phase_entry_anchors.json"
    anchors = json.loads(anchor_file.read_text())["anchors"]
    templates = ["approach", "grasp", "move", "place"] * 2
    if [anchor["template"] for anchor in anchors] != templates:
        raise ValueError(f"Unexpected stacking phases in {anchor_file}")

    nominal_path = demo
    with h5py.File(nominal_path) as source:
        nominal_length = len(source["joint_action/left_arm"])

    # Use actual splice coordinates, including a shared anchor when two
    # replacements touch. The inserted recording inherits its task phase.
    phases = {anchor["phase"]: i // 2 for i, anchor in enumerate(anchors)}
    starts = [0, *[anchors[i]["anchor"]["record_index"] for i in (2, 4, 6)]]
    if starts != sorted(set(starts)) or starts[-1] >= nominal_length:
        raise ValueError(f"Invalid phase anchors in {anchor_file}: {starts}")
    nominal = [stage for stage, (start, end) in enumerate(
        zip(starts, starts[1:] + [nominal_length])) for _ in range(start, end)]
    stages, inserted = [], []
    cursor = 0
    for clip in metadata["insertions"]:
        start, end = clip["source_interval"]
        length = clip["inserted_length"]
        if start < cursor - 1 or not 0 <= start <= end < nominal_length or length <= 0:
            raise ValueError(f"Invalid splice in {trajectory}: {clip}")
        stages.extend(nominal[cursor:start])
        inserted.extend([False] * max(0, start - cursor))
        stages.extend([phases[clip["recording_phase"]]] * length)
        inserted.extend([True] * length)
        cursor = end + 1
    stages.extend(nominal[cursor:])
    inserted.extend([False] * (nominal_length - cursor))

    with h5py.File(trajectory / metadata["native_artifacts"][0]) as source:
        actual_inserted = [label != "nominal" for label in source["segment_detail"].asstr()[:]]
    if actual_inserted != inserted or len(stages) != metadata["output_length"]:
        raise ValueError(f"Splices do not match the actual composition: {trajectory}")
    return stages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--model-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    episodes = {}
    for line in (args.dataset / "meta/episodes.jsonl").read_text().splitlines():
        episode = json.loads(line)
        actions = episode["action_config"]
        if len(actions) != 1 or actions[0]["start_frame"] != 0:
            raise ValueError("Expected one full-trajectory action_config per episode")
        stages = composed_stages(Path(actions[0]["source_trajectory"]))
        if len(stages) != episode["length"] or len(stages) != actions[0]["end_frame"]:
            raise ValueError(f"Episode length mismatch: {episode['episode_index']}")
        start = 0
        segments = []
        for stage, frames in groupby(stages):
            end = start + sum(1 for _ in frames)
            segments.append(dict(start_frame=start, end_frame=end, stage_id=stage,
                                 stage_text=STACK_STAGE_TEXTS[stage],
                                 completion=STACK_STAGE_COMPLETION[stage]))
            start = end
        episodes[episode["episode_index"]] = {"stage_config": segments}

    import torch
    from transformers import T5TokenizerFast, UMT5EncoderModel

    tokenizer = T5TokenizerFast.from_pretrained(args.model_root / "tokenizer")
    encoder = UMT5EncoderModel.from_pretrained(
        args.model_root / "text_encoder", torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True).eval().to(args.device)
    vectors = encode_stage_texts(tokenizer, encoder, STACK_STAGE_TEXTS).cpu()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.output.with_suffix(".tmp")
    torch.save({"episodes": episodes, "stage_texts": STACK_STAGE_TEXTS,
                "embeddings": vectors, "dataset": str(args.dataset.resolve())}, tmp)
    tmp.replace(args.output)
    print(f"Saved stages for {len(episodes)} recovery episodes to {args.output}")


if __name__ == "__main__":
    main()
