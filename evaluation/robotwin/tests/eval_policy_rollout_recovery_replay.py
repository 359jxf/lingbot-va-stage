#!/usr/bin/env python3
"""Ablate replacing the tail of an anchor cache with the current RGB frame."""
import argparse, json, sys
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_anchor_test as anchor
from evaluation.robotwin import eval_policy_rollout_safe_jev_replan_recovery as rec
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    _prepare_environment, _save_predicted_video, _video_to_uint8)
from evaluation.robotwin.eval_policy_rollout_model_steering_ablation import (
    safe, digest, geometry)
from evaluation.robotwin.online_rollout_utils import OnlineDataBuffer
from evaluation.robotwin.test_render import Sapien_TEST
from evaluation.robotwin.websocket_client_policy import WebsocketClientPolicy

DEFAULT_CONFIG="/home/jiaxin/src/RoboTwin/policy/ACT/deploy_policy.yml"
DEFAULT_BUFFER="/home/jiaxin/src/RoboTwin/results/eval_policy_rollout/jev-sbt-recovery/online_buffers"
DEFAULTS=dict(task_name="stack_blocks_two",task_config="demo_clean",
 train_config_name=0,model_name=0,ckpt_setting=0,policy_name="ACT",
 save_root="/home/jiaxin/src/RoboTwin/results",port=1107,
 video_guidance_scale=5.0,action_guidance_scale=1.0)

def write_json(x,p):
    Path(p).write_text(json.dumps(safe(x),indent=2,ensure_ascii=False),encoding="utf-8")

def resolve_config_path(value):
    path=Path(value).expanduser()
    candidates=[path]
    if not path.is_absolute():
        candidates.extend([
            ROOT/path,
            Path("/home/jiaxin/src/RoboTwin")/path,
        ])
    # LingBot-VA is the websocket policy implementation, not a RoboTwin
    # policy directory. Its Robotwin environment settings use the generic ACT
    # deployment YAML, with policy_name/model fields supplied by overrides.
    if "policy/lingbot/" in str(path).lower():
        candidates.append(Path(DEFAULT_CONFIG))
    for candidate in candidates:
        if candidate.is_file():
            if candidate != path:
                print(f"[experiment4] resolved config {value!r} -> {candidate}")
            return candidate
    raise FileNotFoundError(
        f"Deployment config not found: {value}. Tried: "
        + ", ".join(str(candidate) for candidate in candidates)
    )

def load_source(path,episode,anchor_chunk,failure_chunk):
    buf=OnlineDataBuffer(name="policy",capacity=100000); buf.load(Path(path))
    samples=[x for x in buf.samples if int(x.get("episode",-1))==episode or int(x.get("raw_episode",-1))==episode]
    by_chunk={int(x["chunk"]):x for x in samples}
    if anchor_chunk not in by_chunk or failure_chunk not in by_chunk:
        raise RuntimeError(f"episode {episode}: need chunks {anchor_chunk},{failure_chunk}; have {sorted(by_chunk)}")
    a,f=by_chunk[anchor_chunk],by_chunk[failure_chunk]
    return a,f,np.asarray(a["policy_executed_steps"]),np.asarray(f["policy_executed_steps"])

def init_pose(raw):
    return np.asarray(raw["endpose"]["left_endpose"]+[raw["endpose"]["left_gripper"]]+
                      raw["endpose"]["right_endpose"]+[raw["endpose"]["right_gripper"]],dtype=np.float64)

def ee_target(step,base):
    step=np.asarray(step)
    if step.shape!=(16,): raise ValueError(f"expected 16-D step, got {step.shape}")
    x=anchor.add_init_pose(step,base)
    return np.concatenate([x[:3],x[3:7]/np.linalg.norm(x[3:7]),
                           x[7:11],x[11:15]/np.linalg.norm(x[11:15]),x[15:16]])

def visual(obs):
    return {k:np.asarray(v).copy() for k,v in obs.items() if k.startswith("observation.images.")}

def replay(env,steps,base,prompt):
    ee,obs=[],[]
    for i,step in enumerate(np.asarray(steps),1):
        target=ee_target(step,base); env.take_action(target,action_type="ee"); ee.append(target.copy())
        # LingBot-VA uses one real key frame for every four low-level actions.
        if i%4==0 or i==len(steps):
            obs.append(rec.format_obs(env.get_obs(),prompt))
    return ee,obs

def commit_anchor(model,prompt,initial,observations,steps,policy_shape):
    model.infer({"reset":True,"prompt":prompt}); model.infer({"obs":initial,"prompt":prompt})
    d,c,w=map(int,policy_shape)
    # pad_policy_cache_inputs uses Python truth-value checks internally, so
    # pass ordinary lists rather than a multi-element NumPy array.
    cache_obs,cache_action=rec.pad_policy_cache_inputs(
        list(observations), list(np.asarray(steps)), (d,c-1,w))
    response=model.infer({"obs":cache_obs,"state":cache_action,"compute_kv_cache":True,
                          "return_committed_latent":True})
    latent=rec._rollback_committed_latent(response)
    warm=[[visual(initial)],[visual(x) for x in cache_obs]]
    return warm,[{"committed_latent":latent,"action":cache_action}]

def reconstruct(env,env_args,model,scene_seed,prompt,a_sample,a_steps,f_steps,limit):
    env.setup_demo(now_ep_num=0,seed=scene_seed,is_test=True,**env_args)
    env.set_instruction(instruction=prompt)
    raw=env.get_obs(); base=init_pose(raw); initial=rec.format_obs(raw,prompt)
    a_ee,a_obs=replay(env,a_steps,base,prompt)
    warm,records=commit_anchor(model,prompt,initial,a_obs,a_steps,np.asarray(a_sample["policy_action"]).shape)
    f_ee,_=replay(env,f_steps,base,prompt)
    ok,n,reverse_obs=rec.reverse_to_anchor(
        env,a_ee+f_ee,len(a_ee),base,limit,
        observation_fn=lambda:rec.format_obs(env.get_obs(),prompt))
    if not ok: raise RuntimeError("step limit prevents rollback")
    endpoint=rec.format_obs(env.get_obs(),prompt)
    pixels=np.concatenate([np.asarray(endpoint[k]).reshape(-1) for k in sorted(endpoint)
                           if k.startswith("observation.images.")])
    return dict(obs=endpoint,base=base,reversed=n,reverse_obs=reverse_obs,
                state_vector=np.asarray(endpoint["observation.state"]).copy(),
                visual_hash=digest(pixels),state_hash=digest(endpoint["observation.state"]),
                warmup_groups=warm,kv_records=records)

def sample(model,state,prompt,cfg):
    out=model.infer({"obs":state,"prompt":prompt,"video_sampling_seed":cfg["video_seed"],
      "action_sampling_seed":cfg["action_seed"],"video_guidance_scale":cfg["video_guidance_scale"],
      "action_guidance_scale":cfg["action_guidance_scale"],"decode_latent":True})
    latent=out.get("latent",out.get("latents"))
    if latent is None: raise KeyError(f"missing latent: {sorted(out)}")
    return np.asarray(out["action"]).copy(),np.asarray(latent).copy(),out.get("video")

def panel(obs):
    from PIL import Image
    keys=("observation.images.cam_high","observation.images.cam_left_wrist",
          "observation.images.cam_right_wrist")
    images=[np.asarray(obs[k]).astype(np.uint8) for k in keys]
    h=min(x.shape[0] for x in images); fixed=[]
    for x in images:
        if x.shape[0]!=h:
            x=np.asarray(Image.fromarray(x).resize((round(x.shape[1]*h/x.shape[0]),h)))
        fixed.append(x)
    return np.concatenate(fixed,axis=1)

def execute(env,action,base,prompt):
    obs=[rec.format_obs(env.get_obs(),prompt)]; count=0
    for step in np.asarray(action).reshape(16,-1).T:
        env.take_action(ee_target(step,base),action_type="ee"); count+=1
        if count%4==0: obs.append(rec.format_obs(env.get_obs(),prompt))
        if env.eval_success: break
    if count%4: obs.append(rec.format_obs(env.get_obs(),prompt))
    return obs,count,bool(env.eval_success)

def rebuild_with_tail_replacement(model,prompt,warmup_groups,kv_records,current_obs,count):
    """Re-encode the same final chunk, replacing exactly its last `count` RGB frames."""
    final_group=[visual(obs) for obs in warmup_groups[-1]]
    if count<0 or count>len(final_group):
        raise ValueError(f"replace count {count} outside [0,{len(final_group)}]")
    current_visual=visual(current_obs)
    for index in range(len(final_group)-count,len(final_group)):
        final_group[index]={key:value.copy() for key,value in current_visual.items()}
    model.infer({"reset":True,"prompt":prompt})
    if len(kv_records)==1:
        model.infer({"obs":warmup_groups[0][-1],"prompt":prompt})
    else:
        for group in warmup_groups[:-1]:
            rec._rollback_ack(model.infer({"warmup_vae_cache":True,"obs":group}),
                              "warmup_vae_cache")
    for record in kv_records[:-1]:
        rec._rollback_ack(model.infer({"compute_kv_cache_from_latent":True,
          "committed_latent":record["committed_latent"],"state":record["action"]}),
          "compute_kv_cache_from_latent")
    response=model.infer({"obs":final_group,"state":kv_records[-1]["action"],
      "compute_kv_cache":True,"return_committed_latent":True})
    latent=rec._rollback_committed_latent(response)
    return final_group,latent

def normalized_video(video):
    value=np.asarray(video,dtype=np.float32)
    if value.size==0: return value
    if value.max()>2.0: value=value/255.0
    elif value.min()<0.0: value=(value+1.0)/2.0
    return np.clip(value,0.0,1.0)

def early_video_metrics(video,early_images=4):
    """Image-level sharpness proxy for the beginning of the predicted video."""
    value=normalized_video(video)
    if value.ndim<3: return {"early_gradient_energy":None}
    if value.ndim==3: images=value[None]
    elif value.shape[-1] in (1,3,4): images=value.reshape((-1,)+value.shape[-3:])
    else: return {"early_gradient_energy":None}
    images=images[:early_images]
    dx=np.diff(images,axis=2); dy=np.diff(images,axis=1)
    return {"early_gradient_energy":float((np.mean(dx*dx)+np.mean(dy*dy))/2.0),
            "early_images_measured":int(len(images))}

def compare_video(video,baseline):
    value=normalized_video(video); reference=normalized_video(baseline)
    if value.shape!=reference.shape:
        return {"same_shape":False,"shape":value.shape,"baseline_shape":reference.shape}
    delta=value-reference
    return {"same_shape":True,"mae_vs_replace0":float(np.mean(np.abs(delta))),
            "rmse_vs_replace0":float(np.sqrt(np.mean(delta*delta))),
            "max_abs_vs_replace0":float(np.max(np.abs(delta)))}

def first_frame_vs_current(video,current_panel):
    """Measure whether the generated opening agrees with the actual current RGB."""
    from PIL import Image
    first=_video_to_uint8(video)[0]
    current=np.asarray(Image.fromarray(np.asarray(current_panel,dtype=np.uint8)).resize(
        (first.shape[1],first.shape[0])))
    delta=first.astype(np.float32)/255.0-current.astype(np.float32)/255.0
    return first,{"first_frame_current_mae":float(np.mean(np.abs(delta))),
                  "first_frame_current_rmse":float(np.sqrt(np.mean(delta*delta)))}

def run(cfg):
    a_sample,f_sample,a_steps,f_steps=load_source(
        cfg["buffer_dir"],cfg["source_episode"],cfg["anchor_chunk"],cfg["failure_chunk"])
    scene_seed=int(a_sample["seed"]); prompt=str(a_sample["prompt"])
    if int(f_sample["seed"])!=scene_seed: raise ValueError("source chunks have different seeds")
    env,env_args=_prepare_environment(cfg); env_args["eval_mode"]=True
    model=WebsocketClientPolicy(port=int(cfg["port"]))
    root=Path(cfg["output_dir"] or Path(cfg["save_root"])/"cache_tail_replacement_ablation"/
              cfg["task_name"]/f"scene-{scene_seed}-episode-{cfg['source_episode']}")
    root.mkdir(parents=True,exist_ok=True)
    records=[]
    try:
      for repeat in range(cfg["repeats"]):
        state=reconstruct(env,env_args,model,scene_seed,prompt,a_sample,a_steps,f_steps,cfg["step_limit"])
        baseline_video=None
        repeat_records=[]
        for count in cfg["replace_counts"]:
            outdir=root/f"repeat_{repeat:02d}"/f"replace_last_{count}"
            outdir.mkdir(parents=True,exist_ok=True)
            group,cache_latent=rebuild_with_tail_replacement(
                model,prompt,state["warmup_groups"],state["kv_records"],state["obs"],count)
            action,latent,video=sample(model,state["obs"],prompt,cfg)
            if video is None: raise KeyError("policy response is missing decoded video")
            video=np.asarray(video)
            if count==0: baseline_video=video.copy()
            np.save(outdir/"action.npy",action); np.save(outdir/"predicted_latent.npy",latent)
            _save_predicted_video(video,outdir/"predicted_video.mp4",cfg["video_fps"])
            current_panel=panel(state["obs"])
            first_frame,opening_metrics=first_frame_vs_current(video,current_panel)
            imageio.imwrite(outdir/"current_observation.jpg",current_panel)
            imageio.imwrite(outdir/"predicted_first_frame.jpg",first_frame)
            record=dict(repeat=repeat,replace_last_frames=count,
              condition=f"replace_last_{count}",
              fixed_video_seed=cfg["video_seed"],fixed_action_seed=cfg["action_seed"],
              physical_state_hash=state["state_hash"],physical_visual_hash=state["visual_hash"],
              cache_latent_hash=digest(cache_latent),final_group_size=len(group),
              predicted_latent_hash=digest(latent),action_hash=digest(action),
              action_geometry=geometry(action),**early_video_metrics(video),
              **opening_metrics)
            repeat_records.append((record,video,outdir))
        # Diagnostic C: restore the untouched anchor Transformer KV, then
        # start a fresh Streaming-VAE segment from current reality.  This
        # isolates VAE-history ghosting; current RGB is deliberately not
        # inserted into policy KV in this condition.
        outdir=root/f"repeat_{repeat:02d}"/"reset_vae_current_preserve_kv"
        outdir.mkdir(parents=True,exist_ok=True)
        group,cache_latent=rebuild_with_tail_replacement(
            model,prompt,state["warmup_groups"],state["kv_records"],state["obs"],0)
        vae_reset=model.infer({"reset_vae_at_current_obs":True,"obs":[visual(state["obs"])]})
        if not isinstance(vae_reset,dict) or not vae_reset.get("policy_kv_preserved",False):
            raise RuntimeError(
                "policy server lacks reset_vae_at_current_obs; restart the updated wan_va_server.py")
        action,latent,video=sample(model,state["obs"],prompt,cfg)
        if video is None: raise KeyError("policy response is missing decoded video")
        video=np.asarray(video); current_panel=panel(state["obs"])
        first_frame,opening_metrics=first_frame_vs_current(video,current_panel)
        np.save(outdir/"action.npy",action); np.save(outdir/"predicted_latent.npy",latent)
        _save_predicted_video(video,outdir/"predicted_video.mp4",cfg["video_fps"])
        imageio.imwrite(outdir/"current_observation.jpg",current_panel)
        imageio.imwrite(outdir/"predicted_first_frame.jpg",first_frame)
        record=dict(repeat=repeat,replace_last_frames=None,
          condition="reset_vae_current_preserve_kv",
          diagnostic_only=True,current_obs_in_policy_kv=False,
          vae_reset_response=vae_reset,
          fixed_video_seed=cfg["video_seed"],fixed_action_seed=cfg["action_seed"],
          physical_state_hash=state["state_hash"],physical_visual_hash=state["visual_hash"],
          cache_latent_hash=digest(cache_latent),final_group_size=len(group),
          predicted_latent_hash=digest(latent),action_hash=digest(action),
          action_geometry=geometry(action),**early_video_metrics(video),**opening_metrics)
        repeat_records.append((record,video,outdir))
        if baseline_video is None:
            raise ValueError("replace_counts must include 0 as the sham baseline")
        for record,video,outdir in repeat_records:
            record.update(compare_video(video,baseline_video))
            write_json(record,outdir/"result.json"); records.append(record)
            print(f"[cache-ablation] repeat={repeat} condition={record['condition']} "
                  f"mae={record.get('mae_vs_replace0')} sharpness={record['early_gradient_energy']}")
    finally:
      try: env.close_env()
      except Exception: pass
    report=dict(experiment="cache_tail_rgb_replacement_ablation",
      source_buffer=cfg["buffer_dir"],source_episode=cfg["source_episode"],
      scene_seed=scene_seed,prompt=prompt,anchor_chunk=cfg["anchor_chunk"],
      failure_chunk=cfg["failure_chunk"],anchor_executed_actions=len(a_steps),
      failure_prefix_actions=len(f_steps),fixed_video_seed=cfg["video_seed"],
      fixed_action_seed=cfg["action_seed"],replace_counts=cfg["replace_counts"],
      repeats=cfg["repeats"],
      reset_vae_current_preserve_kv_is_diagnostic_only=True,
      records=records)
    write_json(report,root/"cache_tail_replacement_report.json")
    print(json.dumps(safe({"output_dir":root,"conditions":len(records)}),indent=2))

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default=DEFAULT_CONFIG); p.add_argument("--overrides",nargs=argparse.REMAINDER)
    p.add_argument("--buffer-dir",default=DEFAULT_BUFFER); p.add_argument("--source-episode",type=int,default=1)
    p.add_argument("--anchor-chunk",type=int,default=0); p.add_argument("--failure-chunk",type=int,default=1)
    p.add_argument("--replace-counts",default="0,1,2,4",
                   help="Comma-separated counts of final RGB frames replaced by the current frame; must include 0.")
    p.add_argument("--video-seed",type=int,default=30000)
    p.add_argument("--action-seed",type=int,default=12346)
    p.add_argument("--repeats",type=int,default=1)
    p.add_argument("--port",type=int); p.add_argument("--save_root"); p.add_argument("--output-dir")
    p.add_argument("--video-fps",type=int,default=10); p.add_argument("--step-limit",type=int,default=400)
    p.add_argument("--video_guidance_scale",type=float); p.add_argument("--action_guidance_scale",type=float)
    a=p.parse_args()
    config_path=resolve_config_path(a.config)
    with config_path.open(encoding="utf-8") as f: cfg=yaml.safe_load(f) or {}
    for k,v in DEFAULTS.items():
        if cfg.get(k) is None: cfg[k]=v
    if a.overrides:
        if len(a.overrides)%2: p.error("--overrides requires KEY VALUE pairs")
        for i in range(0,len(a.overrides),2): cfg[a.overrides[i].lstrip("-")]=yaml.safe_load(a.overrides[i+1])
    for k in ("port","save_root","video_guidance_scale","action_guidance_scale"):
        if getattr(a,k) is not None: cfg[k]=getattr(a,k)
    replace_counts=[int(value) for value in a.replace_counts.split(",") if value.strip()]
    if not replace_counts or 0 not in replace_counts or any(value<0 for value in replace_counts):
        p.error("--replace-counts must contain 0 and only non-negative integers")
    if len(replace_counts)!=len(set(replace_counts)): p.error("--replace-counts contains duplicates")
    if a.repeats<1: p.error("--repeats must be positive")
    cfg.update(buffer_dir=a.buffer_dir,source_episode=a.source_episode,anchor_chunk=a.anchor_chunk,
      failure_chunk=a.failure_chunk,replace_counts=replace_counts,
      video_seed=a.video_seed,action_seed=a.action_seed,repeats=a.repeats,
      output_dir=a.output_dir,video_fps=a.video_fps,step_limit=a.step_limit)
    return cfg

if __name__=="__main__":
    Sapien_TEST(); run(parse_args())
