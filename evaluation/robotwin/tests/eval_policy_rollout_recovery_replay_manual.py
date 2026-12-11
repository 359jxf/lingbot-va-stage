#!/usr/bin/env python3
"""Paired Direct/Hold/Manual-A/Inverse recovery ablation over sampling seeds."""
import argparse, json, sys
from pathlib import Path
import imageio.v2 as imageio
import numpy as np
import yaml
from scipy.spatial.transform import Rotation as R

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path: sys.path.insert(0, str(ROOT))

from evaluation.robotwin import eval_policy_rollout_anchor_test as anchor
from evaluation.robotwin import eval_policy_rollout_safe_jev_replan_recovery as rec
from evaluation.robotwin.eval_policy_rollout_candidate_test import (
    _prepare_environment, _save_predicted_video)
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

def commit_continuous_history(model,observations,steps):
    """Append actual RGB/actions without resetting either policy KV or VAE."""
    steps=list(np.asarray(steps,dtype=np.float32))
    observations=list(observations)
    if not steps or not observations:
        raise ValueError("continuous recovery history cannot be empty")
    block_count=int(np.ceil(len(steps)/16.0))
    cache_obs,cache_action=rec.pad_policy_cache_inputs(
        observations,steps,(16,block_count,16))
    response=model.infer({"obs":cache_obs,"state":cache_action,
      "compute_kv_cache":True,"return_committed_latent":True})
    return dict(cache_action=cache_action,cache_observations=cache_obs,
                committed_latent=rec._rollback_committed_latent(response),
                source_action_count=len(steps),source_observation_count=len(observations),
                padded_action_count=int(cache_action.shape[1]*cache_action.shape[2]),
                padded_observation_count=len(cache_obs))

def reconstruct(env,env_args,model,scene_seed,prompt,a_sample,a_steps,f_steps,limit):
    env.setup_demo(now_ep_num=0,seed=scene_seed,is_test=True,**env_args)
    env.set_instruction(instruction=prompt)
    raw=env.get_obs(); base=init_pose(raw); initial=rec.format_obs(raw,prompt)
    a_ee,a_obs=replay(env,a_steps,base,prompt)
    commit_anchor(model,prompt,initial,a_obs,a_steps,np.asarray(a_sample["policy_action"]).shape)
    f_ee,f_obs=replay(env,f_steps,base,prompt)
    all_ee=a_ee+f_ee
    # Must exactly mirror reverse_to_anchor(): skip the last failed target and
    # finish on the final trusted anchor target.
    reverse_targets=list(reversed(all_ee[len(a_ee)-1:len(all_ee)-1]))
    reverse_steps=[relative_pose(target,base) for target in reverse_targets]
    ok,n,reverse_obs=rec.reverse_to_anchor(
        env,all_ee,len(a_ee),base,limit,
        observation_fn=lambda:rec.format_obs(env.get_obs(),prompt))
    if not ok: raise RuntimeError("step limit prevents rollback")
    if n!=len(reverse_steps):
        raise RuntimeError(f"reverse action mismatch: env={n}, cache={len(reverse_steps)}")
    continuation=commit_continuous_history(
        model,f_obs+reverse_obs,list(np.asarray(f_steps))+reverse_steps)
    endpoint=rec.format_obs(env.get_obs(),prompt)
    pixels=np.concatenate([np.asarray(endpoint[k]).reshape(-1) for k in sorted(endpoint)
                           if k.startswith("observation.images.")])
    return dict(obs=endpoint,base=base,reversed=n,reverse_obs=reverse_obs,
                initial_obs=initial,anchor_obs=a_obs,failure_obs=f_obs,
                continuation=continuation,
                state_vector=np.asarray(endpoint["observation.state"]).copy(),
                visual_hash=digest(pixels),state_hash=digest(endpoint["observation.state"]),
                cache_hash=digest(continuation["committed_latent"]))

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

def relative_pose(target, initial):
    """Inverse of add_init_pose: absolute EE target -> model action."""
    result=np.empty(16,dtype=np.float32)
    for offset in (0,8):
        result[offset:offset+3]=target[offset:offset+3]-initial[offset:offset+3]
        result[offset+3:offset+7]=(
            R.from_quat(initial[offset+3:offset+7]).inv()
            * R.from_quat(target[offset+3:offset+7])).as_quat()
        result[offset+7]=target[offset+7]
    return result

MANUAL_DIRECTIONS = {
    "forward": (0, 1.0),
    "backward": (0, -1.0),
    "left": (1, 1.0),
    "right": (1, -1.0),
    "up": (2, 1.0),
    "down": (2, -1.0),
    "hold": (None, 0.0),
}

def manual_program_A(func):
    """The proposed geometric correction."""
    func("up",5)
    func("backward",5)
    func("right",5)

def manual_program_hold(func):
    """Same duration/history length as A, without geometric displacement."""
    func("hold",0)
    func("hold",0)
    func("hold",0)

def manual_program_inverse(func):
    """Strict direction-wise inverse of A."""
    func("up",5)
    func("forward",5)
    func("left",5)

MANUAL_PROGRAMS = {
    "A": manual_program_A,
    "hold": manual_program_hold,
    "inverse": manual_program_inverse,
}

def manual_move(env,prompt,base,arm,direction,distance_cm):
    """Execute one func(direction, distance_cm) primitive in 16 actions."""
    offset=0 if arm=="left" else 8
    if direction not in MANUAL_DIRECTIONS:
        raise ValueError(f"unknown direction {direction!r}; choose {sorted(MANUAL_DIRECTIONS)}")
    if direction=="hold":
        if distance_cm!=0: raise ValueError("hold distance must be 0 cm")
    elif isinstance(distance_cm,bool) or int(distance_cm)!=distance_cm or distance_cm<1:
        raise ValueError("distance_cm must be a positive integer in 1 cm units")
    coordinate,sign=MANUAL_DIRECTIONS[direction]
    distance=float(distance_cm)*0.01*sign
    start=init_pose(env.get_obs()); requested_end=start.copy()
    if coordinate is not None:
        requested_end[offset+coordinate]+=distance
    actions=[]; targets=[]; observations=[]
    for step in range(1,17):
        target=start.copy()
        target[offset:offset+3]+=(step/16.0)*(
            requested_end[offset:offset+3]-start[offset:offset+3])
        env.take_action(target,action_type="ee")
        targets.append(target.copy()); actions.append(relative_pose(target,base))
        if step%4==0:
            observations.append(rec.format_obs(env.get_obs(),prompt))
    return dict(direction=direction,distance_cm=float(distance_cm),start=start,
                requested_end=requested_end,actual_end=init_pose(env.get_obs()),
                actions=np.asarray(actions,dtype=np.float32),
                targets=np.asarray(targets),observations=observations)

def execute_manual_program(env,prompt,base,arm,program_name):
    """Run a composition whose body calls func(direction, distance_cm)."""
    if program_name not in MANUAL_PROGRAMS:
        raise ValueError(f"unknown manual program {program_name!r}; choose {sorted(MANUAL_PROGRAMS)}")
    segments=[]
    def func(direction,distance_cm):
        segments.append(manual_move(
            env,prompt,base,arm,direction,distance_cm))
    MANUAL_PROGRAMS[program_name](func)
    if not segments:
        raise ValueError(f"manual program {program_name!r} contains no motion primitives")
    return dict(program=program_name,start=segments[0]["start"],
                actual_end=segments[-1]["actual_end"],segments=segments,
                actions=np.concatenate([x["actions"] for x in segments],axis=0),
                targets=np.concatenate([x["targets"] for x in segments],axis=0),
                observations=sum((x["observations"] for x in segments),[]))

def commit_manual_block(model,correction):
    actions=correction["actions"]; observations=correction["observations"]
    if actions.ndim!=2 or actions.shape[1]!=16 or actions.shape[0]%16!=0:
        raise ValueError(f"manual actions must be [16*N,16], got {actions.shape}")
    block_count=actions.shape[0]//16
    if len(observations)!=4*block_count:
        raise ValueError(f"manual cache block got {actions.shape}, {len(observations)} frames")
    cache_obs,cache_action=rec.pad_policy_cache_inputs(
        observations,list(actions),(16,block_count,16))
    if len(cache_obs)!=4*block_count or cache_action.shape!=(16,block_count,16):
        raise RuntimeError(f"unexpected cache block {len(cache_obs)}, {cache_action.shape}")
    response=model.infer({"obs":cache_obs,"state":cache_action,
      "compute_kv_cache":True,"return_committed_latent":True})
    return cache_action,digest(rec._rollback_committed_latent(response))

def compact_cache_summary(model):
    summary=model.infer({"debug_cache_summary":True})
    return {"frame_st_id":summary.get("frame_st_id"),
            "vae_active_bytes":summary.get("vae",{}).get("active_bytes"),
            "transformer_logical_bytes":summary.get("transformer",{}).get("logical_bytes"),
            "transformer_allocated_bytes":summary.get("transformer",{}).get("allocated_bytes")}

def run_branch(env,env_args,model,cfg,root,branch_name,program_name,
               scene_seed,prompt,a_sample,a_steps,f_steps):
    outdir=root/branch_name; outdir.mkdir(parents=True,exist_ok=True)
    state=reconstruct(env,env_args,model,scene_seed,prompt,a_sample,a_steps,
                      f_steps,cfg["step_limit"])
    cache_after_rollback=compact_cache_summary(model)
    timeline=[state["initial_obs"]]+state["anchor_obs"]+state["failure_obs"]+state["reverse_obs"]
    correction=None; manual_cache_action=None; manual_cache_hash=None
    if program_name is not None:
        correction=execute_manual_program(
            env,prompt,state["base"],cfg["manual_arm"],program_name)
        manual_cache_action,manual_cache_hash=commit_manual_block(model,correction)
        timeline+=correction["observations"]
        current_obs=correction["observations"][-1]
        np.save(outdir/"manual_action_steps.npy",correction["actions"])
        np.save(outdir/"manual_absolute_targets.npy",correction["targets"])
        np.save(outdir/"manual_cache_action.npy",manual_cache_action)
        imageio.mimsave(outdir/"manual_correction.mp4",
          [panel(state["obs"])]+[panel(x) for x in correction["observations"]],
          fps=cfg["video_fps"])
    else:
        current_obs=state["obs"]
    cache_before_replan=compact_cache_summary(model)
    result=model.infer({"obs":current_obs,"prompt":prompt,
      "video_sampling_seed":cfg["sampling_seed"],
      "action_sampling_seed":cfg["sampling_seed"],
      "video_guidance_scale":cfg["video_guidance_scale"],
      "action_guidance_scale":cfg["action_guidance_scale"],"decode_latent":True})
    action=np.asarray(result["action"]).copy()
    latent=result.get("latent",result.get("latents"))
    if latent is None: raise KeyError(f"missing latent: {sorted(result)}")
    latent=np.asarray(latent).copy()
    np.save(outdir/"replanned_action.npy",action)
    np.save(outdir/"replanned_latent.npy",latent)
    if result.get("video") is not None:
        _save_predicted_video(np.asarray(result["video"]),
                              outdir/"replanned_predicted_video.mp4",cfg["video_fps"])
    real,n,success=execute(env,action,state["base"],prompt)
    imageio.mimsave(outdir/"replanned_real_execution.mp4",
                    [panel(x) for x in real],fps=cfg["video_fps"])
    timeline+=real[1:]
    imageio.mimsave(outdir/"complete_real_timeline.mp4",
                    [panel(x) for x in timeline],fps=cfg["video_fps"])
    continuation=state["continuation"]
    report=dict(branch=branch_name,manual_program=program_name,
      physical_history="anchor + failure prefix + reverse; no cache reset",
      reversed_actions=state["reversed"],
      continuation_source_actions=continuation["source_action_count"],
      continuation_padded_actions=continuation["padded_action_count"],
      continuation_source_key_frames=continuation["source_observation_count"],
      continuation_padded_key_frames=continuation["padded_observation_count"],
      cache_after_rollback=cache_after_rollback,cache_before_replan=cache_before_replan,
      manual_segments=([{"direction":x["direction"],"distance_cm":x["distance_cm"]}
                        for x in correction["segments"]] if correction else []),
      manual_action_count=(len(correction["actions"]) if correction else 0),
      manual_cache_action_shape=(manual_cache_action.shape if manual_cache_action is not None else None),
      manual_cache_hash=manual_cache_hash,
      paired_sampling_seed=cfg["sampling_seed"],
      fixed_video_seed=cfg["sampling_seed"],fixed_action_seed=cfg["sampling_seed"],
      replanned_action_geometry=geometry(action),replanned_action_hash=digest(action),
      replanned_latent_hash=digest(latent),replanned_executed_actions=n,
      env_success_after_replanned_chunk=success,output_dir=outdir)
    write_json(report,outdir/"result.json")
    return report

def run(cfg):
    a_sample,f_sample,a_steps,f_steps=load_source(
        cfg["buffer_dir"],cfg["source_episode"],cfg["anchor_chunk"],cfg["failure_chunk"])
    scene_seed=int(a_sample["seed"]); prompt=str(a_sample["prompt"])
    if int(f_sample["seed"])!=scene_seed: raise ValueError("source chunks have different seeds")
    env,env_args=_prepare_environment(cfg); env_args["eval_mode"]=True
    model=WebsocketClientPolicy(port=int(cfg["port"]))
    root=Path(cfg["output_dir"] or Path(cfg["save_root"])/"manual_recovery_replay"/
              cfg["task_name"]/f"scene-{scene_seed}-episode-{cfg['source_episode']}")
    root.mkdir(parents=True,exist_ok=True)
    conditions=(("direct_replan",None),("hold_replan","hold"),
                ("manual_A_replan","A"),("inverse_replan","inverse"))
    branches=[]
    try:
        for sampling_seed in cfg["sampling_seeds"]:
            paired_cfg=dict(cfg); paired_cfg["sampling_seed"]=int(sampling_seed)
            seed_root=root/f"sampling_seed_{sampling_seed}"
            for branch_name,program_name in conditions:
                branch=run_branch(
                    env,env_args,model,paired_cfg,seed_root,branch_name,program_name,
                    scene_seed,prompt,a_sample,a_steps,f_steps)
                branches.append(branch)
                env.close_env()
        success_by_branch={name:sum(
            int(item["env_success_after_replanned_chunk"])
            for item in branches if item["branch"]==name) for name,_ in conditions}
        report=dict(experiment="paired_recovery_ablation_over_sampling_seeds",
          source_buffer=cfg["buffer_dir"],source_episode=cfg["source_episode"],
          scene_seed=scene_seed,prompt=prompt,anchor_chunk=cfg["anchor_chunk"],
          failure_chunk=cfg["failure_chunk"],anchor_executed_actions=len(a_steps),
          failure_prefix_actions=len(f_steps),cache_reset_during_recovery=False,
          conditions=[name for name,_ in conditions],sampling_seeds=cfg["sampling_seeds"],
          runs_per_condition=len(cfg["sampling_seeds"]),
          success_count_by_branch=success_by_branch,branches=branches)
        write_json(report,root/"comparison_report.json")
        print(json.dumps(safe(report),indent=2,ensure_ascii=False))
    finally:
        env.close_env()

def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config",default=DEFAULT_CONFIG); p.add_argument("--overrides",nargs=argparse.REMAINDER)
    p.add_argument("--buffer-dir",default=DEFAULT_BUFFER); p.add_argument("--source-episode",type=int,default=1)
    p.add_argument("--anchor-chunk",type=int,default=0); p.add_argument("--failure-chunk",type=int,default=1)
    p.add_argument("--manual-arm",choices=("left","right"),default="left")
    p.add_argument("--sampling-seeds",default="12346,12347,12348,12349,12350,12351,12352,12353",
                   help="Comma-separated paired seeds; each seed is used for both video and action sampling.")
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
    sampling_seeds=[int(value.strip()) for value in a.sampling_seeds.split(",") if value.strip()]
    if not sampling_seeds: p.error("--sampling-seeds cannot be empty")
    if len(sampling_seeds)!=len(set(sampling_seeds)): p.error("--sampling-seeds contains duplicates")
    cfg.update(buffer_dir=a.buffer_dir,source_episode=a.source_episode,anchor_chunk=a.anchor_chunk,
      failure_chunk=a.failure_chunk,manual_arm=a.manual_arm,sampling_seeds=sampling_seeds,
      output_dir=a.output_dir,video_fps=a.video_fps,step_limit=a.step_limit)
    return cfg

if __name__=="__main__":
    Sapien_TEST(); run(parse_args())
