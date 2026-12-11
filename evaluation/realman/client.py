# run: python3 main.py --env LIBERO
# service: ssh -L 8000:127.0.0.1:8000 metabb -N
import dataclasses
import enum
import io
import logging
import pathlib
import time
from PIL import Image
import numpy as np
import os
import sys
import torch
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from wan_va.utils.Simple_Remote_Infer.deploy import image_tools
from wan_va.utils.Simple_Remote_Infer.deploy import websocket_client_policy as _websocket_client_policy
from typing import Dict, Optional
import tqdm
import tyro

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class Args:
    """Command line arguments."""

    # Host and port to connect to the server.
    host: str = "0.0.0.0"
    # Port to connect to the server. If None, the server will use the default port.
    port: Optional[int] = 29056
    # API key to use for the server.
    api_key: Optional[str] = None

def _encode_image(img: np.ndarray, quality: int = 85) -> bytes:
    """numpy uint8 (H,W,3) → JPEG bytes"""
    buf = io.BytesIO()
    Image.fromarray(img).save(buf, format='JPEG', quality=quality)
    return buf.getvalue()

def _to_model_obs(obs: Dict) -> Dict:
    """将环境 obs 格式转换为模型输入格式。"""
    # 图片保存为uint8格式，且确保是RGB三通道
    return {
        'head_camera_image': _encode_image(obs['head_camera_image']),
        'left_wrist_image':  _encode_image(obs['left_wrist_image']),
        'right_wrist_image': _encode_image(obs['right_wrist_image']),
    }
    
def main(args: Args) -> None:
    policy = _websocket_client_policy.WebsocketClientPolicy(
        host=args.host,
        port=args.port,
        api_key=args.api_key,
    )
    logger.info(f"Server metadata: {policy.get_server_metadata()}")

    prompt = "Pick up one small box using right arm."
    # reset
    obs = dict(reset=True, prompt=prompt)
    policy.infer(obs)

    # # infer,得到下一动作
    # obs_cam_keys = [
    #     'head_camera_image', 'left_wrist_image',
    #     'right_wrist_image'
    # ]
    # imf_dict = {v: np.array(Image.open(os.path.join("/home/jiaxin/src/lingbot-va/example/realman", f"{v}.png")).convert("RGB")) for v in obs_cam_keys}
    # obs = dict(obs=_to_model_obs(imf_dict), prompt=prompt)
    # ret = policy.infer(obs)
    # print(ret)
    # # ret[action]保存到txt
    # with open(os.path.join(os.path.dirname(__file__),"action_output.txt"), "w") as f:
    #     np.set_printoptions(threshold=np.inf) 
    #     action_data = ret['action']
        
    #     # 处理 torch 张量
    #     if isinstance(action_data, torch.Tensor):
    #         action_data = action_data.detach().cpu().numpy()
        
    #     # 关键：保存成 Python 可直接解析的列表格式
    #     f.write(repr(action_data.tolist()))

    # # 得到真实观测后更新kv缓存
    # image_list = []
    # for i in range(8):
    #     image_list.append(_to_model_obs(imf_dict))
    # obs = dict(obs=image_list, compute_kv_cache=True, state=ret['action'])
    # policy.infer(obs)

    # 测试动作条件生成
    obs_cam_keys = [
        'head_camera_image', 'left_wrist_image',
        'right_wrist_image'
    ]
    imf_dict = {v: np.array(Image.open(os.path.join("/home/jiaxin/src/lingbot-va/example/realman", f"{v}.png")).convert("RGB")) for v in obs_cam_keys}

    # 读取txt文件中的动作
    with open(os.path.join(os.path.dirname(__file__),"action_output.txt"), "r") as f:
        action = eval(f.read())
    obs = dict(obs=_to_model_obs(imf_dict), action_cond=True, state=np.array(action))
    policy.infer(obs)

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main(tyro.cli(Args))
