import logging
import time
from typing import Dict, Optional, Tuple

from typing_extensions import override
import websockets.sync.client
from .msgpack_numpy import Packer, unpackb


class WebsocketClientPolicy:
    """Implements the Policy interface by communicating with a server over websocket.

    See WebsocketPolicyServer for a corresponding server implementation.
    """

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: Optional[int] = None,
        api_key: Optional[str] = None,
        request_timeout: Optional[float] = 900.0,
        role: Optional[str] = None,
    ) -> None:
        self._uri = f"ws://{host}"
        if port is not None:
            self._uri += f":{port}"
        self._packer = Packer()
        self._api_key = api_key
        self._request_timeout = request_timeout
        self._role = role or f"port-{port}"
        self._ws, self._server_metadata = self._wait_for_server()

    def get_server_metadata(self) -> Dict:
        return self._server_metadata

    # def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
    #     logging.info(f"Waiting for server at {self._uri}...")
    #     while True:
    #         try:
    #             headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
    #             conn = websockets.sync.client.connect(
    #                 self._uri, compression=None, max_size=None, additional_headers=headers
    #             )
    #             metadata = unpackb(conn.recv())
    #             return conn, metadata
    #         except ConnectionRefusedError:
    #             logging.info("Still waiting for server...")
    #             time.sleep(5)

    def _wait_for_server(self) -> Tuple[websockets.sync.client.ClientConnection, Dict]:
        logging.info(f"Waiting for server at {self._uri}...")
        while True:
            try:
                headers = {"Authorization": f"Api-Key {self._api_key}"} if self._api_key else None
                # 禁用 ping 机制，防止推理时间过长导致超时
                conn = websockets.sync.client.connect(
                    self._uri, 
                    compression=None, 
                    max_size=None, 
                    additional_headers=headers,
                    ping_interval=None, 
                    close_timeout=10
                )
                metadata = unpackb(conn.recv(timeout=60))
                return conn, metadata
            except (ConnectionRefusedError, Exception) as e:
                logging.info(f"Still waiting for server... (Error: {e})")
                time.sleep(5)

    @override
    def infer(self, obs: Dict) -> Dict:  # noqa: UP006
        request_name = self._describe_request(obs)
        start_time = time.time()
        logging.info(
            "[websocket][%s] send request=%s timeout=%s uri=%s",
            self._role,
            request_name,
            self._request_timeout,
            self._uri,
        )
        data = self._packer.pack(obs)
        self._ws.send(data)
        try:
            response = self._ws.recv(timeout=self._request_timeout)
        except TimeoutError as e:
            elapsed = time.time() - start_time
            raise TimeoutError(
                f"Timed out waiting for websocket inference response after {elapsed:.1f}s "
                f"(role={self._role}, request={request_name}, uri={self._uri}, "
                f"timeout={self._request_timeout})."
            ) from e
        if isinstance(response, str):
            # we're expecting bytes; if the server sends a string, it's an error.
            raise RuntimeError(f"Error in inference server:\n{response}")
        ret = unpackb(response)
        logging.info(
            "[websocket][%s] recv request=%s elapsed=%.2fs",
            self._role,
            request_name,
            time.time() - start_time,
        )
        return ret

    def _describe_request(self, obs: Dict) -> str:
        if obs.get("debug_cache_summary"):
            return "debug_cache_summary"
        if obs.get("warmup_vae_cache"):
            return "warmup_vae_cache"
        if obs.get("export_vae_cache"):
            return "export_vae_cache"
        if obs.get("restore_vae_cache") is not None:
            return "restore_vae_cache"
        if obs.get("compute_kv_cache_from_latent"):
            return "compute_kv_cache_from_latent"
        if obs.get("debug_rng_state"):
            return "debug_rng_state"
        if obs.get("debug_set_rng_state") is not None:
            return "debug_set_rng_state"
        if obs.get("reload_transformer"):
            return "reload_transformer"
        if obs.get("reset"):
            return "reset"
        if obs.get("clear_pred_cache"):
            return "clear_pred_cache"
        if obs.get("compute_kv_cache"):
            return "compute_kv_cache"
        if obs.get("idm"):
            return "idm_infer"
        if "obs" in obs:
            return "policy_infer"
        return "unknown"

    @override
    def reset(self) -> None:
        pass

if __name__ == "__main__":
    policy_on_device = WebsocketClientPolicy(port=8000)
    import torch
    import numpy as np
    from PIL import Image
    from .image_tools import convert_to_uint8
    device = torch.device("cuda")

    base_0_rgb = np.random.randint(0, 256, size=(1, 3, 224, 224), dtype=np.uint8)
    left_wrist_0_rgb = np.random.randint(0, 256, size=(1, 3, 224, 224), dtype=np.uint8)
    state = np.random.rand(1,8).astype(np.float32)
    prompt = ["do something"]

    # observation = {
    #     "image": {
    #         "base_0_rgb": torch.from_numpy(base_0_rgb).to(device)[None],
    #         "left_wrist_0_rgb": torch.from_numpy(left_wrist_0_rgb).to(device)[None],
    #     },
    #     "state": torch.from_numpy(state).to(device)[None],
    #     "prompt": prompt,
    # }

    observation = {
        "image": {
            "base_0_rgb": convert_to_uint8(base_0_rgb),
            "left_wrist_0_rgb": convert_to_uint8(left_wrist_0_rgb),
            "right_wrist_0_rgb": convert_to_uint8(left_wrist_0_rgb),
        },
        "state": state,
        "prompt": prompt,
    }

    policy_on_device.infer(observation)
    from IPython import embed;embed()
