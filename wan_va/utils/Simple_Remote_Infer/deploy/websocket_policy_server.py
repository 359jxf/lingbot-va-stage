import asyncio
import http
import logging
import os
import time
import traceback

import numpy as np
import torch
import websockets.asyncio.server as _server
import websockets.frames

from .msgpack_numpy import Packer, unpackb

logger = logging.getLogger(__name__)


class WebsocketPolicyServer:
    """Serves a policy using the websocket protocol. See websocket_client_policy.py for a client implementation.

    Currently only implements the `load` and `infer` methods.
    """

    def __init__(
        self,
        policy,
        host: str = "0.0.0.0",
        port: int | None = None,
        metadata: dict | None = None,
    ) -> None:
        self._policy = policy
        self._host = host
        self._port = port
        self._metadata = metadata or {}
        logging.getLogger("websockets.server").setLevel(logging.INFO)

    def serve_forever(self) -> None:
        asyncio.run(self.run())

    async def run(self):
        async with _server.serve(
                self._handler,
                self._host,
                self._port,
                compression=None,
                max_size=None,
                process_request=_health_check,
                ping_interval=None,
                ping_timeout=None,
        ) as server:
            await server.serve_forever()

    async def _handler(self, websocket: _server.ServerConnection):
        logger.info(
            "Connection from %s opened; websocket server source=%s",
            websocket.remote_address,
            os.path.abspath(__file__),
        )
        packer = Packer()

        await websocket.send(_pack_message(packer, self._metadata, "metadata"))

        prev_total_time = None
        while True:
            try:
                start_time = time.monotonic()
                obs = unpackb(await websocket.recv())

                infer_time = time.monotonic()
                action = self._policy.infer(obs)
                infer_time = time.monotonic() - infer_time

                action["server_timing"] = {
                    "infer_ms": infer_time * 1000,
                }
                if prev_total_time is not None:
                    # We can only record the last total time since we also want to include the send time.
                    action["server_timing"][
                        "prev_total_ms"] = prev_total_time * 1000

                await websocket.send(_pack_message(packer, action, "action"))
                prev_total_time = time.monotonic() - start_time

            except websockets.ConnectionClosed:
                logger.info(
                    f"Connection from {websocket.remote_address} closed")
                break
            except Exception:
                await websocket.send(traceback.format_exc())
                await websocket.close(
                    code=websockets.frames.CloseCode.INTERNAL_ERROR,
                    reason=
                    "Internal server error. Traceback included in previous frame.",
                )
                raise


def _to_serializable(value):
    """Recursively convert tensors and arrays into msgpack-friendly objects."""
    if isinstance(value, torch.Tensor):
        val = value.detach().cpu()
        # 处理 bfloat16，numpy 不原生支持
        if val.dtype == torch.bfloat16:
            val = val.float()
        return val.numpy()
    if isinstance(value, np.ndarray):
        return value
    if isinstance(value, dict):
        return {k: _to_serializable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        converted = [_to_serializable(v) for v in value]
        return type(value)(converted)
    if isinstance(value, (np.generic,)):
        return value.item()
    return value


def _pack_message(packer, payload, label):
    serializable_payload = _to_serializable(payload)
    try:
        return packer.pack(serializable_payload)
    except Exception:
        if isinstance(serializable_payload, dict):
            debug_types = {
                key: type(value).__name__ for key, value in serializable_payload.items()
            }
            logger.exception("Failed to pack %s with top-level field types: %s", label, debug_types)
        else:
            logger.exception("Failed to pack %s of type %s", label, type(serializable_payload).__name__)
        raise


def _health_check(connection: _server.ServerConnection,
                  request: _server.Request) -> _server.Response | None:
    if request.path == "/healthz":
        return connection.respond(http.HTTPStatus.OK, "OK\n")
    # Continue with the normal request handling.
    return None
