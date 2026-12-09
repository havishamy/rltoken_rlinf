# Copyright 2026 The RLinf Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""WebSocket transport for one pair of native UR evaluation workers."""

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import fields
from threading import Lock

import msgpack
import numpy as np
import torch
from omegaconf import DictConfig
from websockets.exceptions import ConnectionClosed
from websockets.sync.client import connect
from websockets.sync.server import Server, ServerConnection, serve

from rlinf.data.schema.embodied_types import RTCActionResponse, RTCRequest
from rlinf.utils.logging import get_logger

_HOST = "127.0.0.1"
_SOCKET_OPTIONS = {"max_size": 8 * 1024 * 1024, "close_timeout": 1, "compression": None}
_RTC_TYPES = {3: RTCRequest, 4: RTCActionResponse}
_ARRAY_KINDS = "buif"


def _encode_extension(value):
    if isinstance(value, np.generic):
        return value.item()
    for code, cls in _RTC_TYPES.items():
        if isinstance(value, cls):
            values = {field.name: getattr(value, field.name) for field in fields(cls)}
            return msgpack.ExtType(
                code, msgpack.packb(values, default=_encode_extension)
            )
    tensor = isinstance(value, torch.Tensor)
    bfloat16 = tensor and value.dtype == torch.bfloat16
    if tensor:
        value = value.detach().cpu()
        value = value.view(torch.uint16) if bfloat16 else value
        value = value.numpy()
    if not isinstance(value, np.ndarray) or value.dtype.kind not in _ARRAY_KINDS:
        raise TypeError(f"Unsupported UR evaluation payload type: {type(value)}")
    dtype = "bfloat16" if bfloat16 else value.dtype.str
    return msgpack.ExtType(
        2 if tensor else 1, msgpack.packb((dtype, value.shape, value.tobytes()))
    )


def _decode_extension(code, payload):
    if code in _RTC_TYPES:
        return _RTC_TYPES[code](**msgpack.unpackb(payload, ext_hook=_decode_extension))
    if code not in (1, 2):
        raise ValueError(f"Unknown UR evaluation payload type: {code}")
    dtype, shape, data = msgpack.unpackb(payload)
    bfloat16 = code == 2 and dtype == "bfloat16"
    dtype = np.dtype(np.uint16 if bfloat16 else dtype)
    if dtype.kind not in _ARRAY_KINDS:
        raise ValueError(f"Unsupported UR evaluation array dtype: {dtype}")
    array = np.frombuffer(data, dtype=dtype).reshape(shape).copy()
    if code == 1:
        return array
    tensor = torch.from_numpy(array)
    return tensor.view(torch.bfloat16) if bfloat16 else tensor


def evaluation_profile(cfg) -> str:
    """Identify protocol and action scheduling fields shared by both peers."""
    model = cfg.rollout.model
    return (
        f"rlinf-ur5e-v1:{int(cfg.runner.async_inference.enabled)}:"
        f"{int(model.openpi.rtc_enabled)}:{model.num_action_chunks}:{model.action_dim}"
    )


@contextmanager
def connect_control(cfg, *, check: bool = False):
    """Connect and verify the evaluation profile before initializing hardware."""
    remote = cfg.remote
    profile = evaluation_profile(cfg)
    with connect(
        f"ws://{_HOST}:{remote.port}",
        open_timeout=remote.connect_timeout,
        proxy=None,
        **_SOCKET_OPTIONS,
    ) as socket:
        socket.send(("check:" if check else "run:") + profile)
        reply = socket.recv(timeout=remote.connect_timeout)
        if reply != profile:
            raise RuntimeError(f"UR evaluation server rejected the connection: {reply}")
        yield socket


def create_evaluation_server(
    cfg: DictConfig, evaluate: Callable[[ServerConnection], None]
) -> Server:
    """Create a listener that serves one control session at a time."""
    profile = evaluation_profile(cfg)
    session = Lock()

    def handle(socket):
        try:
            request = socket.recv(timeout=cfg.remote.connect_timeout)
        except (ConnectionClosed, TimeoutError):
            return
        if request == "check:" + profile:
            socket.send(profile)
            return
        if request != "run:" + profile:
            socket.send(f"Expected evaluation profile {profile}")
            return
        if not session.acquire(blocking=False):
            socket.send("Another UR evaluation is already connected.")
            return
        try:
            socket.send(profile)
            evaluate(socket)
        except ConnectionClosed as error:
            get_logger().warning(
                "UR control connection closed before evaluation finished (%s).",
                error,
            )
        except Exception:
            get_logger().exception("UR control evaluation session failed.")
        finally:
            session.release()
        get_logger().info("Waiting for a new control session.")

    return serve(handle, _HOST, int(cfg.remote.port), origins=[None], **_SOCKET_OPTIONS)


class ReceiveWork:
    """Support both polling by the RTC controller and awaiting by the rollout."""

    def __init__(self, future):
        self._future = future

    def done(self):
        return self._future.done()

    def wait(self):
        return self._future.result()

    async def async_wait(self):
        return await asyncio.wrap_future(self._future)


class EvaluationSocket:
    """Transfer native worker payloads and bound waits for control-side actions."""

    def __init__(self, socket, cfg, *, control: bool):
        self.socket = socket
        self.control = control
        self.remote = cfg.remote
        self.action_shape = (
            1,
            int(cfg.rollout.model.num_action_chunks),
            int(cfg.rollout.model.action_dim),
        )
        self.timeout = None
        self.receiver = ThreadPoolExecutor(max_workers=1)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.socket.close()
        finally:
            self.receiver.shutdown()

    def send(self, data):
        if self.control:
            warmup = (
                data.request_type == "warmup"
                if isinstance(data, RTCRequest)
                else bool(data["ur_eval_warmup"].any())
            )
            self.timeout = (
                self.remote.warmup_timeout if warmup else self.remote.response_timeout
            )
        self.socket.send(msgpack.packb(data, default=_encode_extension))

    def _receive(self, timeout, merge_fn):
        try:
            payload = self.socket.recv(timeout=timeout)
        except TimeoutError as error:
            raise TimeoutError(
                f"No UR inference response within {timeout:g} s."
            ) from error
        if not isinstance(payload, bytes):
            raise ValueError("Expected a binary UR evaluation message.")
        data = msgpack.unpackb(payload, ext_hook=_decode_extension)
        if self.control:
            actions = data.actions if isinstance(data, RTCActionResponse) else data
            if (
                not isinstance(actions, (torch.Tensor, np.ndarray))
                or actions.shape != self.action_shape
                or not bool(
                    torch.isfinite(actions).all()
                    if isinstance(actions, torch.Tensor)
                    else np.isfinite(actions).all()
                )
            ):
                raise ValueError(
                    f"Expected finite UR actions of shape {self.action_shape}."
                )
        return merge_fn([data]) if merge_fn is not None else data

    def receive(self, *, async_op=False, merge_fn=None):
        if async_op:
            return ReceiveWork(
                self.receiver.submit(self._receive, self.timeout, merge_fn)
            )
        return self._receive(self.timeout, merge_fn)
