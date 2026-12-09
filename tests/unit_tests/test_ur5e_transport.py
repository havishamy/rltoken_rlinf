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

import asyncio
import logging
from importlib.util import find_spec
from queue import Queue
from threading import Thread
from time import monotonic, sleep

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from rlinf.data.schema.embodied_types import RTCActionResponse, RTCRequest

pytestmark = pytest.mark.skipif(
    find_spec("websockets") is None or find_spec("msgpack") is None,
    reason="The optional UR WebSocket dependencies are unavailable.",
)


@pytest.mark.parametrize("rtc", [False, True])
def test_ur_worker_payloads_over_websocket(rtc, caplog, request):
    pytest.importorskip("websockets", minversion="15")
    from websockets.exceptions import ConnectionClosed

    from evaluations.realworld.ur5e_transport import (
        EvaluationSocket,
        connect_control,
        create_evaluation_server,
    )

    cfg = OmegaConf.create(
        {
            "remote": {
                "port": 0,
                "connect_timeout": 2,
                "warmup_timeout": 2,
                "response_timeout": 1,
            },
            "runner": {"async_inference": {"enabled": rtc}},
            "rollout": {
                "model": {
                    "num_action_chunks": 3,
                    "action_dim": 7,
                    "openpi": {"rtc_enabled": rtc},
                }
            },
        }
    )
    obs = {
        "main_images": np.zeros((1, 8, 8, 3), dtype=np.uint8),
        "states": torch.linspace(-1, 1, 19).reshape(1, 19),
        "task_descriptions": ["Insert the block into the mold"],
    }
    actions = torch.arange(21, dtype=torch.float32).reshape(1, 3, 7)
    received = Queue()

    def evaluate(socket):
        with EvaluationSocket(socket, cfg, control=False) as channel:
            request = channel.receive()
            received.put(request)
            reply = (
                RTCActionResponse(
                    actions=actions,
                    model_actions=actions.to(torch.bfloat16),
                    chunk_id=request.chunk_id,
                    guidance_applied=True,
                )
                if rtc
                else actions
            )
            channel.send(reply)
            received.put(channel.receive())

    server = create_evaluation_server(cfg, evaluate)
    cfg.remote.port = server.socket.getsockname()[1]
    serving = Thread(target=server.serve_forever, daemon=True)
    serving.start()

    def stop_server():
        server.shutdown()
        serving.join(timeout=2)
        assert not serving.is_alive(), "The evaluation server did not stop."

    request.addfinalizer(stop_server)
    caplog.set_level(logging.INFO)

    def wait_for_idle(completed_sessions):
        deadline = monotonic() + 2
        while (
            caplog.text.count("Waiting for a new control session.") < completed_sessions
        ):
            assert monotonic() < deadline, "The server did not release the session."
            sleep(0.01)

    with connect_control(cfg, check=True):
        pass
    bad_cfg = cfg.copy()
    bad_cfg.rollout.model.num_action_chunks = 4
    with pytest.raises(RuntimeError, match="rejected"):
        with connect_control(bad_cfg, check=True):
            pytest.fail("The server accepted different action lengths.")
    with connect_control(cfg):
        with pytest.raises(RuntimeError, match="already connected"):
            with connect_control(cfg):
                pytest.fail("The server accepted two active control sessions.")
    wait_for_idle(1)

    with connect_control(cfg) as socket:
        socket.send("invalid observation")
        with pytest.raises(ConnectionClosed):
            socket.recv(timeout=2)
    wait_for_idle(2)
    assert "UR control evaluation session failed." in caplog.text

    for completed_sessions in (3, 4):
        with (
            connect_control(cfg) as socket,
            EvaluationSocket(socket, cfg, control=True) as channel,
        ):
            flags = {"ur_eval_warmup": torch.tensor([True])}
            channel.send(
                RTCRequest(
                    obs=obs, request_type="replan", chunk_id=8, executed_horizon=2
                )
                if rtc
                else {"obs": obs, **flags}
            )
            work = channel.receive(async_op=True)
            reply = asyncio.run(work.async_wait())
            assert work.done()
            torch.testing.assert_close(reply.actions if rtc else reply, actions)
            if rtc:
                assert reply.chunk_id == 8
                assert reply.guidance_applied
                torch.testing.assert_close(
                    reply.model_actions, actions.to(torch.bfloat16)
                )
            channel.send(
                RTCRequest(obs={}, request_type="stop")
                if rtc
                else {**flags, "ur_eval_stop": torch.tensor([True])}
            )
        observation, stop = received.get(timeout=2), received.get(timeout=2)
        incoming = observation.obs if rtc else observation["obs"]
        np.testing.assert_array_equal(incoming["main_images"], obs["main_images"])
        torch.testing.assert_close(incoming["states"], obs["states"])
        assert incoming["task_descriptions"] == obs["task_descriptions"]
        if rtc:
            assert observation.executed_horizon == 2
            assert stop.request_type == "stop"
        else:
            assert bool(stop["ur_eval_stop"].item())
        wait_for_idle(completed_sessions)


def test_ur_control_uses_distinct_warmup_and_action_timeouts():
    pytest.importorskip("websockets", minversion="15")
    from evaluations.realworld.ur5e_transport import EvaluationSocket

    class UnresponsiveConnection:
        def send(self, data):
            pass

        def recv(self, timeout):
            received_timeouts.append(timeout)
            raise TimeoutError

        def close(self):
            pass

    received_timeouts = []
    cfg = OmegaConf.create(
        {
            "remote": {"warmup_timeout": 600, "response_timeout": 5},
            "rollout": {"model": {"num_action_chunks": 3, "action_dim": 7}},
        }
    )
    with EvaluationSocket(UnresponsiveConnection(), cfg, control=True) as channel:
        channel.send(RTCRequest(obs={}, request_type="warmup"))
        with pytest.raises(TimeoutError, match="within 600 s"):
            channel.receive()
        channel.send(RTCRequest(obs={}, request_type="replan"))
        with pytest.raises(TimeoutError, match="within 5 s"):
            channel.receive(async_op=True).wait()
    assert received_timeouts == [600, 5]
