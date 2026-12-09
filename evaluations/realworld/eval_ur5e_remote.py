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

"""Run the original UR environment and rollout workers on separate hosts."""

import asyncio
from contextlib import ExitStack

from evaluations.realworld.ur5e_transport import (
    EvaluationSocket,
    connect_control,
    create_evaluation_server,
)
from rlinf.scheduler import Cluster
from rlinf.utils.logging import get_logger
from rlinf.utils.metric_logger import MetricLogger
from rlinf.utils.metric_utils import compute_evaluate_metrics
from rlinf.utils.placement import HybridComponentPlacement
from rlinf.utils.robot_lifecycle import termination_signals
from rlinf.workers.env.ur5e_eval_worker import (
    URRTCEnvWorker,
    URRTCRolloutWorker,
    URSyncEnvWorker,
    URSyncRolloutWorker,
)


class RemoteEvaluationWorker:
    """Use the socket for the single env-to-rollout route."""

    def send_to(self, group_name, channel, data, *, split_fn=None, **kwargs):
        if isinstance(channel, EvaluationSocket):
            channel.send(split_fn(data, [1])[0] if split_fn is not None else data)
            return None
        return super().send_to(group_name, channel, data, split_fn=split_fn, **kwargs)

    def recv_from(
        self, group_name, channel, *, merge_fn=None, async_op=False, **kwargs
    ):
        if isinstance(channel, EvaluationSocket):
            return channel.receive(merge_fn=merge_fn, async_op=async_op)
        return super().recv_from(
            group_name, channel, merge_fn=merge_fn, async_op=async_op, **kwargs
        )

    async def evaluate_remote(self):
        with (
            connect_control(self.cfg) as socket,
            EvaluationSocket(socket, self.cfg, control=True) as channel,
        ):
            try:
                self.init_worker()
                return await self.evaluate(channel, channel)
            finally:
                self.close()

    async def serve_remote(self):
        loop = asyncio.get_running_loop()

        def evaluate(socket):
            with EvaluationSocket(socket, self.cfg, control=False) as channel:
                asyncio.run_coroutine_threadsafe(
                    self.evaluate(channel, channel), loop
                ).result()

        with create_evaluation_server(self.cfg, evaluate) as server:
            port = server.socket.getsockname()[1]
            self.log_info(f"UR evaluation server ready on ws://127.0.0.1:{port}")
            await asyncio.to_thread(server.serve_forever)


class RemoteSyncEnvWorker(RemoteEvaluationWorker, URSyncEnvWorker):
    """Native synchronous UR control with a remote policy."""


class RemoteRTCEnvWorker(RemoteEvaluationWorker, URRTCEnvWorker):
    """Native asynchronous UR control with a remote policy."""


class RemoteSyncRolloutWorker(RemoteEvaluationWorker, URSyncRolloutWorker):
    """Native synchronous inference for remote UR control."""


class RemoteRTCRolloutWorker(RemoteEvaluationWorker, URRTCRolloutWorker):
    """Native asynchronous inference for remote UR control."""


def check_remote_evaluation(cfg):
    """Probe the listener and verify the shared inference settings."""
    with connect_control(cfg, check=True):
        get_logger().info("UR evaluation connection and inference settings verified.")


def run_remote_evaluation(cfg):
    """Launch only the worker needed on this host."""
    role = cfg.remote.role
    async_enabled = cfg.runner.async_inference.enabled
    cluster = Cluster(cluster_cfg=cfg.cluster)
    placement = HybridComponentPlacement(cfg, cluster)
    if any(placement.get_world_size(group) != 1 for group in ("env", "rollout")):
        raise ValueError("Remote UR evaluation requires one env and one rollout.")

    with termination_signals(), ExitStack() as cleanup:
        if role == "server":
            rollout_cls = (
                RemoteRTCRolloutWorker if async_enabled else RemoteSyncRolloutWorker
            )
            rollout = rollout_cls.create_group(cfg).launch(
                cluster,
                name=cfg.rollout.group_name,
                placement_strategy=placement.get_strategy("rollout"),
            )
            rollout.init_worker().wait()
            rollout.serve_remote().wait()
            return

        env_cls = RemoteRTCEnvWorker if async_enabled else RemoteSyncEnvWorker
        env = env_cls.create_group(cfg).launch(
            cluster,
            name=cfg.env.group_name,
            placement_strategy=placement.get_strategy("env"),
        )
        cleanup.callback(lambda: env.close().wait())
        results = env.evaluate_remote().wait()
        metrics = {
            f"eval/{key}": value
            for key, value in compute_evaluate_metrics(results).items()
        }
        logger = MetricLogger(cfg)
        try:
            logger.log(step=0, data=metrics)
        finally:
            logger.finish()
        get_logger().info("%s", metrics)
