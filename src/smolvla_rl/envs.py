# Copyright 2025-2026 The RLinf Authors.
# Copyright 2026 SmolVLA-RL contributors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     https://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Adapted for SmolVLA-RL; upstream references are listed in NOTICE.

"""Spawn-based LIBERO workers; each worker owns its MuJoCo/EGL context."""
import multiprocessing as mp
import os
import signal
import random
import traceback
import time
from pathlib import Path
import hashlib
import numpy as np
from .env_lifecycle import safe_libero_environment, worker_event


def observation(raw, language):
    quat = np.asarray(raw["robot0_eef_quat"], dtype=np.float32)
    w = np.clip(quat[3], -1, 1)
    den = np.sqrt(max(0, 1 - w * w))
    axis = np.zeros(3, dtype=np.float32) if den < 1e-6 else quat[:3] / den * (2 * np.arccos(w))
    return {
        "camera1": np.ascontiguousarray(raw["agentview_image"][::-1, ::-1]),
        "camera2": np.ascontiguousarray(raw["robot0_eye_in_hand_image"][::-1, ::-1]),
        "state": np.concatenate([raw["robot0_eef_pos"], axis, raw["robot0_gripper_qpos"]]).astype(np.float32),
        "task": language,
    }


def step_action_chunk(env, actions, steps, config):
    """Skip camera work between decisions, including a fresh image on early termination."""
    actions = np.asarray(actions, dtype=np.float32)
    if actions.ndim != 2 or actions.shape[1] != 7 or not len(actions) or not np.isfinite(actions).all():
        raise ValueError("Expected nonempty finite [chunk, 7] actions")
    core = env
    while hasattr(core, "env"):
        core = core.env
    cameras = []
    if config.skip_intermediate_renders:
        for name in ("agentview_image", "robot0_eye_in_hand_image"):
            observable = core._observables[name]
            cameras.append((observable, observable.is_enabled()))
    def enable_cameras(enabled):
        # set_enabled() resets observable buffers; preserve them as RLinf does.
        for observable, original in cameras:
            observable._enabled = original and enabled
    rewards, success, done = [], False, False
    try:
        for index, action in enumerate(actions):
            render = index == len(actions) - 1
            enable_cameras(render)
            raw, _, env_done, _ = env.step(np.clip(action, -1, 1))
            steps += 1
            success = bool(env.check_success())
            rewards.append(float(success))
            done = success or bool(env_done) or steps >= config.max_episode_steps
            if done:
                if cameras and not render:
                    enable_cameras(True)
                    # Do not take an extra physics step just to obtain terminal pixels.
                    raw = core._get_observations(force_update=True)
                break
    finally:
        enable_cameras(True)
    return {"raw": raw, "rewards": rewards, "done": done, "success": success, "episode_steps": steps}


def _worker(conn, config, stopping, worker_index):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    env = None
    failure = None
    try:
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]
        if visible.isdigit():
            os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", visible)
        identity = {"pid": os.getpid(), "ppid": os.getppid(), "worker_index": worker_index,
                    "rank": int(os.environ.get("RANK", "0")),
                    "egl_device": os.environ.get("MUJOCO_EGL_DEVICE_ID")}
        worker_event("libero_worker_started", **identity)
        from libero.libero import benchmark, get_libero_path
        OffScreenRenderEnv = safe_libero_environment()
        suite = benchmark.get_benchmark_dict()[config.suite]()
        current_task, steps = None, 0
        conn.send((True, {"n_tasks": suite.n_tasks,
            "init_counts": [len(suite.get_task_init_states(i)) for i in range(suite.n_tasks)],
            "worker": identity}))
        while not stopping.is_set():
            if not conn.poll(0.2):
                continue
            op, data = conn.recv()
            if op == "close":
                break
            if op == "reset":
                task_id, init_id, seed = data
                task = suite.get_task(task_id)
                if current_task != task_id or config.fresh_reset:
                    worker_event("libero_environment_replacing", task_id=task_id, seed=seed,
                                 worker_index=worker_index)
                    previous, env = env, None
                    if previous is not None:
                        previous.close()
                    del previous
                    if config.fresh_reset:
                        np.random.seed(seed)
                        random.seed(seed)
                    env = OffScreenRenderEnv(
                        bddl_file_name=str(Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file),
                        camera_heights=config.image_size, camera_widths=config.image_size,
                    )
                    current_task = task_id
                env.seed(seed)
                env.reset()
                worker_event("libero_environment_ready", task_id=task_id, seed=seed,
                             worker_index=worker_index)
                states = suite.get_task_init_states(task_id)
                state = states[init_id % len(states)]
                raw = env.set_init_state(state)
                for _ in range(config.settle_steps):
                    raw, _, _, _ = env.step(np.array([0, 0, 0, 0, 0, 0, -1], dtype=np.float32))
                steps = 0
                obs = observation(raw, task.language)
                physics = hashlib.sha256()
                for value in (env.env.sim.get_state().flatten(), env.env.sim.model.body_pos, env.env.sim.model.body_quat):
                    physics.update(np.ascontiguousarray(value).tobytes())
                pixels = hashlib.sha256()
                for key in ("camera1", "camera2", "state"):
                    pixels.update(obs[key].tobytes())
                obs["reset_physics_sha256"], obs["reset_observation_sha256"] = physics.hexdigest(), pixels.hexdigest()
                conn.send((True, (obs,
                    hashlib.sha256(np.asarray(state).tobytes()).hexdigest())))
            elif op == "step":
                result = step_action_chunk(env, data, steps, config)
                steps = result["episode_steps"]
                result["obs"] = observation(result.pop("raw"), suite.get_task(current_task).language)
                conn.send((True, result))
            else:
                raise ValueError(op)
    except (EOFError, BrokenPipeError) as error:
        if not stopping.is_set():
            failure = error
    except BaseException as error:
        failure = error
    finally:
        try:
            if env is not None:
                env.close()
        except BaseException as error:
            if failure is None:
                failure = error
            else:
                failure.add_note(f"Environment cleanup failed: {error!r}")
        finally:
            try:
                if failure is not None:
                    message = "".join(traceback.format_exception(failure))
                    worker_event("libero_worker_failed", worker_index=worker_index, error=message)
                    if not stopping.is_set():
                        try:
                            conn.send((False, message))
                        except (BrokenPipeError, EOFError, OSError):
                            pass
            finally:
                conn.close()
                worker_event("libero_worker_stopped", worker_index=worker_index)
    if failure is not None:
        raise failure


class ParallelLibero:
    # Each phase is a pool-wide deadline, rather than a timeout per worker.
    shutdown_timeout = 5.0

    def __init__(self, config):
        context = mp.get_context("spawn")
        self.pipes, self.processes = [], []
        self.worker_metadata = []
        self._stopping = context.Event()
        try:
            for index in range(config.num_envs):
                parent, child = context.Pipe()
                self.pipes.append(parent)
                try:
                    process = context.Process(target=_worker, args=(child, config, self._stopping, index),
                                              daemon=True)
                    self.processes.append(process)
                    previous_sigint = signal.signal(signal.SIGINT, signal.SIG_IGN)
                    try:
                        process.start()
                    finally:
                        signal.signal(signal.SIGINT, previous_sigint)
                finally:
                    child.close()
            metadata = self._metadata(0)
            self.n_tasks, self.init_counts = metadata["n_tasks"], metadata["init_counts"]
            if min(self.init_counts) < 2:
                raise ValueError("Need at least two initial states for a held-out evaluation split")
            for i in range(1, config.num_envs):
                if self._metadata(i) != metadata:
                    raise ValueError(f"LIBERO worker {i} has inconsistent task metadata")
        except BaseException as error:
            try:
                self.close()
            except BaseException as cleanup_error:
                error.add_note(f"Worker startup cleanup failed: {cleanup_error!r}")
            raise

    def _metadata(self, index):
        metadata = self._recv(index)
        self.worker_metadata.append(metadata.pop("worker"))
        return metadata

    def _recv(self, index):
        if not self.pipes[index].poll(180):
            raise TimeoutError(f"LIBERO worker {index} timed out")
        ok, result = self.pipes[index].recv()
        if not ok:
            raise RuntimeError(result)
        return result

    def reset(self, index, task, init_id, seed):
        self.pipes[index].send(("reset", (task, init_id, seed)))
        return self._recv(index)

    def reset_many(self, requests):
        for index, task, init_id, seed in requests:
            self.pipes[index].send(("reset", (task, init_id, seed)))
        return [self._recv(request[0]) for request in requests]

    def step(self, indices, chunks):
        for i, chunk in zip(indices, chunks, strict=True):
            self.pipes[i].send(("step", chunk))
        return [self._recv(i) for i in indices]

    def close(self):
        self._stopping.set()
        # Closing the parent endpoints wakes workers blocked in recv/send. Do
        # not send another command into a pipe whose worker may be unresponsive.
        for conn in self.pipes:
            try:
                conn.close()
            except OSError:
                pass
        self.pipes.clear()
        live = [p for p in self.processes if p.pid is not None]
        forced, errors = set(), []
        for action in (None, "terminate", "kill"):
            if action is not None:
                for process in live:
                    worker_event("libero_worker_force_stop", child_pid=process.pid, action=action)
                    try:
                        getattr(process, action)()
                        forced.add(process.pid)
                    except ProcessLookupError:
                        pass
                    except OSError as error:
                        errors.append(f"{action} PID {process.pid}: {error!r}")
            deadline = time.monotonic() + self.shutdown_timeout
            for process in live:
                process.join(timeout=max(0., deadline - time.monotonic()))
            live = [process for process in live if process.is_alive()]
            if not live:
                break
        for process in self.processes:
            if process not in live:
                if (process.pid is not None and process.pid not in forced
                        and process.exitcode not in (None, 0)):
                    errors.append(f"PID {process.pid} exited with code {process.exitcode}")
                process.close()
        self.processes = live
        if live:
            raise RuntimeError(f"LIBERO workers did not exit after kill: {[p.pid for p in live]}")
        if errors:
            raise RuntimeError("LIBERO worker shutdown errors: " + "; ".join(errors))

    def __enter__(self):
        return self

    def __exit__(self, exc_type, error, tb):
        try:
            self.close()
        except BaseException as cleanup_error:
            if error is None:
                raise
            error.add_note(f"Worker shutdown failed: {cleanup_error!r}")
