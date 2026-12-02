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

"""Synchronous multi-GPU rollout and PPO with fixed trajectory counts."""
import argparse
from contextlib import nullcontext
from dataclasses import replace
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time
import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from .algorithms import TaskSampler
from .config import config_dict, load_config, seed_all, write_json
from .envs import ParallelLibero
from .fixed_rollout import FixedTrajectoryCollector
from .policy import SmolVLAPPO
from .schedules import learning_rates
from .gradients import GRADIENT_METRICS, clip_policy_gradients
from .storage import Logger


RESUME_RUNTIME_FIELDS = {"wandb_mode", "device", "microbatch_size", "activation_checkpointing",
                         "skip_intermediate_renders"}

def resume_config_changes(previous, config):
    changes = {k: {"before": previous.get(k, getattr(type(config)(), k)), "after": v}
               for k, v in config_dict(config).items()
               if previous.get(k, getattr(type(config)(), k)) != v}
    forbidden = set(changes) - RESUME_RUNTIME_FIELDS
    if forbidden:
        raise ValueError(f"Resume configuration changed: {sorted(forbidden)}")
    return changes


def normalized_advantages(rows, device):
    values = torch.stack([r["advantage"] for r in rows]).to(device)
    mask = torch.tensor([r["valid"] for r in rows], device=device, dtype=torch.bool)
    selected = values[mask]
    if not selected.numel():
        return torch.zeros_like(values), 0.
    mean = selected.mean()
    std = selected.std() if selected.numel() > 1 else selected.new_zeros(())
    return ((values - mean) / (std + 1e-5)).masked_fill(~mask, 0), std.item()


def aligned_loss(logp, old_logp, advantage, value, old_value, returns, weights, config):
    """RLinf OpenPI chunk PPO with a clipped Huber critic loss."""
    valid = weights > 0
    delta = torch.where(valid, logp - old_logp, torch.zeros_like(logp))
    ratio = delta.exp()
    actor = torch.maximum(-advantage * ratio,
        -advantage * ratio.clamp(1 - config.clip_ratio, 1 + config.clip_ratio))
    clipped = old_value + (value - old_value).clamp(-config.value_clip, config.value_clip)
    def huber(error):
        absolute = error.abs()
        quadratic = absolute.clamp(max=config.huber_delta)
        return 0.5 * quadratic.square() + config.huber_delta * (absolute - quadratic)
    critic = torch.maximum(huber(returns - value), huber(returns - clipped))
    actor_loss, critic_loss = (actor * weights).mean(), (critic * weights).mean()
    count = valid.sum()
    stats = torch.stack([((ratio.detach() - 1 - delta.detach()) * valid).sum(),
        (((ratio.detach() - 1).abs() > config.clip_ratio) * valid).sum(), count])
    return actor_loss + config.value_coef * critic_loss, actor_loss, critic_loss, stats


def update_distributed(ddp, optimizer, rows, config, updates=0):
    policy, world = ddp.module, dist.get_world_size()
    device = policy.device
    per_rank = config.minibatch_size // world
    accumulation = per_rank // config.microbatch_size
    if len(rows) % per_rank:
        raise ValueError("Rank-local rollout slots do not divide the effective local batch")
    advantages, scale = normalized_advantages(rows, device)
    totals = torch.zeros(6 + len(GRADIENT_METRICS), dtype=torch.float64, device=device)
    replay_error = torch.zeros((), device=device)
    for epoch in range(config.ppo_epochs):
        for batch_index, indices in enumerate(torch.randperm(len(rows)).split(per_rank)):
            optimizer.zero_grad(set_to_none=True)
            for micro_index, micro in enumerate(indices.split(config.microbatch_size)):
                selected = [rows[int(i)] for i in micro]
                def stack(key):
                    return torch.stack([r[key] for r in selected]).to(device)
                # The forward must also be inside no_sync; only the last backward reduces gradients.
                context = ddp.no_sync() if micro_index + 1 < accumulation else nullcontext()
                with context:
                    observations = [r["obs"] for r in selected]
                    logp, value = ddp(observations, stack("chain"), stack("denoise_index"))
                    weights = torch.tensor([r["loss_weight"] for r in selected], device=device)
                    loss, actor, critic, stats = aligned_loss(logp, stack("logp"), advantages[micro.to(device)],
                        value, stack("value"), stack("returns"), weights, config)
                    if epoch == 0 and batch_index == 0:
                        replay_error = torch.maximum(replay_error, (logp.detach() - stack("logp")).abs().max())
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite PPO loss")
                    (loss / accumulation).backward()
                totals[:3] += torch.stack([loss.detach(), actor.detach(), critic.detach()]).double()
                totals[3:6] += stats.double()
            if epoch == 0 and batch_index == 0:
                dist.all_reduce(replay_error, op=dist.ReduceOp.MAX)
                if replay_error.item() > 0.02:
                    raise RuntimeError(f"Unchanged policy replay error: {replay_error.item()}")
            gradient_metrics = clip_policy_gradients(policy, config)
            totals[6:] += torch.stack([gradient_metrics[k] for k in GRADIENT_METRICS]).double()
            optimizer.step()
            updates += 1
    dist.all_reduce(totals)
    steps = len(rows) // per_rank * config.ppo_epochs
    calls = steps * accumulation * world
    count = totals[5].clamp_min(1)
    return {"train/loss": (totals[0] / calls).item(), "train/policy_loss": (totals[1] / calls).item(),
        "train/value_loss": (totals[2] / calls).item(), "train/approx_kl": (totals[3] / count).item(),
        "train/clip_fraction": (totals[4] / count).item(),
        **{f"train/{key}": (totals[6 + i] / (steps * world)).item()
           for i, key in enumerate(GRADIENT_METRICS)},
        "train/replay_logp_max_error": replay_error.item(), "train/advantage_std": scale,
        "train/optimizer_updates_this_iteration": steps, "train/optimizer_updates": updates,
        "train/slots_applied": len(rows) * world * config.ppo_epochs,
        "train/valid_samples_applied": int(totals[5].item()),
        "train/gradient_accumulation": accumulation, "train/world_size": world}, updates


def rank_state(sampler, device):
    return {"sampler": sampler.state_dict(), "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state(device)}


def restore_rank_state(state, sampler, device):
    sampler.load_state_dict(state["sampler"])
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state(state["cuda"], device)


def verify_replicas(policy):
    digest = hashlib.sha256()
    for name, parameter in policy.named_parameters():
        if parameter.requires_grad:
            digest.update(name.encode())
            digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
    signatures = [None] * dist.get_world_size()
    dist.all_gather_object(signatures, digest.hexdigest())
    if len(set(signatures)) != 1:
        raise RuntimeError(f"Distributed parameters diverged: {signatures}")
    return signatures[0]


def save_distributed(root, policy, optimizer, sampler, counters, config, signature):
    states = [None] * dist.get_world_size()
    dist.all_gather_object(states, rank_state(sampler, policy.device))
    target = root / "checkpoints" / f"step_{counters['env_steps']:012d}.pt"
    if dist.get_rank() == 0:
        target.parent.mkdir(exist_ok=True)
        state = {"format_version": 2, "adapter": policy.adapter_state(), "optimizer": optimizer.state_dict(),
            "feature_signature": policy.feature_signature, "config": config_dict(config),
            "counters": counters, "rank_states": states, "world_size": dist.get_world_size(),
            "replica_sha256": signature}
        temporary = target.with_suffix(".tmp")
        torch.save(state, temporary)
        temporary.replace(target)
        write_json(target.parent / "latest.json", {"path": target.name, **counters})
        for old in sorted(target.parent.glob("step_*.pt"))[:-config.checkpoint_keep]:
            old.unlink()
    dist.barrier()
    return target


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/ppo.yaml")
    parser.add_argument("--output", required=True)
    parser.add_argument("--resume")
    parser.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    config = load_config(args.config, args.set)
    if config.training_backend != "ddp":
        raise ValueError("Distributed entry requires training_backend=ddp")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", timeout=timedelta(minutes=60), device_id=torch.device(f"cuda:{local_rank}"))
    rank, world = dist.get_rank(), dist.get_world_size()
    if world != config.world_size:
        raise ValueError(f"Expected {config.world_size} ranks, received {world}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1,2,3").split(",")
    os.environ["MUJOCO_EGL_DEVICE_ID"] = visible[local_rank]
    root = Path(args.output)
    if (root / "config.json").exists() and not args.resume:
        raise FileExistsError("Use a new run directory or --resume")
    root.mkdir(parents=True, exist_ok=True)
    local = replace(config, device=f"cuda:{local_rank}", num_envs=config.num_envs // world)
    seed_all(config.seed)
    policy = SmolVLAPPO(local)
    ddp = DDP(policy, device_ids=[local_rank], broadcast_buffers=False, gradient_as_bucket_view=True)
    optimizer = torch.optim.AdamW([
        {"params": policy.actor_parameters(), "lr": config.actor_lr},
        {"params": policy.critic.parameters(), "lr": config.critic_lr}],
        betas=(0.9, config.adam_beta2), eps=1e-8, weight_decay=config.weight_decay)
    seed_all(config.seed + rank * 100003)
    sampler = TaskSampler(seed=config.seed + rank * 100003, task_id=config.task_id)
    counters = {"env_steps": 0, "iteration": 0, "updates": 0, "trajectories": 0}
    resume_changes = {}
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if state["world_size"] != world or state["feature_signature"] != policy.feature_signature:
            raise ValueError("Checkpoint world size or frozen features differ")
        resume_changes = resume_config_changes(state["config"], config)
        policy.load_adapter(state["adapter"])
        optimizer.load_state_dict(state["optimizer"])
        counters = state["counters"]
        restore_rank_state(state["rank_states"][rank], sampler, policy.device)
        del state
    signature = verify_replicas(policy)
    log = Logger(root, config) if rank == 0 else None
    if rank == 0:
        if args.resume:
            with (root / "resume-history.jsonl").open("a") as file:
                file.write(json.dumps({"checkpoint": args.resume, "iteration": counters["iteration"],
                                       "runtime_changes": resume_changes}) + "\n")
        write_json(root / "config.json", config_dict(config))
        write_json(root / "execution.json", {"world_size": world, "gpu_ids": visible,
            "environments_per_rank": local.num_envs, "trajectories_per_iteration": config.num_envs * config.rollout_epochs,
            "microbatch_per_rank": config.microbatch_size, "gradient_accumulation": config.minibatch_size // world // config.microbatch_size,
            "global_batch": config.minibatch_size, "initial_replica_sha256": signature,
            "activation_checkpointing": config.activation_checkpointing,
            "skip_intermediate_renders": config.skip_intermediate_renders,
            "denoise_steps": config.denoise_steps, "ppo_epochs": config.ppo_epochs,
            "optimizer_updates_per_iteration": (config.num_envs * config.rollout_epochs
                * (config.max_episode_steps // config.action_steps) // config.minibatch_size * config.ppo_epochs),
            "gradient_clip_mode": config.gradient_clip_mode, "max_grad_norm": config.max_grad_norm,
            "critic_architecture": config.critic_architecture,
            "advantage_normalization": config.advantage_normalization,
            "resume_checkpoint": args.resume, "resume_iteration": counters["iteration"]})
    stop = [False]
    def request_stop(*_):
        stop[0] = True
    signal.signal(signal.SIGTERM, request_stop)
    signal.signal(signal.SIGINT, request_stop)
    def status(phase, **extra):
        if rank == 0:
            write_json(root / "status.json", {"status": phase, **counters, **extra})
    try:
        status("initializing_environments")
        with ParallelLibero(local) as envs:
            collector = FixedTrajectoryCollector(envs, policy, sampler, local, root / "trajectories", rank)
            while counters["iteration"] < config.max_iterations:
                stopping = torch.tensor(int(stop[0]), device=policy.device)
                dist.all_reduce(stopping, op=dist.ReduceOp.MAX)
                if stopping.item():
                    break
                started = time.perf_counter()
                status("collecting")
                rows, metrics = collector.collect()
                keys = sorted(metrics)
                values = torch.tensor([metrics[k] for k in keys], dtype=torch.float64, device=policy.device)
                dist.all_reduce(values)
                metrics = dict(zip(keys, values.cpu().tolist()))
                counters["env_steps"] += int(metrics["rollout/env_steps"])
                counters["trajectories"] += int(metrics["rollout/completed_episodes"])
                metrics["rollout/success_rate"] = metrics["rollout/successes"] / metrics["rollout/completed_episodes"]
                rollout_finished = time.perf_counter()
                status("updating")
                for group, rate in zip(optimizer.param_groups, learning_rates(config, counters["iteration"])):
                    group["lr"] = rate
                updated, counters["updates"] = update_distributed(ddp, optimizer, rows, local, counters["updates"])
                updated["train/valid_samples_applied"] = int(metrics["rollout/decisions"]) * config.ppo_epochs
                counters["iteration"] += 1
                metrics.update(updated)
                metrics.update(counters)
                metrics.update({"time/rollout_seconds": rollout_finished - started,
                    "time/update_seconds": time.perf_counter() - rollout_finished,
                    "train/actor_lr": optimizer.param_groups[0]["lr"],
                    "train/critic_lr": optimizer.param_groups[1]["lr"],
                    "memory/peak_gib_per_rank": torch.cuda.max_memory_allocated() / 2**30})
                del rows
                optimizer.zero_grad(set_to_none=True)
                signature = verify_replicas(policy)
                metrics["train/replica_sha256"] = signature
                status("saving")
                checkpoint = save_distributed(root, policy, optimizer, sampler, counters, config, signature)
                metrics["time/iteration_seconds"] = time.perf_counter() - started
                if log:
                    log.log(metrics)
                status("running", checkpoint=str(checkpoint))
            status("complete" if counters["iteration"] == config.max_iterations else "stopped")
    except BaseException as error:
        write_json(root / f"rank-{rank}-failure.json", {"error": repr(error), **counters})
        status("failed", error=repr(error))
        raise
    finally:
        if log:
            log.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
