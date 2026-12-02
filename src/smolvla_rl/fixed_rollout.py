"""Complete fixed-count trajectories, with masked slots after termination."""
import uuid
import torch
from .algorithms import gae
from .storage import save_episode


class FixedTrajectoryCollector:
    def __init__(self, envs, policy, sampler, config, trajectory_dir, rank=0):
        self.envs, self.policy, self.sampler, self.config = envs, policy, sampler, config
        self.directory, self.rank = trajectory_dir, rank
        self.run_id, self.completed = uuid.uuid4().hex[:12], 0

    @torch.no_grad()
    def collect(self):
        c = self.config
        horizon = c.max_episode_steps // c.action_steps
        rows, used, successes = [], 0, 0
        task_counts = torch.zeros(10, dtype=torch.long)
        task_successes = torch.zeros(10, dtype=torch.long)
        for epoch in range(c.rollout_epochs):
            requests = []
            for i in range(c.num_envs):
                task = self.sampler.sample()
                count = self.envs.init_counts[task]
                initial = int(self.sampler.rng.integers(min(50, count // 2), count))
                seed = int(self.sampler.rng.integers(0, 2**31 - 1))
                requests.append((i, task, initial, seed))
            obs = [item[0] for item in self.envs.reset_many(requests)]
            origins = [{"init_id": request[2], "seed": request[3], **{
                key: observation[key] for key in ("reset_physics_sha256", "reset_observation_sha256")
                if key in observation}} for request, observation in zip(requests, obs)]
            streams, features = [[] for _ in obs], [[] for _ in obs]
            active = list(range(c.num_envs))
            for _ in range(horizon):
                # Keep the inference batch shape fixed; finished slots are not stepped.
                sample = self.policy.sample(obs)
                results = self.envs.step(active, [sample["actions"][i] for i in active])
                continuing = []
                for i, result in zip(active, results):
                    duration = len(result["rewards"])
                    used += duration
                    row = {"obs": obs[i], "chain": sample["chain"][i].cpu(),
                        "denoise_index": sample["denoise_indices"][i].cpu(),
                        "logp": sample["logp"][i].cpu(), "value": sample["value"][i].cpu(),
                        "reward": sum(result["rewards"]), "terminal": result["done"],
                        "duration": duration, "valid": True, "task_id": requests[i][1]}
                    streams[i].append(row)
                    features[i].append((sample["features"][i].cpu().numpy(),
                                        sample["normalized_actions"][i].cpu().numpy()))
                    obs[i] = result["obs"]
                    if result["done"]:
                        task, success = requests[i][1], bool(result["success"])
                        successes += int(success)
                        task_counts[task] += 1
                        task_successes[task] += int(success)
                        save_episode(self.directory, f"{self.run_id}-r{self.rank}-{self.completed:08d}",
                            features[i], success, task, {**origins[i], "episode_steps": result["episode_steps"],
                            "action_steps": c.action_steps, "feature_dim": self.policy.feature_dim,
                            "model": c.model, "feature_signature": self.policy.feature_signature,
                            "likelihood_mode": c.likelihood_mode})
                        self.completed += 1
                    else:
                        continuing.append(i)
                active = continuing
                if not active:
                    break
            if active:
                raise RuntimeError("Fixed rollout ended before all trajectories terminated")
            for stream in streams:
                values = torch.stack([r["value"] for r in stream])
                next_values = torch.cat([values[1:], torch.zeros_like(values[:1])])
                advantages, returns = gae(torch.tensor([r["reward"] for r in stream]), values,
                    next_values, torch.tensor([r["terminal"] for r in stream]),
                    torch.tensor([r["duration"] for r in stream]), c.gamma, c.gae_lambda, "chunk")
                episode_steps = sum(r["duration"] for r in stream)
                for row, advantage, ret in zip(stream, advantages, returns):
                    row.update(advantage=advantage, returns=ret,
                               loss_weight=c.max_episode_steps / episode_steps)
                rows.extend(stream)
                # Padding is excluded from GAE, normalization, loss, and metrics.
                rows.extend([{**stream[-1], "valid": False, "loss_weight": 0.}
                             for _ in range(horizon - len(stream))])
        episodes = c.num_envs * c.rollout_epochs
        assert len(rows) == episodes * horizon
        return rows, {"rollout/env_steps": used, "rollout/slots": len(rows),
            "rollout/nominal_env_steps": episodes * c.max_episode_steps,
            "rollout/decisions": sum(r["valid"] for r in rows),
            "rollout/completed_episodes": episodes, "rollout/successes": successes,
            **{f"rollout/task_{i}_episodes": int(task_counts[i]) for i in range(10)},
            **{f"rollout/task_{i}_successes": int(task_successes[i]) for i in range(10)}}
