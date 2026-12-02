"""Generalized advantage estimation and task sampling."""
import numpy as np
import torch


def gae(rewards, values, next_values, terminal, durations, gamma, lam, discount_unit="env_step"):
    """One contiguous environment stream; rewards are discounted within each chunk.

    gamma is per primitive environment step; lambda is per policy decision.
    Finite-horizon failures and successes terminate; rollout boundaries bootstrap.
    """
    adv = torch.zeros_like(values)
    carry = torch.zeros((), dtype=values.dtype)
    for t in reversed(range(len(values))):
        continuation = 1.0 - terminal[t].float()
        discount = gamma if discount_unit == "chunk" else gamma ** int(durations[t])
        delta = rewards[t] + discount * continuation * next_values[t] - values[t]
        carry = delta + discount * lam * continuation * carry
        adv[t] = carry
    return adv, adv + values


class TaskSampler:
    """Fixed-task sampling with an independent generator for reset states and seeds."""
    def __init__(self, task_id=6, seed=42):
        self.task_id = task_id
        self.rng = np.random.default_rng(seed)

    def sample(self):
        return self.task_id

    def state_dict(self):
        return {"rng": self.rng.bit_generator.state, "task_id": self.task_id}

    def load_state_dict(self, state):
        if state["task_id"] != self.task_id:
            raise ValueError("Cannot restore a sampler for a different task")
        self.rng.bit_generator.state = state["rng"]
