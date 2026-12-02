from dataclasses import asdict, dataclass
from pathlib import Path
import json
import math
import random
import numpy as np
import torch
import yaml


@dataclass
class Config:
    model: str = 'models/smolvla_libero'
    backbone: str = 'models/SmolVLM2-500M-Video-Instruct'
    device: str = 'cuda'
    seed: int = 42
    suite: str = "libero_10"
    task_id: int = 6
    num_envs: int = 64
    image_size: int = 256
    max_episode_steps: int = 520
    settle_steps: int = 10
    fresh_reset: bool = True
    action_steps: int = 10
    denoise_steps: int = 5
    likelihood_mode: str = 'flow_sde'
    total_env_steps: int = 2662400
    rollout_env_steps: int = 133120
    gamma: float = 0.99
    gae_lambda: float = 0.98
    ppo_epochs: int = 1
    minibatch_size: int = 512
    microbatch_size: int = 64
    actor_lr: float = 1e-06
    critic_lr: float = 0.0001
    critic_architecture: str = 'rlinf'
    clip_ratio: float = 0.1
    value_clip: float = 0.2
    value_coef: float = 1.0
    max_grad_norm: float = 1.0
    gradient_clip_mode: str = 'separate'
    checkpoint_keep: int = 20
    wandb_mode: str = 'offline'
    wandb_project: str = "smolvla-rl"
    training_backend: str = 'ddp'
    world_size: int = 4
    max_iterations: int = 20
    rollout_epochs: int = 4
    discount_unit: str = 'chunk'
    sde_noise_level: float = 0.5
    advantage_normalization: str = 'rank'
    huber_delta: float = 10.0
    adam_beta2: float = 0.95
    weight_decay: float = 0.01
    lr_min_ratio: float = 0.1
    activation_checkpointing: bool = False
    skip_intermediate_renders: bool = True

    def validate(self):
        if (self.training_backend != "ddp" or self.likelihood_mode != "flow_sde"
                or self.critic_architecture != "rlinf" or self.advantage_normalization != "rank"
                or self.gradient_clip_mode != "separate" or self.discount_unit != "chunk"):
            raise ValueError("The supported PPO protocol uses DDP, Flow-SDE, rank normalization and separate clipping")
        if self.suite != "libero_10" or type(self.task_id) is not int or not 0 <= self.task_id < 10:
            raise ValueError("Specify one LIBERO-10 task ID in [0, 9]")
        for key in ("num_envs", "image_size", "max_episode_steps", "action_steps", "denoise_steps",
                    "total_env_steps", "rollout_env_steps", "ppo_epochs", "minibatch_size", "microbatch_size",
                    "checkpoint_keep", "world_size", "max_iterations", "rollout_epochs"):
            if type(getattr(self, key)) is not int or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be a positive integer")
        for key in ("actor_lr", "critic_lr", "max_grad_norm", "sde_noise_level", "huber_delta", "clip_ratio", "value_clip"):
            if not math.isfinite(getattr(self, key)) or getattr(self, key) <= 0:
                raise ValueError(f"{key} must be finite and positive")
        for key in ("gamma", "gae_lambda", "lr_min_ratio", "adam_beta2"):
            if not 0 <= getattr(self, key) <= 1:
                raise ValueError(f"{key} must be in [0, 1]")
        if self.denoise_steps < 2 or self.settle_steps < 0 or not self.fresh_reset:
            raise ValueError("Use at least two denoising steps, nonnegative settling and fresh environment resets")
        if self.num_envs % self.world_size or self.max_episode_steps % self.action_steps:
            raise ValueError("Environment count and horizon must divide ranks and chunks")
        if self.minibatch_size % (self.world_size * self.microbatch_size):
            raise ValueError("Global batch must divide world_size * microbatch_size")
        slots = self.num_envs * self.rollout_epochs * (self.max_episode_steps // self.action_steps)
        if slots % self.minibatch_size:
            raise ValueError("Fixed rollout slots must divide global batch size")
        return self


def load_config(path, overrides=()):
    path = Path(path)
    data = (json.loads(path.read_text()) if path.suffix == ".json" else yaml.safe_load(path.read_text())) or {}
    for item in overrides:
        k, v = item.split("=", 1)
        data[k] = yaml.safe_load(v)
    # YAML 1.1 treats values such as 1e-7 as strings. Accept standard numeric CLI notation.
    for k, v in data.items():
        kind = Config.__annotations__.get(k)
        if isinstance(v, str):
            if kind in (float, float | None):
                data[k] = float(v)
            elif kind is int:
                data[k] = int(v)
    return Config(**data).validate()


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def config_dict(config):
    return asdict(config)
