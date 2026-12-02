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

"""SmolVLA adapter with Flow-SDE PPO and deterministic ODE inference."""
import math
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from safetensors.torch import load_file
from .value_head import make_value_head


def flow_sde_transition(x, velocity, indices, steps, noise_level):
    """RLinf's flow-SDE mean and standard deviation at selected Euler steps."""
    times = torch.cat([torch.linspace(1., 1. / steps, steps, device=x.device),
                       torch.zeros(1, device=x.device)]).to(x.dtype)
    t = times[indices][:, None, None]
    dt = (times[indices] - times[indices + 1])[:, None, None]
    denominator = torch.where(times == 1, times[1], times)
    sigma = noise_level * (times[:-1] / (1 - denominator[:-1])).sqrt()
    sigma = sigma[indices][:, None, None]
    x0, x1 = x - velocity * t, x + velocity * (1 - t)
    mean = x0 * (1 - t + dt) + x1 * (t - dt - sigma.square() * dt / (2 * t))
    return mean, dt.sqrt() * sigma


def transition_log_prob(value, mean, std, action_steps):
    logp = -0.5 * ((value.float() - mean.float()) / std).square() - std.log() - 0.5 * math.log(2 * math.pi)
    return logp[:, :action_steps, :7].flatten(1).sum(1)


def load_exported_policy(path, backbone=None, device="cuda"):
    """Load full exported weights without quantizing small PPO updates to BF16."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from safetensors.torch import load_model
    path = Path(path)
    config = PreTrainedConfig.from_pretrained(path)
    config.device = device
    config.load_vlm_weights = False
    if backbone is not None:
        config.vlm_model_name = str(Path(backbone).resolve())
    policy = SmolVLAPolicy(config).to(device=device, dtype=torch.float32)
    load_model(policy, path / "model.safetensors", strict=True, device=device)
    return policy.eval()


class SmolVLAPPO(nn.Module):
    def __init__(self, config):
        super().__init__()
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
        self.settings = config
        self.device = torch.device(config.device)
        model_path = Path(config.model).resolve()
        lock_path = Path(__file__).resolve().parents[2] / "upstream.lock.json"
        source = json.loads(lock_path.read_text())["models"] if lock_path.exists() else {"model": str(model_path)}
        signature = hashlib.sha256(json.dumps(source, sort_keys=True).encode())
        for name in ("config.json", "policy_preprocessor_step_5_normalizer_processor.safetensors",
                     "policy_postprocessor_step_0_unnormalizer_processor.safetensors"):
            signature.update((model_path / name).read_bytes())
        signature.update(f"pooled-prefix-fp32-v2:action_steps={config.action_steps}".encode())
        self.feature_signature = signature.hexdigest()
        policy_config = PreTrainedConfig.from_pretrained(model_path)
        policy_config.vlm_model_name = str(Path(config.backbone).resolve())
        policy_config.load_vlm_weights = False
        policy_config.train_expert_only = True
        policy_config.freeze_vision_encoder = True
        policy_config.num_steps = config.denoise_steps
        policy_config.device = config.device
        self.policy = SmolVLAPolicy.from_pretrained(model_path, config=policy_config, strict=True)
        if config.action_steps > policy_config.chunk_size:
            raise ValueError("action_steps exceeds checkpoint chunk_size")
        # Prefix features and KV cache must be invariant across PPO updates and OVM training.
        for name, parameter in self.policy.named_parameters():
            parameter.requires_grad_(any(key in name for key in (
                "vlm_with_expert.lm_expert", "action_in_proj", "action_out_proj", "action_time_mlp")))
            if parameter.requires_grad:
                # Small PPO steps need FP32 master weights and Adam moments.
                parameter.data = parameter.data.float()
        # BF16 prefix kernels can change with batch size enough to corrupt a
        # high-dimensional joint likelihood ratio. Use FP32 throughout this adapter.
        self.policy.to(device=self.device, dtype=torch.float32).eval()
        self.feature_dim = self.policy.model.vlm_with_expert.config.text_config.hidden_size + 8
        self.critic = make_value_head(self.feature_dim, config.critic_architecture).to(self.device)
        self.tokenizer = self.policy.model.vlm_with_expert.processor.tokenizer
        self.stats = load_file(str(model_path / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
        self.out_stats = load_file(str(model_path / "policy_postprocessor_step_0_unnormalizer_processor.safetensors"))
        self.trainable_names = [n for n, p in self.policy.named_parameters() if p.requires_grad]

    def _stat(self, stats, feature, kind):
        key = f"{feature}.{kind}"
        if key not in stats:
            raise KeyError(f"Missing {key}; checkpoint stats: {list(stats)}")
        return stats[key].to(self.device)

    def batch(self, observations):
        state = torch.from_numpy(np.stack([o["state"] for o in observations])).to(self.device)
        state = (state - self._stat(self.stats, "observation.state", "mean")) / (
            self._stat(self.stats, "observation.state", "std") + 1e-8)
        result = {"observation.state": state}
        for camera in ("camera1", "camera2"):
            result[f"observation.images.{camera}"] = torch.from_numpy(np.stack(
                [o[camera] for o in observations])).to(self.device).permute(0, 3, 1, 2).float() / 255
        tokens = self.tokenizer([o["task"].rstrip("\n") + "\n" for o in observations],
            padding="max_length", max_length=48, truncation=True, return_tensors="pt")
        result["observation.language.tokens"] = tokens["input_ids"].to(self.device)
        result["observation.language.attention_mask"] = tokens["attention_mask"].bool().to(self.device)
        return result

    @torch.no_grad()
    def prefix(self, observations):
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks
        batch = self.batch(observations)
        images, masks = self.policy.prepare_images(batch)
        state = self.policy.prepare_state(batch)
        model = self.policy.model
        emb, pad, att = model.embed_prefix(images, masks, batch["observation.language.tokens"],
            batch["observation.language.attention_mask"], state=state)
        hidden, cache = model.vlm_with_expert.forward(attention_mask=make_att_2d_masks(pad, att),
            position_ids=pad.long().cumsum(1) - 1, past_key_values=None,
            inputs_embeds=[emb, None], use_cache=True, fill_kv_cache=True)
        pooled = (hidden[0].float() * pad.unsqueeze(-1)).sum(1) / pad.sum(1, keepdim=True).clamp_min(1)
        features = torch.cat([pooled, batch["observation.state"]], -1)
        return pad, cache, features

    def velocity(self, x, t, pad, cache):
        return self.policy.model.denoise_step(prefix_pad_masks=pad, past_key_values=cache,
            x_t=x, timestep=t.to(self.device) if isinstance(t, torch.Tensor) else torch.full(
                (len(x),), t, device=self.device, dtype=torch.float32))

    def decode(self, actions):
        actions = actions[..., :7]
        return actions * (self._stat(self.out_stats, "action", "std") + 1e-8) + self._stat(
            self.out_stats, "action", "mean")

    @torch.no_grad()
    def sample(self, observations, stochastic=True, generator=None, prefix=None, noise=None):
        pad, cache, features = prefix if prefix is not None else self.prefix(observations)
        shape = (len(observations), self.policy.config.chunk_size, self.policy.config.max_action_dim)
        if noise is not None and tuple(noise.shape) != shape:
            raise ValueError("Initial noise shape differs from the policy action chunk")
        x = torch.randn(shape, device=self.device, generator=generator) if noise is None else noise.to(self.device)
        chain, logp = [x], torch.zeros(len(x), device=self.device)
        denoise_indices = torch.zeros(len(x), dtype=torch.long, device=self.device)
        if stochastic:
            # RLinf selects one common denoising index per inference batch.
            denoise_indices.fill_(int(torch.randint(self.settings.denoise_steps, (1,),
                device=self.device, generator=generator).item()))
        dt = 1 / self.settings.denoise_steps
        for step in range(self.settings.denoise_steps):
            time = (float(torch.linspace(1., 1. / self.settings.denoise_steps,
                    self.settings.denoise_steps, device=self.device)[step])
                    if stochastic else 1 - step * dt)
            velocity = self.velocity(x, time, pad, cache)
            mean = x - dt * velocity
            if stochastic and step == int(denoise_indices[0]):
                mean, std = flow_sde_transition(x, velocity, denoise_indices,
                    self.settings.denoise_steps, self.settings.sde_noise_level)
                x = mean + std * torch.randn(shape, device=self.device, generator=generator)
                logp = transition_log_prob(x, mean, std, self.settings.action_steps)
            else:
                x = mean
            chain.append(x)
        mean_actions = x[:, :self.settings.action_steps, :7].clone()
        return {"actions": self.decode(x[:, :self.settings.action_steps]).cpu().numpy(),
                "mean_actions": mean_actions,
                "normalized_actions": x[:, :self.settings.action_steps, :7],
                "denoise_indices": denoise_indices,
                "chain": torch.stack(chain, dim=1), "logp": logp,
                "value": self.critic(features).squeeze(-1), "features": features}

    def replay(self, observations, chain, denoise_indices=None, prefix=None):
        pad, cache, features = self.prefix(observations) if prefix is None else prefix
        chain = chain.to(self.device).detach()
        if denoise_indices is None:
            raise ValueError("Flow-SDE replay requires the sampled denoising indices")
        indices = denoise_indices.to(self.device).long()
        batch = torch.arange(len(chain), device=self.device)
        x, target = chain[batch, indices], chain[batch, indices + 1]
        times = torch.linspace(1., 1. / self.settings.denoise_steps,
                               self.settings.denoise_steps, device=self.device)[indices]
        velocity = self.replay_velocity(lambda z: self.velocity(z, times, pad, cache), x)
        mean, std = flow_sde_transition(x, velocity, indices, self.settings.denoise_steps,
                                        self.settings.sde_noise_level)
        return transition_log_prob(target, mean, std, self.settings.action_steps), self.critic(features).squeeze(-1)

    def replay_velocity(self, function, value):
        if self.settings.activation_checkpointing:
            return checkpoint(function, value, use_reentrant=False)
        return function(value)

    def forward(self, observations, chain, denoise_indices, prefix=None):
        return self.replay(observations, chain, denoise_indices=denoise_indices, prefix=prefix)

    def actor_parameters(self):
        return [p for p in self.policy.parameters() if p.requires_grad]

    def adapter_state(self):
        return {"actor": {n: p.detach().cpu().clone() for n, p in self.policy.named_parameters()
                           if p.requires_grad}, "critic": self.critic.state_dict(),
                "critic_architecture": self.settings.critic_architecture}

    def load_adapter(self, state):
        architecture = state["critic_architecture"]
        if architecture != self.settings.critic_architecture:
            raise ValueError(f"Checkpoint critic architecture is {architecture}, configured "
                             f"{self.settings.critic_architecture}; use the saved run config for evaluation "
                             "or start a new run from SFT for a different critic")
        if set(state["actor"]) != set(self.trainable_names):
            raise ValueError("Adapter parameter names do not match the pinned architecture")
        with torch.no_grad():
            for name, parameter in self.policy.named_parameters():
                if name in state["actor"]:
                    parameter.copy_(state["actor"][name])
        self.critic.load_state_dict(state["critic"])


@torch.no_grad()
def planned_actions(policy, observations, outcome_model, candidates=4, generator=None, batch_candidates=True,
                    candidate_generator=None, return_details=False):
    if candidates < 1:
        raise ValueError("candidates must be positive")
    prefix = policy.prefix(observations)
    def pack(actions, scores, selected):
        if not return_details:
            return actions, scores
        gains = np.zeros(len(observations)) if scores is None else scores[np.arange(len(observations)), selected] - scores[:, 0]
        return actions, scores, {"selected": selected, "score_gain": gains}
    if candidates == 1:
        return pack(policy.sample(observations, stochastic=False, generator=generator, prefix=prefix)["actions"],
                    None, np.zeros(len(observations), dtype=int))
    if outcome_model is None:
        raise ValueError("Multiple candidates require an outcome model")
    if batch_candidates:
        batch = len(observations)
        pad, cache, features = prefix
        # Match the baseline's batch shape as well as its RNG. Tiny FP32 kernel
        # differences from a larger batch can change contact-rich rollouts even
        # when the planner never replaces its first candidate.
        baseline = (policy.sample(observations, stochastic=False, generator=generator, prefix=prefix)
                    if candidate_generator is not None else None)
        generated = candidates - int(baseline is not None)
        def repeat(tensor):
            return tensor.repeat((generated,) + (1,) * (tensor.ndim - 1))
        repeated_cache = {layer: {key: repeat(value) for key, value in values.items()}
                          for layer, values in cache.items()}
        repeated_prefix = (repeat(pad), repeated_cache, repeat(features))
        shape = (batch, policy.policy.config.chunk_size, policy.policy.config.max_action_dim)
        # Separate draws preserve the same candidate noise stream as sequential generation.
        noise = torch.cat([torch.randn(shape, device=policy.device,
            generator=candidate_generator if baseline is not None else generator)
            for _ in range(generated)])
        sample = policy.sample(observations * generated, stochastic=False, prefix=repeated_prefix, noise=noise)
        if baseline is not None:
            sample = {"actions": np.concatenate([baseline["actions"], sample["actions"]]),
                "features": torch.cat([baseline["features"], sample["features"]]),
                "normalized_actions": torch.cat([baseline["normalized_actions"], sample["normalized_actions"]])}
        if hasattr(outcome_model, "choose"):
            selected, scores = outcome_model.choose(sample["features"], sample["normalized_actions"], candidates, batch)
        else:
            scores = outcome_model(sample["features"], sample["normalized_actions"]).sigmoid().reshape(candidates, batch).T
            selected = scores.argmax(1)
        selected = selected.cpu().numpy()
        actions = sample["actions"].reshape(candidates, batch, policy.settings.action_steps, 7)
        return pack(actions[selected, np.arange(batch)], scores.cpu().numpy(), selected)
    samples = [policy.sample(observations, stochastic=False,
        generator=generator if k == 0 or candidate_generator is None else candidate_generator, prefix=prefix)
        for k in range(candidates)]
    if hasattr(outcome_model, "choose"):
        selected, scores = outcome_model.choose(torch.cat([s["features"] for s in samples]),
            torch.cat([s["normalized_actions"] for s in samples]), candidates, len(observations))
    else:
        scores = torch.stack([outcome_model(s["features"], s["normalized_actions"]).sigmoid()
                              for s in samples], dim=1)
        selected = scores.argmax(1)
    selected = selected.cpu().numpy()
    return pack(np.stack([samples[k]["actions"][i] for i, k in enumerate(selected)]), scores.cpu().numpy(), selected)
