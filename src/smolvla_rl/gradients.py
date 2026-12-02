"""Clip actor and critic gradients after accumulation and DDP reduction."""
import torch


GRADIENT_METRICS = ("grad_norm", "actor_grad_norm", "critic_grad_norm",
                    "actor_grad_clip_coef", "critic_grad_clip_coef")


def clip_policy_gradients(policy, config):
    actor = [p for p in policy.actor_parameters() if p.requires_grad]
    critic = [p for p in policy.critic.parameters() if p.requires_grad]
    actor_ids, critic_ids = {id(p) for p in actor}, {id(p) for p in critic}
    if actor_ids & critic_ids:
        raise ValueError("Actor and critic clipping groups must be disjoint")
    if actor_ids | critic_ids != {id(p) for p in policy.parameters() if p.requires_grad}:
        raise ValueError("Clipping groups must cover all trainable parameters")
    device = policy.device
    def coefficient(norm):
        # Same epsilon and upper clamp as torch.nn.utils.clip_grad_norm_.
        return (config.max_grad_norm / (norm + 1e-6)).clamp(max=1.)
    actor_norm = torch.nn.utils.clip_grad_norm_(actor, config.max_grad_norm,
        error_if_nonfinite=True).to(device)
    critic_norm = torch.nn.utils.clip_grad_norm_(critic, config.max_grad_norm,
        error_if_nonfinite=True).to(device)
    total_norm = torch.hypot(actor_norm, critic_norm)
    actor_coef, critic_coef = coefficient(actor_norm), coefficient(critic_norm)
    return dict(zip(GRADIENT_METRICS, (total_norm, actor_norm, critic_norm, actor_coef, critic_coef)))
