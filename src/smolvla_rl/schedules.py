"""Round-based actor and critic learning rates for distributed PPO."""
import math


def learning_rates(config, iteration):
    """Cosine rates for a zero-based PPO round, constant within that round."""
    if not 0 <= iteration < config.max_iterations:
        raise ValueError("Learning-rate iteration is outside the training schedule")
    fraction = iteration / max(config.max_iterations - 1, 1)
    scale = config.lr_min_ratio + (1 - config.lr_min_ratio) * .5 * (1 + math.cos(math.pi * fraction))
    return config.actor_lr * scale, config.critic_lr * scale
