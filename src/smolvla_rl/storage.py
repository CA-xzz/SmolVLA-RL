import json
from pathlib import Path
import numpy as np
from .config import config_dict


class Logger:
    def __init__(self, directory, config):
        self.root = Path(directory)
        self.root.mkdir(parents=True, exist_ok=True)
        self.file = (self.root / "metrics.jsonl").open("a", buffering=1)
        self.wandb = None
        if config.wandb_mode != "disabled":
            import wandb
            self.wandb = wandb.init(project=config.wandb_project, name=self.root.name,
                dir=str(self.root), mode=config.wandb_mode, config=config_dict(config))

    def log(self, metrics):
        self.file.write(json.dumps(metrics, allow_nan=False) + "\n")
        print(json.dumps(metrics, allow_nan=False), flush=True)
        if self.wandb:
            self.wandb.log(metrics, step=metrics.get("env_steps"))

    def close(self):
        self.file.close()
        if self.wandb:
            self.wandb.finish()






def save_episode(root, episode_id, rows, success, task_id, metadata):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f"{episode_id}.npz"
    np.savez_compressed(target, features=np.stack([r[0] for r in rows]),
        actions=np.stack([r[1] for r in rows]), success=np.array(int(success)), task_id=np.array(task_id),
        metadata=np.array(json.dumps(metadata)))
