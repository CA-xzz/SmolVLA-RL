"""Export the trained actor as a complete LeRobot SmolVLA checkpoint."""
import argparse
import json
from pathlib import Path
import shutil
import torch
from smolvla_rl.config import Config, write_json
from smolvla_rl.policy import SmolVLAPPO, load_exported_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(destination)
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    config = Config(**{**state["config"], "device": args.device})
    policy = SmolVLAPPO(config)
    if state["feature_signature"] != policy.feature_signature:
        raise ValueError("Source checkpoint feature signature differs")
    policy.load_adapter(state["adapter"])
    original = json.loads((Path(config.model) / "config.json").read_text())
    policy.policy.config.vlm_model_name = original["vlm_model_name"]
    policy.policy.config.n_action_steps = config.action_steps
    policy.policy.config.push_to_hub = False
    policy.policy.config.pretrained_path = str(destination)
    policy.policy.save_pretrained(destination)
    for path in Path(config.model).glob("policy_*processor*"):
        if path.is_file():
            shutil.copy2(path, destination / path.name)
    verified = False
    if args.verify:
        restored = load_exported_policy(destination, backbone=config.backbone, device=args.device)
        assert restored.config.n_action_steps == config.action_steps
        assert restored.config.num_steps == config.denoise_steps
        source_state, target_state = policy.policy.state_dict(), restored.state_dict()
        assert source_state.keys() == target_state.keys()
        for name in source_state:
            if not torch.equal(source_state[name], target_state[name]):
                raise AssertionError(f"Export mismatch: {name}")
        verified = True
    write_json(destination / "rl_training.json", {"checkpoint": str(Path(args.checkpoint).resolve()),
        "env_steps": state["counters"]["env_steps"], "config": state["config"],
        "feature_signature": state["feature_signature"], "roundtrip_verified": verified,
        "config_roundtrip_verified": verified, "action_steps": config.action_steps,
        "denoise_steps": config.denoise_steps,
        "loader": "smolvla_rl.policy.load_exported_policy", "dtype": "float32"})
    print(json.dumps({"output": str(destination), "roundtrip_verified": verified}), flush=True)


if __name__ == "__main__":
    main()
