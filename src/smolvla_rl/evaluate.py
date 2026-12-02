import argparse
import csv
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from .config import load_config, seed_all, write_json
from .envs import ParallelLibero
from .policy import SmolVLAPPO, planned_actions
from .outcome import load_outcome
from .protocol import digest


def manifest(config, trials, seed):
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[config.suite]()
    episodes = []
    for task in (range(suite.n_tasks) if config.task_id is None else [config.task_id]):
        states = suite.get_task_init_states(task)
        heldout = min(50, len(states) // 2)
        for trial in range(trials):
            init_id = trial % heldout
            episodes.append({"id": f"{task}-{trial}", "task_id": task, "trial": trial, "init_id": init_id,
                "seed": seed + task * 10000 + trial,
                "state_sha256": hashlib.sha256(np.asarray(states[init_id]).tobytes()).hexdigest()})
    return {"suite": config.suite, "seed": seed, "trials_per_task": trials,
        "protocol": {k: getattr(config, k) for k in ("image_size", "max_episode_steps", "settle_steps",
            "action_steps", "denoise_steps", "fresh_reset")}, "episodes": episodes}


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    make = sub.add_parser("manifest")
    make.add_argument("--config", default="configs/ppo.yaml")
    make.add_argument("--trials", type=int, default=50)
    make.add_argument("--seed", type=int, default=1234)
    make.add_argument("--output", required=True)
    run = sub.add_parser("run")
    run.add_argument("--config", default="configs/ppo.yaml")
    run.add_argument("--manifest", required=True)
    run.add_argument("--checkpoint")
    run.add_argument("--outcome")
    run.add_argument("--candidates", type=int, default=1)
    run.add_argument("--sequential-candidates", action="store_true")
    run.add_argument("--separate-candidate-rng", action="store_true")
    run.add_argument("--value-selection", choices=("argmax",), default="argmax",
        help="Select the largest ensemble mean success probability")
    run.add_argument("--label", required=True)
    run.add_argument("--output", required=True)
    run.add_argument("--set", nargs="*", default=[])
    args = parser.parse_args()
    config = load_config(args.config, getattr(args, "set", []))
    if args.command == "manifest":
        if args.trials <= 0:
            raise ValueError("trials must be positive")
        write_json(args.output, manifest(config, args.trials, args.seed))
        return
    if args.candidates < 1 or (args.candidates > 1 and not args.outcome):
        raise ValueError("Multiple candidates require --outcome")
    protocol = json.loads(Path(args.manifest).read_text())
    if "fresh_reset" not in protocol["protocol"] and config.fresh_reset:
        raise ValueError("Legacy manifest requires fresh_reset=false; regenerate it for fresh-environment evaluation")
    for key, value in protocol["protocol"].items():
        if getattr(config, key) != value:
            raise ValueError(f"Evaluation protocol mismatch: {key}")
    if config.suite != protocol["suite"]:
        raise ValueError("Evaluation suite mismatch")
    if config.task_id is not None and {e["task_id"] for e in protocol["episodes"]} != {config.task_id}:
        raise ValueError("Evaluation manifest differs from the configured task")
    root = Path(args.output)
    if (root / "episodes.jsonl").exists():
        raise FileExistsError("Evaluation output already exists")
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "manifest.json", protocol)
    seed_all(protocol["seed"])
    policy = SmolVLAPPO(config)
    training_steps = 0
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        if checkpoint["feature_signature"] != policy.feature_signature:
            raise ValueError("Policy checkpoint feature/normalization signature differs")
        policy.load_adapter(checkpoint["adapter"])
        training_steps = checkpoint["counters"]["env_steps"]
    outcome = None
    if args.outcome:
        outcome, outcome_state = load_outcome(args.outcome, policy.device)
        if outcome_state["feature_signature"] != policy.feature_signature:
            raise ValueError("Outcome model uses different frozen features or action normalization")
    if outcome and (outcome.feature_dim != policy.feature_dim or outcome.action_steps != config.action_steps):
        raise ValueError("Outcome model feature/action dimensions differ")
    # One independent RNG per episode makes results invariant to task completion order.
    config.num_envs = 1
    records, started = [], time.perf_counter()
    write_json(root / "status.json", {"status": "running"})
    with ParallelLibero(config) as envs, (root / "episodes.jsonl").open("w", buffering=1) as file:
        for entry in protocol["episodes"]:
            obs, state_hash = envs.reset(0, entry["task_id"], entry["init_id"], entry["seed"])
            if state_hash != entry["state_sha256"]:
                raise ValueError("Initial state hash does not match the manifest")
            reset_fingerprints = {k: obs[k] for k in ("reset_physics_sha256", "reset_observation_sha256")}
            generator = torch.Generator(device=policy.device).manual_seed(entry["seed"])
            candidate_generator = (torch.Generator(device=policy.device).manual_seed(entry["seed"] + 1000000007)
                                   if args.separate_candidate_rng else None)
            episode_start = time.perf_counter()
            steps, decisions, inference_seconds = 0, 0, 0.0
            choices, score_gain = np.zeros(args.candidates, dtype=int), 0.0
            done, success = False, False
            while not done:
                before = time.perf_counter()
                actions, _, details = planned_actions(policy, [obs], outcome, args.candidates, generator,
                    batch_candidates=not args.sequential_candidates, candidate_generator=candidate_generator,
                    return_details=True)
                choices[int(details["selected"][0])] += 1
                score_gain += float(details["score_gain"][0])
                inference_seconds += time.perf_counter() - before
                result = envs.step([0], [actions[0]])[0]
                steps += len(result["rewards"])
                decisions += 1
                obs, done, success = result["obs"], result["done"], result["success"]
            record = {**entry, **reset_fingerprints, "success": success, "env_steps": steps, "decisions": decisions,
                "candidate_selection_counts": choices.tolist(), "predicted_score_gain_sum": score_gain,
                "inference_seconds": inference_seconds, "episode_seconds": time.perf_counter() - episode_start}
            records.append(record)
            file.write(json.dumps(record) + "\n")
            print(json.dumps(record), flush=True)
            write_json(root / "status.json", {"status": "running", "episodes": len(records),
                "total_episodes": len(protocol["episodes"]), "successes": sum(r["success"] for r in records)})
    tasks = [{"task_id": t, "episodes": sum(r["task_id"] == t for r in records),
              "success_rate": float(np.mean([r["success"] for r in records if r["task_id"] == t]))}
             for t in sorted({r["task_id"] for r in records})]
    with (root / "tasks.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(tasks[0]))
        writer.writeheader()
        writer.writerows(tasks)
    summary = {"label": args.label, "success_rate": float(np.mean([t["success_rate"] for t in tasks])),
        "episodes": len(records), "successes": sum(r["success"] for r in records),
        "training_env_steps": training_steps, "candidates": args.candidates,
        "candidate_batching": args.candidates > 1 and not args.sequential_candidates,
        "separate_candidate_rng": args.separate_candidate_rng,
        "value_selection": args.value_selection,
        "nonbaseline_candidate_fraction": sum(sum(r["candidate_selection_counts"][1:]) for r in records) / sum(r["decisions"] for r in records),
        "mean_predicted_score_gain": sum(r["predicted_score_gain_sum"] for r in records) / sum(r["decisions"] for r in records),
        "checkpoint": args.checkpoint, "outcome": args.outcome,
        "checkpoint_sha256": digest(args.checkpoint) if args.checkpoint else None,
        "outcome_sha256": digest(args.outcome) if args.outcome else None,
        "manifest_sha256": hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest(),
        "protocol": protocol["protocol"], "wall_seconds": time.perf_counter() - started,
        "inference_ms_per_decision": 1000 * sum(r["inference_seconds"] for r in records) / sum(r["decisions"] for r in records),
        "inference_ms_per_env_step": 1000 * sum(r["inference_seconds"] for r in records) / sum(r["env_steps"] for r in records)}
    write_json(root / "summary.json", summary)
    write_json(root / "status.json", {"status": "complete", "episodes": len(records)})
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
