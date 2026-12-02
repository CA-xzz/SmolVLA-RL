import argparse
import csv
import json
from pathlib import Path
import numpy as np
from .config import write_json


def cluster_values(records):
    """Keep repeated random seeds for an initial state in the same cluster."""
    result = []
    for task in sorted({r["task_id"] for r in records}):
        task_rows = [r for r in records if r["task_id"] == task]
        result.append(np.array([np.mean([r["success"] for r in task_rows if r["init_id"] == init])
            for init in sorted({r["init_id"] for r in task_rows})]))
    return result


def paired_comparison(reference, candidate, seed=42):
    a = {r["id"]: r for r in reference}
    b = {r["id"]: r for r in candidate}
    if set(a) != set(b):
        raise ValueError("Paired evaluation requires identical episode IDs")
    for key in a:
        fields = ["task_id", "init_id", "seed", "state_sha256"]
        if "reset_physics_sha256" in a[key] or "reset_physics_sha256" in b[key]:
            fields += ["reset_physics_sha256", "reset_observation_sha256"]
        for field in fields:
            if a[key][field] != b[key][field]:
                raise ValueError("Paired evaluation metadata differ")
    deltas = [{**a[key], "success": float(b[key]["success"]) - float(a[key]["success"])} for key in a]
    groups = cluster_values(deltas)
    rng = np.random.default_rng(seed)
    boot = np.stack([rng.choice(g, (10000, len(g))).mean(1) for g in groups]).mean(0)
    difference = float(np.mean([g.mean() for g in groups]))
    null = np.stack([(rng.choice([-1, 1], (10000, len(g))) * g).mean(1) for g in groups]).mean(0)
    return {"difference": difference, "ci95_low": float(np.quantile(boot, 0.025)),
        "ci95_high": float(np.quantile(boot, 0.975)),
        "cluster_sign_flip_p": float((1 + (np.abs(null) >= abs(difference) - 1e-12).sum()) / 10001),
        "reference_failure_candidate_success": sum(not a[k]["success"] and b[k]["success"] for k in a),
        "reference_success_candidate_failure": sum(a[k]["success"] and not b[k]["success"] for k in a),
        "episodes": len(a), "initial_state_clusters": sum(len(g) for g in groups)}


def verify_planning_fallback(reference, candidate):
    """Check fallback success and retain cross-process episode-length differences."""
    baseline = {r["id"]: r for r in reference}
    unchanged, length_differences = [], []
    for record in candidate:
        choices = record.get("candidate_selection_counts")
        if not choices or len(choices) < 2:
            raise ValueError("Missing candidate choices for fallback verification")
        if not sum(choices[1:]):
            unchanged.append(record)
            original = baseline[record["id"]]
            if record["success"] != original["success"]:
                raise ValueError(f"Planning fallback differs from its baseline: {record['id']}")
            if record["env_steps"] != original["env_steps"]:
                length_differences.append({"id": record["id"], "baseline_steps": original["env_steps"],
                                           "planning_steps": record["env_steps"]})
    return {"episodes_without_replacement": len(unchanged), "identical_successes": True,
        "identical_episode_lengths": not length_differences, "episode_length_differences": length_differences}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    summaries = [json.loads((Path(p) / "summary.json").read_text()) for p in args.runs]
    if len({x["manifest_sha256"] for x in summaries}) != 1:
        raise ValueError("Cannot compare different evaluation episode manifests")
    rows, all_records = [], []
    for path, summary in zip(args.runs, summaries):
        records = [json.loads(line) for line in (Path(path) / "episodes.jsonl").read_text().splitlines()]
        manifest = json.loads((Path(path) / "manifest.json").read_text())
        if manifest["protocol"].get("fresh_reset") and any("reset_physics_sha256" not in r for r in records):
            raise ValueError("Fresh-reset evaluation is missing actual scene fingerprints")
        expected = {r["id"]: r for r in manifest["episodes"]}
        if {r["id"] for r in records} != set(expected):
            raise ValueError("Evaluation episode coverage differs from the manifest")
        for record in records:
            if any(record[k] != v for k, v in expected[record["id"]].items()):
                raise ValueError("Episode metadata does not match the fixed evaluation protocol")
        if len(records) != summary["episodes"] or len({r["id"] for r in records}) != len(records):
            raise ValueError("Missing or duplicate evaluation episodes")
        all_records.append(records)
        # Task-stratified initial-state bootstrap; repeated seeds stay together.
        rng = np.random.default_rng(42)
        groups = cluster_values(records)
        boot = np.stack([rng.choice(g, (10000, len(g))).mean(1) for g in groups]).mean(0)
        rows.append({**summary, "ci95_low": float(np.quantile(boot, 0.025)),
                     "ci95_high": float(np.quantile(boot, 0.975)),
                     "ci_method": "task-stratified initial-state cluster bootstrap",
                     "initial_state_clusters": sum(map(len, groups))})
    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    write_json(root / "comparison.json", rows)
    paired = []
    for reference in range(len(rows)):
        for candidate in range(reference + 1, len(rows)):
            result = {"reference": rows[reference]["label"], "candidate": rows[candidate]["label"],
                **paired_comparison(all_records[reference], all_records[candidate])}
            a, b = rows[reference], rows[candidate]
            if (a["checkpoint"] == b["checkpoint"] and a["candidates"] == 1 and b["candidates"] > 1
                    and b.get("separate_candidate_rng")):
                result["planning_fallback_check"] = verify_planning_fallback(all_records[reference], all_records[candidate])
            paired.append(result)
    write_json(root / "paired-comparisons.json", paired)
    fields = ["label", "success_rate", "ci95_low", "ci95_high", "training_env_steps", "candidates",
              "inference_ms_per_decision", "inference_ms_per_env_step"]
    with (root / "comparison.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
