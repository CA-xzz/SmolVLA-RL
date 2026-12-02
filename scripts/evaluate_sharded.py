"""Evaluate independent episode shards without changing per-episode inference."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from smolvla_rl.config import write_json


def merge(root, protocol, manifest_bytes, shards, elapsed):
    records, summaries = [], []
    for shard in shards:
        status = json.loads((shard / "status.json").read_text())
        if status["status"] != "complete":
            raise ValueError(f"Incomplete shard: {shard}")
        records.extend(json.loads(line) for line in (shard / "episodes.jsonl").read_text().splitlines())
        summaries.append(json.loads((shard / "summary.json").read_text()))
    expected = {x["id"]: x for x in protocol["episodes"]}
    if len(records) != len(expected) or {x["id"] for x in records} != set(expected):
        raise ValueError("Missing or duplicate episodes across shards")
    for record in records:
        if any(record[k] != v for k, v in expected[record["id"]].items()):
            raise ValueError("Shard episode differs from full manifest")
    order = {x["id"]: i for i, x in enumerate(protocol["episodes"])}
    records.sort(key=lambda x: order[x["id"]])
    (root / "episodes.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))
    (root / "manifest.json").write_bytes(manifest_bytes)
    tasks = []
    for task in sorted({r["task_id"] for r in records}):
        selected = [r for r in records if r["task_id"] == task]
        tasks.append({"task_id": task, "episodes": len(selected),
                      "success_rate": sum(r["success"] for r in selected) / len(selected)})
    with (root / "tasks.csv").open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(tasks[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(tasks)
    summary = {**summaries[0], "episodes": len(records), "successes": sum(r["success"] for r in records),
        "success_rate": sum(t["success_rate"] for t in tasks) / len(tasks),
        "manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(), "wall_seconds": elapsed,
        "inference_ms_per_decision": 1000 * sum(r["inference_seconds"] for r in records) / sum(r["decisions"] for r in records),
        "inference_ms_per_env_step": 1000 * sum(r["inference_seconds"] for r in records) / sum(r["env_steps"] for r in records),
        "parallel_shards": len(shards), "timing_note": "Concurrent GPU processes; throughput run, not isolated latency benchmark."}
    write_json(root / "summary.json", summary)
    if all("candidate_selection_counts" in r for r in records):
        summary["nonbaseline_candidate_fraction"] = sum(sum(r["candidate_selection_counts"][1:]) for r in records) / sum(r["decisions"] for r in records)
        summary["mean_predicted_score_gain"] = sum(r["predicted_score_gain_sum"] for r in records) / sum(r["decisions"] for r in records)
        write_json(root / "summary.json", summary)
    write_json(root / "status.json", {"status": "complete", "episodes": len(records)})
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--shards", type=int, default=4)
    parser.add_argument("--gpus", help="Comma-separated physical GPU IDs; shards are assigned round-robin")
    args, extra = parser.parse_known_args()
    root = Path(args.output)
    if root.exists():
        raise FileExistsError(root)
    if args.shards < 1:
        raise ValueError("shards must be positive")
    gpus = args.gpus.split(",") if args.gpus else None
    if gpus and any(not gpu.strip().isdigit() for gpu in gpus):
        raise ValueError("GPU IDs must be comma-separated nonnegative integers")
    if gpus:
        gpus = [gpu.strip() for gpu in gpus]
    root.mkdir(parents=True)
    content = Path(args.manifest).read_bytes()
    protocol = json.loads(content)
    if args.shards > len(protocol["episodes"]):
        raise ValueError("More shards than episodes")
    started = time.perf_counter()
    processes, logs, shard_dirs = [], [], []
    write_json(root / "status.json", {"status": "running", "total_episodes": len(protocol["episodes"])})
    try:
        for i in range(args.shards):
            manifest_path = root / f"manifest-{i}.json"
            write_json(manifest_path, {**protocol, "episodes": protocol["episodes"][i::args.shards]})
            shard_dir = root / f"shard-{i}"
            shard_dirs.append(shard_dir)
            log = (root / f"shard-{i}.log").open("w")
            logs.append(log)
            processes.append(subprocess.Popen([sys.executable, "-m", "smolvla_rl.evaluate", "run",
                "--manifest", str(manifest_path), "--output", str(shard_dir), *extra],
                stdout=log, stderr=subprocess.STDOUT,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=gpus[i % len(gpus)],
                         MUJOCO_EGL_DEVICE_ID=gpus[i % len(gpus)]) if gpus else None))
        write_json(root / "pids.json", [p.pid for p in processes])
        write_json(root / "execution.json", {"shards": args.shards,
            "gpu_ids": gpus or [os.environ.get("CUDA_VISIBLE_DEVICES", "all")],
            "per_episode_policy_batch": 1})
        while any(p.poll() is None for p in processes):
            failures = [p.returncode for p in processes if p.poll() not in (None, 0)]
            if failures:
                raise RuntimeError(f"Evaluation shard failed: {failures}")
            statuses = [json.loads((p / "status.json").read_text()) for p in shard_dirs if (p / "status.json").exists()]
            write_json(root / "status.json", {"status": "running", "episodes": sum(s.get("episodes", 0) for s in statuses),
                "total_episodes": len(protocol["episodes"])})
            time.sleep(5)
        if any(p.returncode for p in processes):
            raise RuntimeError("Evaluation shard failed")
        print(json.dumps(merge(root, protocol, content, shard_dirs, time.perf_counter() - started)), flush=True)
    except BaseException as error:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()
        write_json(root / "status.json", {"status": "failed", "error": repr(error)})
        raise
    finally:
        for log in logs:
            log.close()


if __name__ == "__main__":
    main()
