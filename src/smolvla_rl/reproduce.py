"""Run the final PPO, paired value training and K=4 evaluation from public inputs."""
import argparse
from dataclasses import replace
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import time

from .config import config_dict, write_json
from .protocol import (collection_manifest, completed_evaluation, digest, evaluation_manifest,
                       load_protocol, read)


STAGES = ("prepare", "train", "select", "collect", "value", "evaluate")
PROJECT = Path(__file__).resolve().parents[2]


def run_jobs(jobs, env, log_dir):
    """Join only the subprocess groups started by this invocation."""
    log_dir.mkdir(parents=True, exist_ok=True)
    processes, streams = [], []
    try:
        for name, command, gpu in jobs:
            stream = (log_dir / f"{name}.log").open("a")
            streams.append(stream)
            child_env = dict(env)
            if gpu is not None:
                child_env.update(CUDA_VISIBLE_DEVICES=str(gpu), MUJOCO_EGL_DEVICE_ID=str(gpu))
            print(json.dumps({"job": name, "command": list(map(str, command))}), flush=True)
            processes.append(subprocess.Popen(list(map(str, command)), cwd=PROJECT, env=child_env,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True))
        while any(process.poll() is None for process in processes):
            if any(process.poll() not in (None, 0) for process in processes):
                raise RuntimeError(f"A subprocess failed; see {log_dir}")
            time.sleep(1)
        if any(process.returncode for process in processes):
            raise RuntimeError(f"A subprocess failed; see {log_dir}")
    finally:
        for process in processes:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for process in processes:
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
        for stream in streams:
            stream.close()


def source_identity():
    files = [*PROJECT.glob("src/smolvla_rl/*.py"), *PROJECT.glob("scripts/*.py"),
             *PROJECT.glob("scripts/*.sh"), PROJECT / "upstream.lock.json", PROJECT / "requirements-runtime.txt"]
    return {str(path.relative_to(PROJECT)): digest(path) for path in sorted(files)}


class Reproduction:
    def __init__(self, path, output):
        self.settings, self.config = load_protocol(path)
        self.root = Path(output).resolve()
        self.gpus = self.settings["gpus"]
        self.env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(map(str, self.gpus)),
                        OMP_NUM_THREADS="1", PYTHONUNBUFFERED="1")
        self.identity = {"settings": self.settings, "ppo": config_dict(self.config), "source": source_identity()}

    def task_config(self, task):
        return self.root / f"task-{task}/config.json"

    def prepare(self):
        from libero.libero import benchmark
        suite = benchmark.get_benchmark_dict()[self.config.suite]()
        self.root.mkdir(parents=True, exist_ok=True)
        if (self.root / "plan.json").exists():
            if read(self.root / "plan.json")["identity"] != self.identity:
                raise ValueError("Configuration or code changed; use a new output directory")
            return
        for task in self.settings["tasks"]:
            config = replace(self.config, task_id=task)
            states = suite.get_task_init_states(task)
            split = min(50, len(states) // 2)
            directory = self.root / f"task-{task}"
            write_json(self.task_config(task), config_dict(config))
            write_json(directory / "test-manifest.json", evaluation_manifest(config, states, list(range(split)),
                self.settings["evaluation_trials"], self.settings["evaluation_seed"]))
            write_json(directory / "validation-manifest.json", evaluation_manifest(config, states,
                list(range(split, len(states))), self.settings["validation_trials"],
                self.settings["checkpoint_validation_seed"], prefix="validation-"))
        versions = {}
        for name in ("torch", "numpy", "lerobot", "mujoco", "robosuite", "transformers", "safetensors"):
            versions[name] = importlib.metadata.version(name)
        gpu_info = subprocess.check_output(["nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                            "--format=csv"], text=True)
        write_json(self.root / "plan.json", {"identity": self.identity, "python": platform.python_version(),
                    "packages": versions, "gpus": gpu_info, "upstream": read(PROJECT / "upstream.lock.json")})

    def check_identity(self):
        if read(self.root / "plan.json")["identity"] != self.identity:
            raise ValueError("Configuration or code changed; use a new output directory")

    def evaluate_one(self, task, manifest, output, checkpoint=None, outcome=None):
        if (output / "status.json").exists() and read(output / "status.json")["status"] == "complete":
            rows, summary = completed_evaluation(output, manifest)
            for name, path in (("checkpoint", checkpoint), ("outcome", outcome)):
                if summary.get(name + "_sha256") != (digest(path) if path else None):
                    raise ValueError(f"Cached evaluation uses different {name}: {output}")
            return rows, summary
        if output.exists():
            raise FileExistsError(f"Partial evaluation at {output}; move it aside before restarting this stage")
        count = len(read(manifest)["episodes"])
        command = [sys.executable, PROJECT / "scripts/evaluate_sharded.py", "--config", self.task_config(task),
                   "--manifest", manifest, "--output", output, "--label", output.name,
                   "--shards", min(count, self.settings["evaluation_shards"]),
                   "--gpus", ",".join(map(str, self.gpus)), "--separate-candidate-rng"]
        if checkpoint:
            command += ["--checkpoint", checkpoint]
        if outcome:
            command += ["--outcome", outcome, "--candidates", self.settings["candidates"], "--value-selection", "argmax"]
        run_jobs([(output.name, command, None)], self.env, output.parent / "logs")
        return completed_evaluation(output, manifest)

    def train(self, task):
        output = self.root / f"task-{task}/ppo"
        if (output / "status.json").exists() and read(output / "status.json")["status"] == "complete":
            return
        command = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={len(self.gpus)}", "-m", "smolvla_rl.train",
                   "--config", self.task_config(task), "--output", output]
        latest = output / "checkpoints/latest.json"
        if latest.exists():
            command += ["--resume", latest.parent / read(latest)["path"]]
        run_jobs([("train", command, None)], self.env, output.parent / "logs")
        if read(output / "status.json")["status"] != "complete":
            raise RuntimeError("PPO stopped before the configured training budget")

    def select(self, task):
        directory = self.root / f"task-{task}"
        metrics = [json.loads(line) for line in (directory / "ppo/metrics.jsonl").read_text().splitlines()]
        rounds = {int(row["iteration"]): int(row["env_steps"]) for row in metrics}
        choices, fingerprints = [], None
        for iteration in self.settings["selection_iterations"]:
            checkpoint = directory / f"ppo/checkpoints/step_{rounds[iteration]:012d}.pt"
            rows, _ = self.evaluate_one(task, directory / "validation-manifest.json",
                                       directory / f"selection/round-{iteration}", checkpoint)
            current = {row["id"]: (row["reset_physics_sha256"], row["reset_observation_sha256"]) for row in rows}
            if fingerprints is not None and current != fingerprints:
                raise ValueError("Checkpoint evaluations used different reset states")
            fingerprints = current
            choices.append({"iteration": iteration, "path": str(checkpoint), "sha256": digest(checkpoint),
                            "successes": sum(bool(row["success"]) for row in rows),
                            "steps": sum(row["env_steps"] for row in rows)})
        selected = min(choices, key=lambda row: (-row["successes"], row["steps"], row["iteration"]))
        write_json(directory / "checkpoint-selection.json", {"candidates": choices, "selected": selected})

    def selected(self, task):
        selected = read(self.root / f"task-{task}/checkpoint-selection.json")["selected"]
        if digest(selected["path"]) != selected["sha256"]:
            raise ValueError("Selected PPO checkpoint changed")
        return selected

    def collect(self, task):
        from libero.libero import benchmark
        directory = self.root / f"task-{task}"
        states = benchmark.get_benchmark_dict()[self.config.suite]().get_task_init_states(task)
        selected = self.selected(task)
        manifest = collection_manifest(replace(self.config, task_id=task), self.settings, states, selected)
        manifest_path = directory / "collection-manifest.json"
        if manifest_path.exists() and read(manifest_path) != manifest:
            raise ValueError("Collection inputs changed; use a new output directory")
        write_json(manifest_path, manifest)
        shards = min(self.settings["collection_shards"], len(manifest["episodes"]))
        jobs = [(f"collection-{index}", [sys.executable, "-m", "smolvla_rl.counterfactual",
                 "--config", self.task_config(task), "--checkpoint", selected["path"],
                 "--manifest", manifest_path, "--output", directory / "collection",
                 "--shards", shards, "--shard-index", index], self.gpus[index % len(self.gpus)])
                for index in range(shards)]
        run_jobs(jobs, self.env, directory / "logs")
        for entry in manifest["episodes"]:
            status = read(directory / "collection/groups" / entry["id"] / "status.json")
            if status["status"] != "complete" or not status["baseline_reproduced_exactly"]:
                raise ValueError(f"Incomplete collection group: {entry['id']}")

    def value(self, task):
        directory = self.root / f"task-{task}"
        output = directory / "outcome"
        if (output / "summary.json").exists() and read(output / "summary.json")["status"] == "complete":
            if digest(output / "best.pt") != read(output / "summary.json")["checkpoint_sha256"]:
                raise ValueError("Value checkpoint changed")
            return
        if output.exists():
            raise FileExistsError(f"Partial value training at {output}; move it aside before restarting this stage")
        command = [sys.executable, "-m", "smolvla_rl.outcome", "--collection", directory / "collection",
                   "--manifest", directory / "collection-manifest.json", "--output", output,
                   "--action-bounds-model", self.config.model, "--members", self.settings["value_members"],
                   "--hidden", self.settings["value_hidden"], "--seed", self.settings["value_seed"]]
        for option in ("pretrain_epochs", "ranking_epochs", "pretrain_patience", "ranking_patience"):
            command += ["--" + option.replace("_", "-"), self.settings[option]]
        run_jobs([("value", command, self.gpus[0])], self.env, directory / "logs")

    def evaluate(self, task):
        directory = self.root / f"task-{task}"
        checkpoint = self.selected(task)["path"]
        value = directory / "outcome/best.pt"
        if digest(value) != read(directory / "outcome/summary.json")["checkpoint_sha256"]:
            raise ValueError("Value checkpoint changed before evaluation")
        manifest = directory / "test-manifest.json"
        for name, policy, outcome in (("sft", None, None), ("ppo", checkpoint, None), ("ppo-value", checkpoint, value)):
            self.evaluate_one(task, manifest, directory / f"evaluation/{name}", policy, outcome)
        command = [sys.executable, "-m", "smolvla_rl.compare", directory / "evaluation/sft",
                   directory / "evaluation/ppo", directory / "evaluation/ppo-value",
                   "--output", directory / "comparison"]
        run_jobs([("compare", command, None)], self.env, directory / "logs")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/reproduce.yaml")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--stage", choices=("all", *STAGES), default="all")
    parser.add_argument("--check", action="store_true", help="Validate configuration without loading models or starting jobs")
    args = parser.parse_args()
    runner = Reproduction(args.config, args.output)
    if args.check:
        print(json.dumps({"tasks": runner.settings["tasks"], "stages": STAGES,
                          "trajectories_per_task": runner.config.num_envs * runner.config.rollout_epochs * runner.config.max_iterations,
                          "candidate_branches_per_task": runner.settings["parents_per_task"] * 4}, indent=2))
        return
    os.chdir(PROJECT)
    stages = STAGES if args.stage == "all" else (args.stage,)
    for stage in stages:
        if stage == "prepare":
            runner.prepare()
            continue
        runner.check_identity()
        for task in runner.settings["tasks"]:
            write_json(runner.root / "status.json", {"status": "running", "stage": stage, "task": task})
            try:
                getattr(runner, stage)(task)
            except BaseException as error:
                write_json(runner.root / "status.json", {"status": "failed", "stage": stage, "task": task,
                                                         "error": repr(error)})
                raise
    write_json(runner.root / "status.json", {"status": "complete", "completed_stage": stages[-1]})


if __name__ == "__main__":
    main()
