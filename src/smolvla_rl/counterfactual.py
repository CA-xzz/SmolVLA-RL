"""Fixed-policy rollouts and paired candidate continuations from exactly replayed states."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import numpy as np
import torch

from .config import load_config, seed_all, write_json
from .envs import ParallelLibero
from .policy import SmolVLAPPO, planned_actions
from .protocol import digest


def observation_digest(obs):
    digest = hashlib.sha256()
    for key in ('camera1', 'camera2', 'state'):
        digest.update(np.ascontiguousarray(obs[key]).tobytes())
    return digest.hexdigest()


def save_npz(path, **data):
    temporary = path.with_suffix('.tmp')
    with temporary.open('wb') as file:
        np.savez_compressed(file, **data)
    temporary.replace(path)


def save_trajectory(path, features, actions, success, task, metadata):
    save_npz(path, features=np.stack(features), actions=np.stack(actions), success=int(success),
             task_id=task, metadata=json.dumps(metadata))


class CaptureCandidates:
    """Reuse the production K-candidate implementation without changing its draws."""
    def choose(self, features, actions, candidates, batch):
        assert batch == 1
        self.features = features.detach().clone()
        self.actions = actions.detach().clone()
        return torch.zeros(batch, device=features.device, dtype=torch.long), features.new_zeros((batch, candidates))


def candidate_actions(policy, obs, rng_state, episode_seed, decision, candidates=4):
    generator = torch.Generator(device=policy.device)
    generator.set_state(rng_state)
    extra = torch.Generator(device=policy.device).manual_seed(episode_seed + 1000000007)
    shape = (1, policy.policy.config.chunk_size, policy.policy.config.max_action_dim)
    for _ in range(decision * (candidates - 1)):
        torch.randn(shape, device=policy.device, generator=extra)
    recorder = CaptureCandidates()
    selected, _ = planned_actions(policy, [obs], recorder, candidates, generator,
                                   candidate_generator=extra)
    actions = policy.decode(recorder.actions).cpu().numpy()
    np.testing.assert_array_equal(actions[0], selected[0])
    return actions, recorder.actions.cpu().numpy(), recorder.features.cpu().numpy(), generator.get_state()


def collect_group(policy, envs, config, entry, checkpoint, directory):
    task, initial, seed = entry['task_id'], entry['init_id'], entry['seed']
    obs, state_hash = envs.reset(0, task, initial, seed)
    assert state_hash == entry['state_sha256']
    reset = {key: obs[key] for key in ('reset_physics_sha256', 'reset_observation_sha256')}
    rng = torch.Generator(device=policy.device).manual_seed(seed)
    observations, rng_states, physical, normalized, features, after_hashes = [], [], [], [], [], []
    done, steps = False, 0
    started = time.monotonic()
    while not done:
        observations.append(obs)
        rng_states.append(rng.get_state())
        sample = policy.sample([obs], stochastic=False, generator=rng)
        action = sample['actions'][0]
        physical.append(action.copy())
        normalized.append(sample['normalized_actions'][0].cpu().numpy().copy())
        features.append(sample['features'][0].cpu().numpy().copy())
        result = envs.step([0], [action])[0]
        obs, done = result['obs'], result['done']
        steps += len(result['rewards'])
        after_hashes.append(observation_digest(obs))
    parent_success, parent_steps = bool(result['success']), steps
    # Choose from all observed pre-action states, including the reset state.
    anchor = int(np.random.default_rng(seed + 77).integers(len(physical)))
    root_steps = anchor * config.action_steps
    root_hash = observation_digest(observations[anchor])
    actions, action_norm, root_features, continuation_rng = candidate_actions(
        policy, observations[anchor], rng_states[anchor], seed, anchor)
    np.testing.assert_array_equal(actions[0], physical[anchor])
    np.testing.assert_array_equal(action_norm[0], normalized[anchor])
    for feature in root_features:
        np.testing.assert_array_equal(feature, features[anchor])
    common = {**entry, **reset, 'checkpoint': checkpoint,
              'feature_signature': policy.feature_signature, 'action_steps': config.action_steps,
              'sampling': 'fixed PPO, evaluation ODE, one observation per inference call',
              'group_id': entry['id'], 'root_decision': anchor, 'root_env_steps': root_steps,
              'root_observation_sha256': root_hash}
    save_trajectory(directory / 'parent.npz', features, normalized, parent_success, task,
                    {**common, 'kind': 'parent', 'episode_steps': parent_steps})
    outcomes, lengths, baseline_hash_matches = [], [], 0
    for candidate in range(4):
        current, state_hash = envs.reset(0, task, initial, seed)
        assert state_hash == entry['state_sha256']
        assert all(current[key] == value for key, value in reset.items())
        for action in physical[:anchor]:
            replay = envs.step([0], [action])[0]
            assert not replay['done']
            current = replay['obs']
        assert observation_digest(current) == root_hash
        # The same future policy-noise stream follows every candidate.
        future = torch.Generator(device=policy.device)
        future.set_state(continuation_rng)
        branch_features, branch_actions = [], []
        decision, steps, done = anchor, root_steps, False
        while not done:
            if decision == anchor:
                action, norm, feature = actions[candidate], action_norm[candidate], root_features[candidate]
            else:
                sample = policy.sample([current], stochastic=False, generator=future)
                action = sample['actions'][0]
                norm = sample['normalized_actions'][0].cpu().numpy().copy()
                feature = sample['features'][0].cpu().numpy().copy()
            branch_features.append(feature)
            branch_actions.append(norm)
            result = envs.step([0], [action])[0]
            steps += len(result['rewards'])
            current, done = result['obs'], result['done']
            if candidate == 0:
                np.testing.assert_array_equal(action, physical[decision])
                assert observation_digest(current) == after_hashes[decision]
                baseline_hash_matches += 1
            decision += 1
        if candidate == 0:
            assert bool(result['success']) == parent_success and steps == parent_steps
            assert decision == len(physical)
        outcomes.append(int(result['success']))
        lengths.append(steps)
        save_trajectory(directory / f'branch-{candidate}.npz', branch_features, branch_actions,
                        result['success'], task, {**common, 'kind': 'branch', 'candidate': candidate,
                        'episode_steps': steps, 'continuation_steps': steps - root_steps})
    save_npz(directory / 'candidates.npz', features=root_features[0], actions=action_norm,
             outcomes=np.asarray(outcomes, dtype=np.float32), env_steps=np.asarray(lengths),
             prefix_actions=np.asarray(physical[:anchor], dtype=np.float32).reshape(-1, config.action_steps, 7),
             generator_at_anchor=rng_states[anchor].numpy(), continuation_rng=continuation_rng.numpy(),
             metadata=json.dumps(common))
    report = {**common, 'status': 'complete', 'parent_success': parent_success,
              'parent_env_steps': parent_steps, 'candidate_successes': outcomes,
              'candidate_env_steps': lengths, 'mixed_outcomes': 0 < sum(outcomes) < 4,
              'baseline_replay_observations_matched': baseline_hash_matches,
              'baseline_reproduced_exactly': True, 'seconds': time.monotonic() - started}
    write_json(directory / 'status.json', report)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--shards', type=int, default=1)
    args = parser.parse_args()
    config = load_config(args.config)
    config.num_envs = 1
    protocol = json.loads(Path(args.manifest).read_text())
    if digest(args.checkpoint) != protocol['checkpoint_sha256']:
        raise ValueError('PPO checkpoint differs from collection manifest')
    if digest(Path(config.model) / 'policy_postprocessor_step_0_unnormalizer_processor.safetensors') != protocol['action_bounds_sha256']:
        raise ValueError('Action normalization differs from collection manifest')
    assert config.task_id == protocol['task_id']
    assert config.fresh_reset and config.action_steps == 10 and config.max_episode_steps == 520
    assert 0 <= args.shard_index < args.shards
    seed_all(protocol['model_seed'])
    policy = SmolVLAPPO(config)
    state = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    assert state['feature_signature'] == policy.feature_signature
    assert state['counters']['iteration'] == protocol['checkpoint_iteration']
    policy.load_adapter(state['adapter'])
    del state
    args.output.mkdir(parents=True, exist_ok=True)
    entries = protocol['episodes'][args.shard_index::args.shards]
    status_path = args.output / f'shard-{args.shard_index:02d}.json'
    completed, mixed = 0, 0
    try:
        with ParallelLibero(config) as envs:
            for entry in entries:
                directory = args.output / 'groups' / entry['id']
                directory.mkdir(parents=True, exist_ok=True)
                result_path = directory / 'status.json'
                if result_path.exists():
                    report = json.loads(result_path.read_text())
                    assert report['checkpoint'] == args.checkpoint
                    assert all(report.get(key) == value for key, value in entry.items())
                    assert report['status'] == 'complete'
                else:
                    report = collect_group(policy, envs, config, entry, args.checkpoint, directory)
                completed += 1
                mixed += report['mixed_outcomes']
                write_json(status_path, {'status': 'running', 'groups': completed,
                           'total_groups': len(entries), 'mixed_outcome_groups': mixed, 'pid': os.getpid()})
                print(json.dumps({k: report[k] for k in ('id', 'parent_success', 'candidate_successes',
                      'root_env_steps', 'mixed_outcomes', 'seconds')}), flush=True)
        write_json(status_path, {'status': 'complete', 'groups': completed,
                   'total_groups': len(entries), 'mixed_outcome_groups': mixed})
    except BaseException as error:
        write_json(status_path, {'status': 'failed', 'groups': completed, 'error': repr(error)})
        raise


if __name__ == '__main__':
    main()
