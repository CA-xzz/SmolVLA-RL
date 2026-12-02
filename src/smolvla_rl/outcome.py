"""Train an outcome ensemble with completed, same-state candidate continuations."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import seed_all, write_json
from .protocol import digest


class OutcomeValueModel(nn.Module):
    def __init__(self, feature_dim, action_steps, hidden=256, action_bounds=None):
        super().__init__()
        self.feature_dim, self.action_steps, self.hidden = feature_dim, action_steps, hidden
        self.has_action_bounds = action_bounds is not None
        if self.has_action_bounds:
            self.register_buffer("action_low", torch.tensor(action_bounds[0], dtype=torch.float32))
            self.register_buffer("action_high", torch.tensor(action_bounds[1], dtype=torch.float32))
        self.observation = nn.Sequential(nn.LayerNorm(feature_dim), nn.Linear(feature_dim, hidden), nn.SiLU())
        self.action = nn.Sequential(nn.Flatten(1), nn.Linear(action_steps * 7, hidden), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(2 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    def forward(self, features, actions):
        if self.has_action_bounds:
            actions = torch.maximum(torch.minimum(actions, self.action_high), self.action_low)
        return self.head(torch.cat([self.observation(features.float()), self.action(actions.float())], -1)).squeeze(-1)

class OutcomeEnsemble(nn.Module):
    def __init__(self, architecture, states):
        super().__init__()
        self.feature_dim, self.action_steps = architecture["feature_dim"], architecture["action_steps"]
        self.members = nn.ModuleList([OutcomeValueModel(**architecture) for _ in states])
        for model, state in zip(self.members, states):
            model.load_state_dict(state)

    def probabilities(self, features, actions):
        return torch.stack([m(features, actions).sigmoid() for m in self.members])

    def forward(self, features, actions):
        return torch.logit(self.probabilities(features, actions).mean(0).clamp(1e-6, 1 - 1e-6))

    def choose(self, features, actions, candidates, batch):
        p = self.probabilities(features, actions).reshape(len(self.members), candidates, batch).permute(2, 1, 0)
        scores = p.mean(-1)
        return scores.argmax(1), scores


def load_episodes(paths):
    features, actions, labels, weights = [], [], [], []
    for path in paths:
        with np.load(path) as data:
            features.append(data["features"].astype(np.float32))
            actions.append(data["actions"].astype(np.float32))
            labels.append(np.full(len(data["features"]), data["success"], dtype=np.float32))
            # Each complete episode contributes equal total weight.
            weights.append(np.full(len(data["features"]), 1 / len(data["features"]), dtype=np.float32))
    return tuple(torch.from_numpy(np.concatenate(x)) for x in (features, actions, labels, weights))


def load_outcome(path, device):
    state = torch.load(path, map_location="cpu", weights_only=False)
    if state.get("format_version") != 2:
        raise ValueError("Expected a success-probability ensemble checkpoint (format_version=2)")
    model = OutcomeEnsemble(state["architecture"], state["members"]).to(device)
    return model.eval(), state



def paired_loss(logits, outcomes):
    """Equal weight per mixed-outcome state, then per success/failure pair."""
    differences = logits[:, :, None] - logits[:, None, :]
    mask = (outcomes[:, :, None] == 1) & (outcomes[:, None, :] == 0)
    counts = mask.sum((1, 2))
    mixed = counts > 0
    per_state = (nn.functional.softplus(-differences) * mask).sum((1, 2)) / counts.clamp_min(1)
    return per_state[mixed].mean() if mixed.any() else logits.sum() * 0


def classification_metrics(logits, labels, weights=None):
    logits, labels = logits.flatten(), labels.flatten()
    weights = torch.ones_like(labels) if weights is None else weights.flatten()
    weights = weights / weights.sum()
    predictions, positive = logits >= 0, labels == 1
    tp = predictions & positive
    tn = ~predictions & ~positive
    fp = predictions & ~positive
    fn = ~predictions & positive
    positives, negatives = weights[positive].sum(), weights[~positive].sum()
    tpr = (weights[tp].sum() / positives).item() if positives else None
    tnr = (weights[tn].sum() / negatives).item() if negatives else None
    return {'accuracy': weights[predictions == positive].sum().item(),
            'balanced_accuracy': (tpr + tnr) / 2 if tpr is not None and tnr is not None else None,
            'success_recall': tpr, 'failure_recall': tnr,
            'positive_fraction': positives.item(),
            'majority_class_accuracy': max(positives.item(), negatives.item()),
            'raw_confusion_counts': {'tp': int(tp.sum()), 'tn': int(tn.sum()), 'fp': int(fp.sum()), 'fn': int(fn.sum())},
            'raw_accuracy': (predictions == positive).float().mean().item(),
            'bce': (nn.functional.binary_cross_entropy_with_logits(logits, labels, reduction='none') * weights).sum().item(),
            'brier': ((logits.sigmoid() - labels).square() * weights).sum().item()}


def candidate_metrics(probabilities, outcomes):
    logits = torch.logit(probabilities.clamp(1e-6, 1 - 1e-6))
    mask = (outcomes[:, :, None] == 1) & (outcomes[:, None, :] == 0)
    differences = probabilities[:, :, None] - probabilities[:, None, :]
    counts = mask.sum((1, 2))
    mixed = counts > 0
    pair_accuracy = (((differences > 0).float() + 0.5 * (differences == 0)) * mask).sum((1, 2)) / counts.clamp_min(1)
    selected = probabilities.argmax(1)
    selected_outcomes = outcomes.gather(1, selected[:, None]).squeeze(1)
    baseline = outcomes[:, 0]
    return {'groups': len(outcomes), 'mixed_outcome_groups': int(mixed.sum()),
            'bce': nn.functional.binary_cross_entropy_with_logits(logits, outcomes).item(),
            'brier': (probabilities - outcomes).square().mean().item(),
            'pair_loss': paired_loss(logits, outcomes).item() if mixed.any() else None,
            'pair_accuracy': pair_accuracy[mixed].mean().item() if mixed.any() else None,
            'selected_successes': int(selected_outcomes.sum()),
            'selected_success_rate': selected_outcomes.mean().item(),
            'baseline_success_rate': baseline.mean().item(),
            'random_candidate_success_rate': outcomes.mean().item(),
            'oracle_success_rate': outcomes.max(1).values.mean().item(),
            'binary_classification': classification_metrics(logits, outcomes),
            'wins_vs_baseline': int(((selected_outcomes == 1) & (baseline == 0)).sum()),
            'losses_vs_baseline': int(((selected_outcomes == 0) & (baseline == 1)).sum()),
            'nonbaseline_fraction': (selected != 0).float().mean().item()}


def validate_split(manifest):
    train = set(manifest['train_init_ids'])
    validation = set(manifest['validation_init_ids'])
    test = set(manifest['excluded_test_init_ids'])
    if train & validation or (train | validation) & test:
        raise ValueError('Initial states overlap between training, validation, or test')
    seen = set()
    for entry in manifest['episodes']:
        if entry['id'] in seen:
            raise ValueError('Duplicate parent group')
        seen.add(entry['id'])
        allowed = train if entry['split'] == 'train' else validation if entry['split'] == 'validation' else set()
        if entry['init_id'] not in allowed:
            raise ValueError('Parent split differs from its initial-state split')


def load_groups(collection, manifest, split):
    features, actions, outcomes, groups, signatures = [], [], [], [], set()
    for entry in manifest['episodes']:
        if entry['split'] != split:
            continue
        directory = collection / 'groups' / entry['id']
        status = json.loads((directory / 'status.json').read_text())
        if status['status'] != 'complete' or not status['baseline_reproduced_exactly']:
            raise ValueError(f'Incomplete or nonreproducible group: {directory}')
        with np.load(directory / 'candidates.npz') as data:
            metadata = json.loads(str(data['metadata']))
            if any(metadata[key] != value for key, value in entry.items()):
                raise ValueError('Candidate group differs from collection manifest')
            features.append(data['features'].astype(np.float32))
            actions.append(data['actions'].astype(np.float32))
            outcomes.append(data['outcomes'].astype(np.float32))
            signatures.add(metadata['feature_signature'])
        paths = [directory / 'parent.npz', *[directory / f'branch-{i}.npz' for i in range(4)]]
        for index, path in enumerate(paths):
            with np.load(path) as data:
                meta = json.loads(str(data['metadata']))
                if any(meta[key] != value for key, value in entry.items()):
                    raise ValueError('Trajectory metadata differs from parent group')
                assert meta['feature_signature'] in signatures
                expected = status['parent_success'] if index == 0 else status['candidate_successes'][index - 1]
                assert int(data['success']) == expected
                if index:
                    np.testing.assert_array_equal(data['features'][0], features[-1])
                    np.testing.assert_array_equal(data['actions'][0], actions[-1][index - 1])
                    assert outcomes[-1][index - 1] == expected
        groups.append(paths)
    if len(signatures) != 1:
        raise ValueError('Feature signatures differ')
    return tuple(torch.from_numpy(np.stack(x)) for x in (features, actions, outcomes)), groups, signatures.pop()


@torch.no_grad()
def root_probabilities(models, data, device):
    features, actions, _ = data
    members = []
    for model in models:
        model.eval()
        batches = []
        for f, a in zip(features.split(64), actions.split(64)):
            k = a.shape[1]
            batches.append(model(f[:, None].expand(-1, k, -1).reshape(-1, f.shape[-1]).to(device),
                                 a.flatten(0, 1).to(device)).sigmoid().reshape(-1, k).cpu())
        members.append(torch.cat(batches))
    return torch.stack(members).mean(0)


@torch.no_grad()
def trajectory_metrics(model, data, device):
    model.eval()
    logits = torch.cat([model(f.to(device), a.to(device)).cpu()
                        for f, a in zip(data[0].split(1024), data[1].split(1024))])
    return classification_metrics(logits, data[2], data[3])


def selection_key(metrics):
    return (metrics['selected_successes'], -metrics['pair_loss'], -metrics['bce'])


def optimize(model, optimizer, loss):
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collection', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--action-bounds-model', type=Path, required=True)
    parser.add_argument('--hidden', type=int, default=256)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--members', type=int, default=3)
    parser.add_argument('--pretrain-epochs', type=int, default=60)
    parser.add_argument('--ranking-epochs', type=int, default=40)
    parser.add_argument('--pretrain-patience', type=int, default=8)
    parser.add_argument('--ranking-patience', type=int, default=10)
    args = parser.parse_args()
    if min(args.members, args.hidden, args.pretrain_epochs, args.ranking_epochs) < 1:
        raise ValueError('Member count, width and training epochs must be positive')
    if (args.output / 'best.pt').exists():
        raise FileExistsError('Use a new outcome directory')
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(args.manifest.read_text())
    validate_split(manifest)
    roots, train_groups, signature = load_groups(args.collection, manifest, 'train')
    val_roots, val_groups, val_signature = load_groups(args.collection, manifest, 'validation')
    assert signature == val_signature
    if not ((val_roots[2].sum(1) > 0) & (val_roots[2].sum(1) < 4)).any():
        raise ValueError('Validation has no mixed-outcome candidate groups')
    from safetensors.torch import load_file
    stats_path = args.action_bounds_model / 'policy_postprocessor_step_0_unnormalizer_processor.safetensors'
    if digest(stats_path) != manifest['action_bounds_sha256']:
        raise ValueError('Action normalization differs from collection')
    stats = load_file(str(stats_path))
    mean, std = stats['action.mean'][:7], stats['action.std'][:7] + 1e-8
    architecture = {'feature_dim': roots[0].shape[-1], 'action_steps': roots[1].shape[2],
                    'hidden': args.hidden,
                    'action_bounds': [((-1 - mean) / std).tolist(), ((1 - mean) / std).tolist()]}
    protocol = {'task_id': manifest['task_id'], 'seed': args.seed, 'members': args.members,
                'pretrain_epochs': args.pretrain_epochs, 'ranking_epochs': args.ranking_epochs,
                'pretrain_early_stopping_patience': args.pretrain_patience,
                'ranking_early_stopping_patience': args.ranking_patience,
                'pretrain_lr': 3e-4, 'ranking_lr': 1e-4, 'weight_decay': 1e-4,
                'trajectory_batch': 256, 'candidate_group_batch': 64,
                'ranking_objective': 'trajectory BCE + candidate BCE + paired logistic ranking loss',
                'pair_weighting': 'equal per mixed-outcome state; equal per success/failure pair within state',
                'bootstrap_unit': 'parent group with all its candidate branches',
                'selection': 'highest validation selected successes, then lowest paired loss, then BCE; earlier epoch on ties',
                'pretrain_selection': 'lowest held-out trajectory BCE per member',
                'include_epoch_zero': True,
                'train_groups': len(train_groups), 'validation_groups': len(val_groups),
                'train_init_ids': manifest['train_init_ids'], 'validation_init_ids': manifest['validation_init_ids'],
                'excluded_test_init_ids': manifest['excluded_test_init_ids'],
                'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest()}
    write_json(args.output / 'protocol.json', protocol)
    validation = load_episodes([path for group in val_groups for path in group])
    models, samples, pretrain_history = [], [], []
    for member in range(args.members):
        seed_all(args.seed + member)
        indices = np.random.default_rng(args.seed + member).integers(0, len(train_groups), len(train_groups))
        sampled_paths = [path for i in indices for path in train_groups[i]]
        write_json(args.output / f'member-{member}-sample.json', [str(train_groups[i][0].parent) for i in indices])
        train = load_episodes(sampled_paths)
        samples.append(torch.from_numpy(indices))
        model = OutcomeValueModel(**architecture).to(args.device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
        best, best_state, history = math.inf, None, []
        normalizer = train[3].mean().to(args.device)
        for epoch in range(1, args.pretrain_epochs + 1):
            model.train()
            for ids in torch.randperm(len(train[0])).split(256):
                f, a, y, w = [x[ids].to(args.device) for x in train]
                loss = (nn.functional.binary_cross_entropy_with_logits(model(f, a), y, reduction='none') * w / normalizer).mean()
                optimize(model, optimizer, loss)
            metrics = trajectory_metrics(model, validation, args.device)
            record = {'stage': 'pretrain', 'member': member, 'epoch': epoch, **metrics}
            if epoch == 1 or epoch % 5 == 0 or epoch == args.pretrain_epochs:
                record['training'] = trajectory_metrics(model, train, args.device)
            history.append(record)
            print(json.dumps(record), flush=True)
            if metrics['bce'] < best:
                best, best_state = metrics['bce'], copy.deepcopy(model.state_dict())
                best_epoch = epoch
            if args.pretrain_patience > 0 and epoch - best_epoch >= args.pretrain_patience:
                print(json.dumps({'stage': 'pretrain_early_stop', 'member': member,
                                  'epoch': epoch, 'best_epoch': best_epoch}), flush=True)
                break
        model.load_state_dict(best_state)
        models.append(model)
        pretrain_history.append({'member': member, 'best_epoch': best_epoch,
                                'completed_epochs': epoch, 'history': history})
        torch.save({'architecture': architecture, 'model': {k: v.cpu() for k, v in best_state.items()},
                    'epoch': best_epoch, 'feature_signature': signature}, args.output / f'member-{member}-pretrained.pt')
        del train, optimizer, best_state
        write_json(args.output / 'pretrain-history.json', pretrain_history)
    # The three pretrained members also compete as epoch zero.
    metrics = candidate_metrics(root_probabilities(models, val_roots, args.device), val_roots[2])
    history, best_key, best_ranking_epoch = [], None, 0

    def consider(epoch, current):
        nonlocal best_key, best_ranking_epoch
        record = {'epoch': epoch, **current}
        if epoch == 0 or epoch % 5 == 0 or epoch == args.ranking_epochs:
            record['training'] = candidate_metrics(root_probabilities(models, roots, args.device), roots[2])
        history.append(record)
        print(json.dumps({'stage': 'ranking', **history[-1]}), flush=True)
        key = selection_key(current)
        if best_key is None or key > best_key:
            best_key = key
            best_ranking_epoch = epoch
            states = [{k: v.detach().cpu().clone() for k, v in model.state_dict().items()} for model in models]
            checkpoint = {'format_version': 2, 'architecture': architecture, 'members': states,
                          'feature_signature': signature,
                          'validation': current, 'ranking_epoch': epoch, 'protocol': protocol,
                          'train_episodes': 5 * len(train_groups), 'validation_episodes': 5 * len(val_groups)}
            temporary = args.output / 'best.tmp'
            torch.save(checkpoint, temporary)
            temporary.replace(args.output / 'best.pt')
            write_json(args.output / 'selected.json', {'epoch': epoch, **current})
        write_json(args.output / 'ranking-history.json', history)

    consider(0, metrics)
    optimizers = [torch.optim.AdamW(m.parameters(), lr=1e-4, weight_decay=1e-4) for m in models]
    # Load the unbootstrapped trajectories once; group multiplicities set sampling weights.
    train = load_episodes([path for group in train_groups for path in group])
    row_group = []
    for i, group in enumerate(train_groups):
        for path in group:
            with np.load(path) as data:
                row_group.extend([i] * len(data['features']))
    row_group = torch.tensor(row_group)
    row_weights = [train[3] * torch.bincount(indices, minlength=len(train_groups))[row_group] for indices in samples]
    for epoch in range(1, args.ranking_epochs + 1):
        for member, (model, optimizer, indices, weights) in enumerate(zip(models, optimizers, samples, row_weights)):
            seed_all(args.seed + member + 1000 * epoch)
            model.train()
            for group_ids in indices[torch.randperm(len(indices))].split(64):
                f, a, y = [x[group_ids].to(args.device) for x in roots]
                logits = model(f[:, None].expand(-1, 4, -1).reshape(-1, f.shape[-1]), a.flatten(0, 1)).reshape(-1, 4)
                ids = torch.multinomial(weights, 256, replacement=True)
                tf, ta, ty = [x[ids].to(args.device) for x in train[:3]]
                loss = (nn.functional.binary_cross_entropy_with_logits(model(tf, ta), ty)
                        + nn.functional.binary_cross_entropy_with_logits(logits, y) + paired_loss(logits, y))
                optimize(model, optimizer, loss)
        consider(epoch, candidate_metrics(root_probabilities(models, val_roots, args.device), val_roots[2]))
        if args.ranking_patience > 0 and epoch - best_ranking_epoch >= args.ranking_patience:
            print(json.dumps({'stage': 'ranking_early_stop', 'epoch': epoch,
                              'best_epoch': best_ranking_epoch}), flush=True)
            break
    selected, state = load_outcome(args.output / 'best.pt', args.device)
    final = {'status': 'complete', 'selected_epoch': state['ranking_epoch'],
             'pretrain_epochs_completed': [m['completed_epochs'] for m in pretrain_history],
             'pretrain_selected_epochs': [m['best_epoch'] for m in pretrain_history],
             'ranking_epochs_completed': history[-1]['epoch'],
             'candidate_validation': state['validation'],
             'trajectory_validation': trajectory_metrics(selected, validation, args.device),
             'candidate_training': candidate_metrics(root_probabilities([selected], roots, args.device), roots[2]),
             'trajectory_training': trajectory_metrics(selected, train, args.device),
             'checkpoint_sha256': hashlib.sha256((args.output / 'best.pt').read_bytes()).hexdigest()}
    write_json(args.output / 'summary.json', final)
    print(json.dumps(final), flush=True)


if __name__ == '__main__':
    main()
