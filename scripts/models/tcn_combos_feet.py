"""Matched TCN 3D: solo/17, solo+combos/17, solo+combos/23.

Reuses the repository TCN, normalization, split and metrics. Training never
receives test arrays. All checkpoints and validation thresholds are frozen
before the separate evaluation stage reads test predictions.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import common
import tcn
from dataset import ROOT


HERE = Path(__file__).resolve()
REPO = HERE.parents[2]
DATA = Path(ROOT).resolve()
FILES = {
    'solo17': 'joints3d_sam3db.npz',
    'solo23': 'joints3d_sam3db_feet.npz',
    'combo17': 'joints3d_sam3db_combos.npz',
    'combo23': 'joints3d_sam3db_combos_feet.npz',
    'intersection': 'joints_25fps_final.npz',
}
VARIANTS = {'solo17': 17, 'combos17': 17, 'combos23': 23}
FLIP23 = list(common.FORMATS['coco3d']['flip']) + [20, 21, 22, 17, 18, 19]
EXPECTED_COUNTS = {'train': 2063, 'val': 238, 'test': 555, 'combos': 1116}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    os.replace(temp, path)


def write_csv(path, records):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def load_packed(path, csv_path):
    """Same row order/filter as dataset.load_dataset, with either solo or combo CSV."""
    with np.load(path, allow_pickle=False) as z:
        names, offsets, keypoints = z['names'], z['offsets'], z['kpts']
        if len(set(names.tolist())) != len(names):
            raise ValueError(f'Duplicate NPZ names: {path}')
        if (offsets.shape != (len(names) + 1,) or offsets[0] != 0
                or offsets[-1] != len(keypoints) or np.any(np.diff(offsets) <= 0)):
            raise ValueError(f'Invalid frame offsets: {path}')
        index = {str(n): i for i, n in enumerate(names)}
        table = pd.read_csv(csv_path, keep_default_na=False)
        if table['name'].duplicated().any():
            raise ValueError(f'Duplicate CSV names: {csv_path}')
        table = table[(table['invalid'] == 0) & table['name'].isin(index)]
        rows = []
        for r in table.to_dict('records'):
            i = index[r['name']]
            r['kpts'] = keypoints[offsets[i]:offsets[i + 1]].astype(np.float32)
            r['fps'] = float(z['fps'][i])
            rows.append(r)
    return rows


def pair_rows(a, b, label):
    """Require identical identity, timing and first 17 joints, including NaNs."""
    if [r['name'] for r in a] != [r['name'] for r in b]:
        raise ValueError(f'{label}: 17/23 file coverage or ordering differs')
    for x, y in zip(a, b):
        if any(x[k] != y[k] for k in ('label', 'sample', 'split', 'fps')):
            raise ValueError(f'{label}: row metadata differs for {x["name"]}')
        if (x['kpts'].shape[1:] != (17, 3) or y['kpts'].shape[1:] != (23, 3)
                or not np.array_equal(x['kpts'], y['kpts'][:, :17], equal_nan=True)):
            raise ValueError(f'{label}: original joints differ for {x["name"]}')


def select_combos(rows, train, val, test):
    groups = [{str(r['sample']) for r in rs} for rs in (train, val, test)]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError('A program occurs in more than one solo split')
    known_names = {r['name'] for rs in (train, val, test) for r in rs}
    selected = [r for r in rows if r['split'] == 'train' and str(r['sample']) in groups[0]]
    if known_names & {r['name'] for r in selected}:
        raise ValueError('Combination names overlap solo names')
    return selected


def prepare_data(a):
    paths = {k: DATA / v for k, v in FILES.items()}
    for path in list(paths.values()) + [DATA / 'clips.csv', DATA / 'clips_combos.csv']:
        if not path.is_file():
            raise FileNotFoundError(f'Missing {path}; update the existing repository first.')
    s17 = load_packed(paths['solo17'], DATA / 'clips.csv')
    s23 = load_packed(paths['solo23'], DATA / 'clips.csv')
    c17 = load_packed(paths['combo17'], DATA / 'clips_combos.csv')
    c23 = load_packed(paths['combo23'], DATA / 'clips_combos.csv')
    pair_rows(s17, s23, 'solo')
    pair_rows(c17, c23, 'combination')
    with np.load(paths['intersection'], allow_pickle=False) as z:
        common_names = set(z['names'].tolist())
    solo = [r for r in s17 if r['name'] in common_names]
    tr, va = common.val_split([r for r in solo if r['split'] == 'train'])
    te = [r for r in solo if r['split'] == 'test']
    cb = select_combos(c17, tr, va, te)
    by23 = {r['name']: r for r in s23 + c23}
    rows = {'train': tr, 'val': va, 'test': te, 'combos': cb}
    counts = {k: len(v) for k, v in rows.items()}
    if counts != EXPECTED_COUNTS:
        raise ValueError(f'Clip counts changed: {counts}, expected {EXPECTED_COUNTS}. '
                         'Review the data/split before changing this fixed protocol.')
    for split, rs in rows.items():
        if len({r['name'] for r in rs}) != len(rs):
            raise ValueError(f'Duplicate names in {split}')
        labels = {r['label'] for r in rs}
        if not labels <= {'ok', 'q', '<', '<<'}:
            raise ValueError(f'Unexpected labels: {labels}')
        for r in rs:
            if r['fps'] != 25.0 or np.isinf(r['kpts']).any():
                raise ValueError(f'Unexpected fps or infinity in {r["name"]}')
    # Test coordinates may be checked for data integrity, but are never inputs to fitting.
    sources = [HERE, HERE.with_name('tcn.py'), HERE.with_name('common.py'),
               REPO / 'scripts/data/dataset.py']
    training = {k: getattr(a, k) for k in ('epochs', 'patience', 'bs', 'lr', 'wd',
                                          'hidden', 'levels', 'drop', 'seeds', 'predict_bs')}
    protocol = {
        'version': 1, 'source_reference_commit': '2a6b3c21738f94ed68a6006e8f456097695a8078',
        'training': training, 'variants': VARIANTS,
        'counts': counts,
        'under_counts': {k: sum(common.is_under(r['label']) for r in rs) for k, rs in rows.items()},
        'programs': {k: sorted({str(r['sample']) for r in rs}) for k, rs in rows.items()},
        'names': {k: [r['name'] for r in rs] for k, rs in rows.items()},
        'data_sha256': {str(p.relative_to(REPO)): sha(p) for p in paths.values()},
        'csv_sha256': {f: sha(DATA / f) for f in ('clips.csv', 'clips_combos.csv')},
        'source_sha256': {str(p.relative_to(REPO)): sha(p) for p in sources},
        'max_frames': common.MAX_T, 'mirror_probability': 0.5, 'flip23': FLIP23,
        'normalization': 'common.normalize(coco3d): hip center, median torso scale, fill_nan',
        'alignment': '17/23 row identity and first 17 coordinates checked exactly including NaN',
        'truncation_counts': {k: sum(len(r['kpts']) > common.MAX_T for r in rs) for k, rs in rows.items()},
        'selection': 'Fixed three settings, validation AP early stopping; validation F1 thresholds',
        'test_policy': 'No test predictions during training. Evaluate all predeclared checkpoints after training.',
        'extras_off': ['metadata', 'angles', 'velocity', 'bone vectors', 'new augmentation', 'gradient clipping'],
        'notes': ['Class weights recomputed on each training set, matching the shared TCN recipe.',
                  'Combos add optimizer steps per epoch as in bigru_combos.py.',
                  '23 inputs increase first-layer parameters; this is a practical input comparison.',
                  'Test set has been viewed in previous development; it is not a fresh blind holdout.'],
    }
    freeze_protocol(a.out, protocol)
    print('Data check:', counts, 'under:', protocol['under_counts'], flush=True)
    return rows, by23, protocol


def freeze_protocol(out, protocol):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / 'protocol.json'
    # Exclusive creation is safe when seed-array jobs start together.
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError:
        for _ in range(100):
            try:
                existing = json.loads(path.read_text())
                break
            except json.JSONDecodeError:
                time.sleep(0.05)
        else:
            raise RuntimeError('Protocol file was not completed; inspect the output directory')
        if existing != protocol:
            raise ValueError('Data, source or settings changed. Use a NEW --out directory.')
    else:
        with os.fdopen(fd, 'w') as f:
            f.write(json.dumps(protocol, indent=2) + '\n')


def arrays(rows, joints):
    x = np.zeros((len(rows), common.MAX_T, joints, 3), np.float32)
    m = np.zeros((len(rows), common.MAX_T), np.float32)
    for i, r in enumerate(rows):
        k = common.normalize(r['kpts'], 'coco3d')[:common.MAX_T, :joints]
        if k.shape[1:] != (joints, 3) or not np.isfinite(k).all():
            raise ValueError(f'Invalid normalized data for {r["name"]}')
        x[i, :len(k)] = k
        m[i, :len(k)] = 1
    return x.reshape(len(rows), common.MAX_T, -1), m, np.array(
        [common.is_under(r['label']) for r in rows], np.float32)


def mirror(x, joints):
    selected = torch.rand(x.shape[0], device=x.device) < 0.5
    if selected.any():
        v = x[selected].reshape(int(selected.sum()), x.shape[1], joints, 3)
        v = v[:, :, FLIP23[:joints]].clone()
        v[..., 0] *= -1
        x = x.clone()
        x[selected] = v.reshape(len(v), x.shape[1], -1)
    return x


@torch.no_grad()
def predict(model, arr, device, bs):
    model.eval()
    x, m = arr[:2]
    return np.concatenate([torch.sigmoid(model(torch.from_numpy(x[i:i + bs]).to(device),
        torch.from_numpy(m[i:i + bs]).to(device))).cpu().numpy() for i in range(0, len(x), bs)])


def prediction_rows(rows, p, split, seed):
    return [dict(name=r['name'], sample=str(r['sample']), split=split, jump=r['jump'],
                 label=r['label'], under=common.is_under(r['label']), seed=seed, prob=float(prob))
            for r, prob in zip(rows, p)]


def read_val(path, rows):
    table = pd.read_csv(path, keep_default_na=False, dtype={'prob': str})
    if (table['name'].tolist() != [r['name'] for r in rows]
            or table['under'].tolist() != [common.is_under(r['label']) for r in rows]
            or not (table['split'] == 'val').all()):
        raise ValueError(f'Validation predictions do not match frozen rows: {path}')
    p = table['prob'].to_numpy(float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError(f'Invalid probabilities: {path}')
    return p


def train_one(seed, variant, tr, va, va_rows, a, protocol):
    folder = Path(a.out) / 'runs' / variant / f'seed{seed}'
    folder.mkdir(parents=True, exist_ok=True)
    result_path = folder / 'train_result.json'
    if result_path.exists():
        old = json.loads(result_path.read_text())
        if old['protocol_sha256'] != digest(protocol):
            raise ValueError('Stale seed result')
        if any(sha(folder / f) != h for f, h in old['artifact_sha256'].items()):
            raise ValueError('Saved seed artifacts changed')
        read_val(folder / 'val.csv', va_rows)
        print(f'Reusing completed {variant}/seed{seed}', flush=True)
        return
    device = torch.device(a.device)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    j = VARIANTS[variant]
    model = tcn.TCN(c_in=j * 3, hidden=a.hidden, levels=a.levels, drop=a.drop).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    positive_weight = float((1 - tr[2].mean()) / tr[2].mean())
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=device))
    x, m, y = [torch.from_numpy(v).to(device) for v in tr]
    best, wait, best_epoch, state = -1.0, 0, 0, None
    curve = []
    started = time.time()
    for epoch in range(1, a.epochs + 1):
        model.train()
        total = 0.0
        for idx in torch.randperm(len(x), device=device).split(a.bs):
            loss = lossf(model(mirror(x[idx], j), m[idx]), y[idx])
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite training loss')
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(idx)
        pv = predict(model, va, device, a.predict_bs)
        ap = float(average_precision_score(va[2], pv))
        curve.append(dict(epoch=epoch, train_loss=total / len(x), val_ap=ap,
                          elapsed_seconds=time.time() - started))
        print(f'{variant} seed={seed} epoch={epoch} loss={total / len(x):.4f} val_AP={ap:.4f}', flush=True)
        if ap > best:
            best, best_epoch, wait = ap, epoch, 0
            state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        if wait >= a.patience:
            break
    model.load_state_dict(state)
    pv = predict(model, va, device, a.predict_bs)
    threshold = common.best_threshold(va[2], pv)
    config = dict(c_in=j * 3, hidden=a.hidden, levels=a.levels, drop=a.drop)
    checkpoint = dict(state_dict=state, model_config=config, seed=seed, variant=variant,
                      threshold=threshold, best_epoch=best_epoch, protocol_sha256=digest(protocol))
    temporary = folder / 'best.pt.tmp'
    torch.save(checkpoint, temporary)
    os.replace(temporary, folder / 'best.pt')
    write_csv(folder / 'curve.csv', curve)
    write_csv(folder / 'val.csv', prediction_rows(va_rows, pv, 'val', seed))
    result = dict(seed=seed, variant=variant, protocol_sha256=digest(protocol), best_epoch=best_epoch,
                  epochs_run=epoch, val_ap=float(average_precision_score(va[2], pv)),
                  threshold=threshold, train_clips=len(x), train_under=int(tr[2].sum()),
                  pos_weight=positive_weight, params=sum(p.numel() for p in model.parameters()),
                  model_config=config, elapsed_seconds=time.time() - started,
                  environment=environment(a), test_inference_done=False,
                  artifact_sha256={f: sha(folder / f) for f in ('best.pt', 'curve.csv', 'val.csv')})
    write_json(result_path, result)
    del model, opt, x, m, y
    if device.type == 'cuda':
        torch.cuda.empty_cache()


def environment(a):
    return dict(python=platform.python_version(), torch=str(torch.__version__),
                numpy=np.__version__, device=a.device,
                gpu=torch.cuda.get_device_name() if torch.cuda.is_available() else None,
                threads=torch.get_num_threads(), cuda=torch.version.cuda,
                cudnn_deterministic=torch.backends.cudnn.deterministic,
                cudnn_benchmark=torch.backends.cudnn.benchmark)


def variant_rows(rows, by23, variant):
    rs = rows['train'] + ([] if variant == 'solo17' else rows['combos'])
    return rs if variant != 'combos23' else [by23[r['name']] for r in rs]


def train_stage(rows, by23, a, protocol):
    for variant, j in VARIANTS.items():
        tr_rows = variant_rows(rows, by23, variant)
        va_rows = rows['val'] if j == 17 else [by23[r['name']] for r in rows['val']]
        tr, va = arrays(tr_rows, j), arrays(va_rows, j)
        seeds = range(a.seeds) if a.seed is None else [a.seed]
        for seed in seeds:
            train_one(seed, variant, tr, va, rows['val'], a, protocol)


def freeze_evaluation(rows, a, protocol):
    """Validate every completed run and freeze all thresholds before ANY test inference."""
    plan = dict(protocol_sha256=digest(protocol), variants={})
    for variant in VARIANTS:
        records, probabilities = [], []
        for seed in range(a.seeds):
            folder = Path(a.out) / 'runs' / variant / f'seed{seed}'
            result = json.loads((folder / 'train_result.json').read_text())
            if result['protocol_sha256'] != digest(protocol):
                raise ValueError('Training result has a different protocol')
            for f, h in result['artifact_sha256'].items():
                if sha(folder / f) != h:
                    raise ValueError(f'Changed training artifact: {folder / f}')
            pv = read_val(folder / 'val.csv', rows['val'])
            threshold = common.best_threshold(np.array([common.is_under(r['label']) for r in rows['val']]), pv)
            if threshold != result['threshold']:
                raise ValueError('Validation threshold mismatch')
            probabilities.append(pv)
            records.append(dict(seed=seed, threshold=threshold, checkpoint_sha256=sha(folder / 'best.pt')))
        yv = np.array([common.is_under(r['label']) for r in rows['val']])
        mean_p = np.mean(probabilities, axis=0)
        plan['variants'][variant] = dict(seeds=records,
            ensemble_threshold=common.best_threshold(yv, mean_p),
            ensemble_val_ap=float(average_precision_score(yv, mean_p)))
    path = Path(a.out) / 'evaluation_plan.json'
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError('Frozen evaluation plan changed')
    write_json(path, plan)
    return plan


def judge_scores(rows):
    """Optional post-hoc subgroup analysis; GOE is never a model input or tuning target."""
    scores, cache = [], {}
    for r in rows:
        prog, element = r['name'][1:].split('_', 1)
        path = REPO / 'dataset/original/annotation' / f'{prog}.json'
        if not path.exists():
            return None
        if prog not in cache:
            cache[prog] = json.loads(path.read_text())['executed_element']
        scores.append(float(np.mean(cache[prog][element]['judge_score'])))
    return np.array(scores)


def subgroup(y, p, threshold, goe):
    selected = goe <= -2
    ys, ps = y[selected], p[selected]
    flags = ps >= threshold
    return dict(clips=int(selected.sum()), under=int(ys.sum()),
                roc_auc=float(roc_auc_score(ys, ps)) if len(np.unique(ys)) == 2 else None,
                caught=int((flags & (ys == 1)).sum()), false_alarms=int((flags & (ys == 0)).sum()))


def group_bootstrap(y, pa, pb, groups, n=2000):
    """Paired resampling of programs, retaining all their test jumps together."""
    unique = np.unique(groups)
    index = [np.flatnonzero(groups == g) for g in unique]
    rng, differences = np.random.default_rng(2470523), []
    for _ in range(n):
        selected = np.concatenate([index[i] for i in rng.integers(0, len(unique), len(unique))])
        if len(np.unique(y[selected])) == 2:
            differences.append(average_precision_score(y[selected], pb[selected])
                               - average_precision_score(y[selected], pa[selected]))
    return dict(delta_ap=float(average_precision_score(y, pb) - average_precision_score(y, pa)),
                ci95=np.percentile(differences, [2.5, 97.5]).tolist(),
                repetitions=len(differences), unit='program',
                caveat='Conditional on these fitted ensembles and this repeatedly viewed test set')


def evaluate_stage(rows, by23, a, protocol):
    plan = freeze_evaluation(rows, a, protocol)
    summaries, ensemble_predictions = {}, {}
    device = torch.device(a.device)
    y = np.array([common.is_under(r['label']) for r in rows['test']])
    goe = judge_scores(rows['test'])
    for variant, j in VARIANTS.items():
        test_rows = rows['test'] if j == 17 else [by23[r['name']] for r in rows['test']]
        te = arrays(test_rows, j)
        test_p, val_p, individual = [], [], []
        records = []
        for entry in plan['variants'][variant]['seeds']:
            seed = entry['seed']
            folder = Path(a.out) / 'runs' / variant / f'seed{seed}'
            checkpoint = torch.load(folder / 'best.pt', map_location='cpu', weights_only=True)
            if checkpoint['protocol_sha256'] != digest(protocol) or checkpoint['threshold'] != entry['threshold']:
                raise ValueError('Checkpoint does not match frozen evaluation plan')
            model = tcn.TCN(**checkpoint['model_config']).to(device)
            model.load_state_dict(checkpoint['state_dict'])
            p = predict(model, te, device, a.predict_bs)
            pv = read_val(folder / 'val.csv', rows['val'])
            r = dict(seed=seed, threshold=entry['threshold'], **common.scores(y, p, entry['threshold']))
            if goe is not None:
                r['low_goe'] = subgroup(y, p, entry['threshold'], goe)
            individual.append(r)
            test_p.append(p)
            val_p.append(pv)
            records.extend(prediction_rows(rows['val'], pv, 'val', seed))
            records.extend(prediction_rows(rows['test'], p, 'test', seed))
            del model
        pt, pv = np.mean(test_p, axis=0), np.mean(val_p, axis=0)
        threshold = plan['variants'][variant]['ensemble_threshold']
        ensemble = dict(threshold=threshold, **common.scores(y, pt, threshold))
        if goe is not None:
            ensemble['low_goe'] = subgroup(y, pt, threshold, goe)
        records.extend(prediction_rows(rows['val'], pv, 'val', 'mean'))
        records.extend(prediction_rows(rows['test'], pt, 'test', 'mean'))
        write_csv(Path(a.out) / 'preds' / f'{variant}.csv', records)
        keys = ('pr_auc', 'roc_auc', 'precision', 'recall', 'f1')
        summaries[variant] = dict(
            seeds=individual, mean={k: float(np.mean([r[k] for r in individual])) for k in keys},
            std={k: float(np.std([r[k] for r in individual], ddof=0)) for k in keys},
            ensemble=ensemble, val_ensemble_ap=plan['variants'][variant]['ensemble_val_ap'])
        ensemble_predictions[variant] = pt
    groups = np.array([str(r['sample']) for r in rows['test']])
    comparisons = {f'{b}_minus_{x}': group_bootstrap(y, ensemble_predictions[x], ensemble_predictions[b], groups, a.bootstrap)
                   for x, b in [('solo17', 'combos17'), ('combos17', 'combos23')]}
    write_json(Path(a.out) / 'results.json', dict(protocol_sha256=digest(protocol),
        results=summaries, paired_program_bootstrap=comparisons, environment=environment(a)))
    report_lines = ['TCN 3D — matched three-way comparison', '',
        'Test AP is average precision, not accuracy. All settings were fixed before this evaluation.',
        '| Input | Mean Test AP ± std | Ensemble AP |', '|---|---:|---:|']
    cells = []
    for variant, r in summaries.items():
        cell = f'{r["mean"]["pr_auc"]:.3f} ± {r["std"]["pr_auc"]:.3f} ({r["ensemble"]["pr_auc"]:.3f})'
        report_lines.append(f'| {variant} | {r["mean"]["pr_auc"]:.3f} ± {r["std"]["pr_auc"]:.3f} | {r["ensemble"]["pr_auc"]:.3f} |')
        cells.append(cell)
    report_lines += ['', f'Seeds: 0–{a.seeds-1}; std uses ddof=0. All F1 thresholds selected on val.',
        '', 'README row (replace the TCN row only after reviewing the full results):', '',
        '| TCN | ' + ' | '.join(cells) + ' |', '',
        'The solo baseline is rerun here; it need not equal the old 0.402 result.',
        '23 points change first-layer capacity as well as the available coordinates.',
        'Combos use more optimizer updates per epoch and recomputed class weights.',
        'Keep all three results, including unsuccessful comparisons. Do not tune on test.']
    if a.seeds != 5:
        report_lines.insert(1, 'NONFINAL CHECK: seed count is not five; do not use this as the final README row.')
    text = '\n'.join(report_lines) + '\n'
    (Path(a.out) / 'report.txt').write_text(text)
    print(text, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', choices=['audit', 'train', 'evaluate', 'all'], default='all')
    p.add_argument('--seed', type=int, default=None, help='One array seed (train stage only)')
    p.add_argument('--seeds', type=int, default=5)
    p.add_argument('--epochs', type=int, default=60)
    p.add_argument('--patience', type=int, default=12)
    p.add_argument('--bs', type=int, default=64)
    p.add_argument('--predict-bs', type=int, default=256)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--wd', type=float, default=1e-3)
    p.add_argument('--hidden', type=int, default=64)
    p.add_argument('--levels', type=int, default=6)
    p.add_argument('--drop', type=float, default=0.2)
    p.add_argument('--bootstrap', type=int, default=2000)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out', default='results/tcn_combos_feet')
    a = p.parse_args()
    if min(a.seeds, a.epochs, a.patience, a.bs, a.predict_bs, a.bootstrap, a.threads) < 1:
        p.error('Counts must be positive')
    if a.seed is not None and (a.stage != 'train' or not 0 <= a.seed < a.seeds):
        p.error('--seed requires train stage and a seed in 0..seeds-1')
    if a.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA GPU is unavailable in this Python environment')
    torch.set_num_threads(a.threads)
    a.out = str(Path(a.out).resolve())
    rows, by23, protocol = prepare_data(a)
    if a.stage in ('train', 'all'):
        print('Training environment:', environment(a), flush=True)
        train_stage(rows, by23, a, protocol)
    if a.stage in ('evaluate', 'all'):
        evaluate_stage(rows, by23, a, protocol)


if __name__ == '__main__':
    main()
