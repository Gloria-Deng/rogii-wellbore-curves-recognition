"""Fit a depth-local curve selector using matches from annotated wells."""

import argparse
import gzip
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor

WINDOW = 1600


SOURCES = ("pruned", "local", "ranked")
LEARNED = {"learned_recall": .38, "learned_precision": .49}
VARIANTS = (*LEARNED, "ranked_recover", "pruned_restore")
_METRIC = None
_CLIP = None


def load_modules(data, upstream):
    sys.path[:0] = [str(data.resolve()), str(Path(__file__).resolve().parent)]
    global _METRIC, _CLIP
    import metric
    from research.window_pruning import clip_to_depth

    _METRIC, _CLIP = metric, clip_to_depth


def read_predictions(root, well):
    for source in SOURCES:
        with gzip.open(root / source / f"{well}.gz", "rt", encoding="utf-8") as handle:
            yield json.load(handle)


def candidates(windows):
    entries = []
    for source, curves in enumerate(windows):
        for curve in curves:
            points = sampled_points(curve)
            if not len(points):
                continue
            entries.append((source, curve, points))
    return entries


def features(entries, index, height):
    n = len(entries)
    trees = [cKDTree(entry[2]) for entry in entries]
    overlap = np.eye(n)
    low = np.asarray([entry[2].min(axis=0) for entry in entries])
    high = np.asarray([entry[2].max(axis=0) for entry in entries])
    for a, (_, _, points) in enumerate(entries):
        near = ((low[:a] <= high[a] + 5.5) & (high[:a] >= low[a] - 5.5)).all(axis=1)
        for b in np.flatnonzero(near):
            other = entries[b][2]
            if np.array_equal(points, other):
                overlap[a, b] = overlap[b, a] = 1.
                continue
            overlap[a, b] = np.isfinite(trees[b].query(points, distance_upper_bound=5.5)[0]).mean()
            overlap[b, a] = np.isfinite(trees[a].query(other, distance_upper_bound=5.5)[0]).mean()
    columns = []
    sources = np.asarray([entry[0] for entry in entries])
    for row, (source, curve, points) in enumerate(entries):
        x, y = points.T
        depths = len(np.unique((y - index * WINDOW).astype(int) // 8)) * 8
        counts = np.unique(x.round().astype(int), return_counts=True)[1]
        lengths = sorted([len(part) for part in curve])
        matching = np.minimum(overlap[row], overlap[:, row])
        agreements = [matching[sources == code].max(initial=0) if code != source else 0.0
                      for code in range(len(SOURCES))]
        novelty = [np.sum(sources == code) for code in range(len(SOURCES))]
        columns.append([source, np.log1p(len(points)), depths / WINDOW, np.ptp(y) / WINDOW,
                        np.log1p(np.ptp(x)), counts.max() / len(points), np.log1p(len(curve)),
                        np.log1p(lengths[-1]), np.log1p(np.median(lengths)),
                        (y.min() - index * WINDOW) / WINDOW,
                        ((index + 1) * WINDOW - y.max()) / WINDOW,
                        y.mean() / max(height, 1), *novelty, *agreements])
    return np.asarray(columns), overlap


def targets(entries, annotated, zone):
    out = []
    truth = annotated.window(zone) if len(zone) else []
    for _, curve, _ in entries:
        prediction = _METRIC._prepare(curve, zone) if truth else None
        if prediction is None:
            out.append(np.nan)
        else:
            best = max(_METRIC._pair_f(prediction, actual) for actual in truth)
            out.append(best if best >= _METRIC.PAIR_F_MIN else 0.0)
    return np.asarray(out)


def select(entries, scores, overlap, cutoff):
    chosen = []
    for i in np.argsort(-scores, kind="stable"):
        if scores[i] < cutoff:
            break
        if any(min(overlap[i, j], overlap[j, i]) > .45 or max(overlap[i, j], overlap[j, i]) > .87
               for j in chosen):
            continue
        chosen.append(i)
    return [entries[i][1] for i in chosen]


def recover(entries, matrix, overlap, primary="ranked", alternatives="local", scores=None):
    """Keep the primary traces and add distinct curves with good depth coverage."""
    chosen = [i for i, entry in enumerate(entries) if SOURCES[entry[0]] == primary]
    additions = [i for i, entry in enumerate(entries)
                 if SOURCES[entry[0]] == alternatives and matrix[i, 2] >= .35]
    if scores is not None:
        additions = [i for i in additions if scores[i] >= .67 and matrix[i, 2] >= .45]
    for i in sorted(additions, key=lambda item: matrix[item, 2], reverse=True):
        if any(overlap[i, j] > .37 or overlap[j, i] > .63 for j in chosen):
            continue
        if chosen:
            tree = cKDTree(np.concatenate([entries[j][2] for j in chosen]))
            covered = np.isfinite(tree.query(entries[i][2], distance_upper_bound=5.5)[0]).mean()
            if covered > .42:
                continue
        chosen.append(i)
    return [entries[i][1] for i in chosen]


def process(task):
    well, root, annotations, output, predictor, variants = task
    predictions = list(read_predictions(root, well))
    height = 1 + max((point[1] for curves in predictions for curve in curves for point in curve
                      if point is not None), default=0)
    windows = [by_window(curves, height, _CLIP) for curves in predictions]
    training_rows = []
    retained = {name: [] for name in variants}
    if annotations is not None:
        gt = _METRIC._Parts(_METRIC._parse_curves(annotations[0], ValueError, well))
        zones = _METRIC._parse_zone(annotations[1])
    for index, window in enumerate(zip(*windows)):
        entries = candidates(window)
        matrix, overlap = features(entries, index, height)
        if annotations is not None and len(entries):
            zone = zones.copy()
            zone[:, 1] = np.maximum(zone[:, 1], index * WINDOW)
            zone[:, 3] = np.minimum(zone[:, 3], (index + 1) * WINDOW)
            target = targets(entries, gt, zone[zone[:, 3] > zone[:, 1]])
            if np.any(np.isfinite(target)):
                training_rows.append(np.c_[matrix, target][np.isfinite(target)])
        if predictor is not None:
            scores = predictor.predict(matrix) if len(entries) else np.empty(0)
            for name in variants:
                if name in LEARNED:
                    chosen = select(entries, scores, overlap, LEARNED[name])
                elif name == "ranked_recover":
                    chosen = recover(entries, matrix, overlap)
                else:
                    chosen = recover(entries, matrix, overlap, "pruned", "ranked", scores)
                retained[name].append(chosen)
    if predictor is not None:
        for name, window in retained.items():
            path = output / name / f"{well}.gz"
            path.parent.mkdir(parents=True, exist_ok=True)
            partial = path.with_suffix(".part")
            with gzip.open(partial, "wt", encoding="utf-8", compresslevel=3) as handle:
                json.dump(pack_windows(window), handle, separators=(",", ":"))
            partial.replace(path)
    return np.concatenate(training_rows) if training_rows else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("fit", "validation", "test"))
    parser.add_argument("predictions", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--upstream", type=Path, default=Path("upstream"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "6")))
    parser.add_argument("--fit-count", type=int, help="Number of completed wells to use for fitting")
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--resume", action="store_true", help="Reuse completed predictions from this same fitted selector")
    parser.add_argument("--wells-file", type=Path, help="Process only the listed test or validation well IDs")
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    load_modules(args.data, args.upstream)
    wells = sorted(set.intersection(*[
        {path.stem for path in (args.predictions / source).glob("*.gz")}
        for source in SOURCES
    ]))
    if args.mode == "fit":
        rng = np.random.default_rng(9127)
        inspected = wells[:6]
        count = args.fit_count if args.fit_count is not None else len(wells) // 2
        if not len(inspected) <= count < len(wells):
            raise ValueError("Choose a fit size that includes the six inspected wells and leaves wells for scoring")
        training = sorted(inspected + list(rng.permutation(wells[6:])[:count - len(inspected)]))
        labels = pd.read_csv(args.data / "train_curves_b12.csv", dtype={"id": str}).set_index("id")
        tasks = [(well, args.predictions, tuple(labels.loc[well, ["curves", "zone"]]), None, None, ())
                 for well in training]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = [table for table in pool.map(process, tasks) if table is not None]
        records = np.concatenate(rows)
        model = HistGradientBoostingRegressor(max_iter=110, max_leaf_nodes=15, learning_rate=.075,
                                              min_samples_leaf=35, l2_regularization=3, random_state=51)
        model.fit(records[:, :-1], records[:, -1])
        joblib.dump((model, training), args.model)
        print(f"Fitted on {len(training)} wells, {len(records)} candidate segments", flush=True)
    else:
        predictor, training = joblib.load(args.model)
        if args.mode == "validation":
            wells = [well for well in wells if well not in training]
        if args.wells_file:
            assigned = set(args.wells_file.read_text(encoding="utf-8").split())
            wells = [well for well in wells if well in assigned]
        wells = wells[args.shard::args.shards]
        if args.resume:
            wells = [well for well in wells if any(not (args.predictions / name / f"{well}.gz").exists()
                                                 for name in args.variants)]
        tasks = [(well, args.predictions, None, args.predictions, predictor, args.variants) for well in wells]
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for count, _ in enumerate(pool.map(process, tasks), 1):
                if count % 20 == 0 or count == len(wells):
                    print(f"Selected curves in {count}/{len(wells)} wells", flush=True)


if __name__ == "__main__":
    main()
