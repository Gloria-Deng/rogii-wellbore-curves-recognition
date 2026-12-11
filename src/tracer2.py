"""Row-run tracker: follow per-row ink runs with slope continuation, so a crossing splits
the two curves instead of merging them into one group."""

import numpy as np
from scipy.spatial import cKDTree


def row_runs(prob, thr):
    """Centre of every contiguous run of pixels with prob >= thr, one tuple per row."""
    height, width = prob.shape
    out = []
    for y in range(height):
        mask = prob[y] >= thr
        if not mask.any():
            out.append(())
            continue
        delta = np.diff(mask.astype(np.int8))
        starts = list(np.flatnonzero(delta == 1) + 1)
        ends = list(np.flatnonzero(delta == -1) + 1)
        if mask[0]:
            starts.insert(0, 0)
        if mask[-1]:
            ends.append(width)
        out.append(tuple((a + b - 1) * 0.5 for a, b in zip(starts, ends)))
    return out


def follow(cands, gap_max, gate0, min_len, min_pts):
    tracks, done = [], []
    for y, row in enumerate(cands):
        alive = []
        for t in tracks:
            (done if y - t[1] > gap_max else alive).append(t)
        tracks = alive
        pairs = []
        for ti, t in enumerate(tracks):
            step = y - t[1]
            gate = gate0 + 1.4 * abs(t[2]) * step + 1.1 * (step - 1)
            pred = t[0] + t[2] * step
            for ci, cx in enumerate(row):
                distance = abs(cx - pred)
                if distance <= gate:
                    pairs.append((distance, ti, ci))
        pairs.sort()
        taken, used = set(), set()
        for _, ti, ci in pairs:
            if ti in taken or ci in used:
                continue
            taken.add(ti)
            used.add(ci)
            t = tracks[ti]
            step = y - t[1]
            slope = (row[ci] - t[0]) / max(step, 1)
            t[2] = 0.6 * t[2] + 0.4 * float(np.clip(slope, -3, 3))
            t[0] = row[ci]
            t[1] = y
            t[3].append((row[ci], y))
        for ci, cx in enumerate(row):
            if ci not in used:
                tracks.append([cx, y, 0.0, [(cx, y)]])
    done.extend(tracks)
    out = []
    for t in done:
        pts = t[3]
        if len(pts) < min_pts or pts[-1][1] - pts[0][1] < min_len:
            continue
        seq, prev = [], None
        for x, y in pts:
            if prev is not None and y - prev > 1:
                seq.append(None)
            seq.append([float(x), float(y)])
            prev = y
        out.append((len(pts), seq))
    return out


def trace_tracks(prob, thr=128, gap_max=14, gate0=2.5, min_len=60, min_pts=3,
                 max_curves=300, dedupe_r=2.5, dedupe_frac=0.7, max_points=900000, **_):
    tracks = follow(row_runs(prob, thr), gap_max, gate0, min_len, min_pts)
    tracks.sort(key=lambda item: -item[0])
    kept, budget, pool, tree = [], 0, [], None
    for length, seq in tracks:
        if len(kept) >= max_curves:
            break
        points = np.asarray([p for p in seq if p is not None], dtype=float)
        if len(points) > max_points:
            continue
        if tree is not None:
            distance = tree.query(points, distance_upper_bound=dedupe_r)[0]
            if np.mean(np.isfinite(distance)) > dedupe_frac:
                continue
        kept.append(seq)
        budget += len(points)
        if budget > max_points:
            break
        pool.append(points)
        if len(pool) >= 25:
            tree = cKDTree(np.concatenate(pool))
            pool = [np.concatenate(pool)]
    return kept
