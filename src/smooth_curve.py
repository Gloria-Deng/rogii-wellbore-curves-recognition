"""Median-filter lateral jumps out of traced curves (keeps the shape, removes grid hops)."""
import gzip, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.environ.get("ROGII_ROOT", ".")
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'data'))
import metric  # noqa: E402


def smooth(curve, w):
    pts = [p for p in curve if p is not None]
    if len(pts) < 3 * w:
        return curve
    a = np.asarray(pts, float)
    o = np.argsort(a[:, 1], kind='stable')
    a = a[o]
    y = a[:, 1]; x = a[:, 0]
    if w < 3:
        return curve
    pad = w // 2
    xp = np.pad(x, pad, mode='edge')
    win = np.lib.stride_tricks.sliding_window_view(xp, w)
    med = np.median(win, axis=1)
    a2 = np.stack([med, y], 1)
    return [[round(px, 1), round(py, 1)] for px, py in a2]


def main():
    src, dst = sys.argv[1], sys.argv[2]
    w = int(sys.argv[3])
    limit = int(sys.argv[4]) if len(sys.argv) > 4 else 12
    wells = [f[:-3] for f in sorted(os.listdir(src)) if f.endswith('.gz')][:limit]
    os.makedirs(dst, exist_ok=True)
    labs = pd.read_csv(os.path.join(ROOT, 'data', 'train_curves_b12.csv'), dtype={'id': str}).set_index('id')
    rows = []
    for well in wells:
        with gzip.open(os.path.join(src, well + '.gz'), 'rt') as fh:
            c = json.load(fh)
        m = [smooth(x, w) for x in c]
        with gzip.open(os.path.join(dst, well + '.gz'), 'wt', compresslevel=3) as fh:
            json.dump(m, fh, separators=(',', ':'))
        sol = labs.loc[[well]].reset_index()
        a = metric.score_per_well(sol, pd.DataFrame([{'id': well, 'curves': c}]), 'id', details=True, n_jobs=1)[well]
        b = metric.score_per_well(sol, pd.DataFrame([{'id': well, 'curves': m}]), 'id', details=True, n_jobs=1)[well]
        rows.append((well, a[0] if a else 0, b[0] if b else 0))
        print('%s %.3f -> %.3f' % rows[-1], flush=True)
    d = pd.DataFrame(rows, columns=['w', 'a', 'b'])
    print('MEAN %.4f -> %.4f' % (d.a.mean(), d.b.mean()))


if __name__ == '__main__':
    main()
