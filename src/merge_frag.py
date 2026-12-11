"""Bridge depth gaps between predicted fragments that continue the same curve."""
import gzip, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.expanduser('~/rogii-curves-20261203')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'data'))
import metric  # noqa: E402


def ends(curve):
    """(y_first, x_first, y_last, x_last) over all parts, plus point list."""
    pts = [p for p in curve if p is not None]
    if not pts:
        return None
    a = np.asarray(pts, float)
    i0 = int(np.argmin(a[:, 1])); i1 = int(np.argmax(a[:, 1]))
    return a[i0, 1], a[i0, 0], a[i1, 1], a[i1, 0], a


def merge(curves, gap=60.0, dx=4.0, max_rounds=6):
    items = []
    for c in curves:
        e = ends(c)
        if e is None:
            continue
        items.append(list(e[:4]) + [list(map(list, e[4]))])
    for _ in range(max_rounds):
        items.sort(key=lambda t: t[0])
        used = [False] * len(items)
        out = []
        merged_any = False
        for i, it in enumerate(items):
            if used[i]:
                continue
            cy0, cx0, cy1, cx1, pts = it
            best, bestd = -1, 1e9
            for j, ot in enumerate(items):
                if used[j] or j == i:
                    continue
                oy0, ox0, oy1, ox1, opts = ot
                if oy0 < cy1 - gap:
                    continue
                d = (oy0 - cy1) if oy1 >= cy0 else 1e9
                if 0 <= d <= gap and abs(ox0 - cx1) <= dx:
                    if d < bestd:
                        best, bestd = j, d
            if best >= 0:
                ot = items[best]
                pts = pts + ot[4]
                used[best] = True
                cy1, cx1 = ot[2], ot[3]
                merged_any = True
            used[i] = True
            out.append([cy0, cx0, cy1, cx1, pts])
        items = out
        if not merged_any:
            break
    res = []
    for it in items:
        poly = []
        for k, p in enumerate(it[4]):
            if k:
                poly.append(None)
            poly.append(p)
        res.append(poly)
    return res


def score_dir(pred, wells, labs):
    rows = []
    for w in wells:
        with gzip.open(os.path.join(pred, w + '.gz'), 'rt') as fh:
            c = json.load(fh)
        sol = labs.loc[[w]].reset_index()
        v = metric.score_per_well(sol, pd.DataFrame([{'id': w, 'curves': c}]), 'id', details=True, n_jobs=1)[w]
        rows.append((w, v[0] if v else 0.0, len(c)))
    return pd.DataFrame(rows, columns=['w', 's', 'n'])


def main():
    src, dst = sys.argv[1], sys.argv[2]
    wells = [f[:-3] for f in sorted(os.listdir(src)) if f.endswith('.gz')][:int(sys.argv[3])]
    os.makedirs(dst, exist_ok=True)
    labs = pd.read_csv(os.path.join(ROOT, 'data', 'train_curves_b12.csv'), dtype={'id': str}).set_index('id')
    for w in wells:
        with gzip.open(os.path.join(src, w + '.gz'), 'rt') as fh:
            c = json.load(fh)
        m = merge(c)
        with gzip.open(os.path.join(dst, w + '.gz'), 'wt', compresslevel=3) as fh:
            json.dump(m, fh, separators=(',', ':'))
        print('%s %d -> %d' % (w, len(c), len(m)), flush=True)
    a = score_dir(src, wells, labs)
    b = score_dir(dst, wells, labs)
    j = a.merge(b, on='w', suffixes=('_a', '_b'))
    print('MEAN base %.4f merged %.4f  curves %.1f -> %.1f' % (
        j.s_a.mean(), j.s_b.mean(), j.n_a.mean(), j.n_b.mean()))
    print(j.sort_values('s_b').head(3).to_string())


if __name__ == '__main__':
    main()
