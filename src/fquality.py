"""Quality of the matched pairs: how much of the loss is low F rather than missing curves."""
import gzip, json, os, sys
import numpy as np
import pandas as pd

ROOT = os.path.expanduser('~/rogii-curves-20261203')
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'data'))
import metric  # noqa: E402
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

TAU = metric.TAU


def f_matrix(G, P):
    n_g, n_p = len(G), len(P)
    tg = cKDTree(np.concatenate([c.pts for c in G]))
    tp = cKDTree(np.concatenate([c.pts for c in P]))
    gl = np.array([len(c.pts) for c in G]); pl = np.array([len(c.pts) for c in P])
    g_of = np.repeat(np.arange(n_g), gl); p_of = np.repeat(np.arange(n_p), pl)
    m = tp.sparse_distance_matrix(tg, TAU + 1e-9, output_type='ndarray')
    i, j = m['i'], m['j']
    u = np.unique(i * n_g + g_of[j])
    prec = np.bincount(p_of[u // n_g] * n_g + u % n_g, minlength=n_p * n_g).reshape(n_p, n_g) / pl[:, None]
    u = np.unique(j * n_p + p_of[i])
    rec = np.bincount(g_of[u // n_p] * n_p + u % n_p, minlength=n_p * n_g).reshape(n_g, n_p).T / gl[None, :]
    tot = prec + rec
    F = np.where(tot > 0, 2 * prec * rec / np.where(tot > 0, tot, 1.0), 0.0)
    F[F < metric.PAIR_F_MIN] = 0.0
    return F, prec, rec


def main():
    pred = sys.argv[1]
    wells = [f[:-3] for f in sorted(os.listdir(pred)) if f.endswith('.gz')]
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 12
    labs = pd.read_csv(os.path.join(ROOT, 'data', 'train_curves_b12.csv'), dtype={'id': str}).set_index('id')
    rows = []
    for w in wells[:limit]:
        with gzip.open(os.path.join(pred, w + '.gz'), 'rt') as fh:
            pred_cell = metric._parse_curves(json.load(fh), metric.ParticipantVisibleError, 'p')
        gt_cell = metric._parse_curves(labs.loc[w, 'curves'], metric.ParticipantVisibleError, 'gt')
        zone = metric._parse_zone(labs.loc[w, 'zone'])
        G = [c for c in (metric._prepare(a, zone) for a in gt_cell) if c is not None]
        P = [c for c in (metric._prepare(a, zone) for a in pred_cell) if c is not None]
        if not G or not P:
            continue
        F, prec, rec = f_matrix(G, P)
        r, c = linear_sum_assignment(-F)
        ok = F[r, c] >= 0.5
        fv = F[r, c][ok]
        pv = prec[r, c][ok]
        rv = rec[r, c][ok]
        n_g, n_p = len(G), len(P)
        pairs = int(ok.sum())
        val = fv.sum() / (pairs + 0.5 * (n_g - pairs) + 0.5 * (n_p - pairs)) if pairs else 0.0
        rows.append((w, val, pairs, n_g, n_p, fv.mean() if pairs else 0,
                     (fv < 0.7).sum(), pv.mean() if pairs else 0, rv.mean() if pairs else 0))
        print('%s S %.3f pairs %d/%d/%d F %.3f low %d P %.3f R %.3f' % rows[-1], flush=True)
    d = pd.DataFrame(rows, columns=['w', 'S', 'pairs', 'ng', 'np', 'F', 'low', 'P', 'R'])
    print('MEAN S %.4f pairs %.2f ng %.2f np %.2f  F %.3f  lowF %d  P %.3f R %.3f' % (
        d.S.mean(), d.pairs.mean(), d.ng.mean(), d.np.mean(), d.F.mean(), d.low.sum(), d.P.mean(), d.R.mean()))


if __name__ == '__main__':
    main()
