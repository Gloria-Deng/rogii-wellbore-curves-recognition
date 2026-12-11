"""Self-contained run-length / embedding disjoint-set curve decoder and Eulerian tracer."""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree


def _extract_runs(mask_row: np.ndarray, row_idx: int) -> list[tuple[int, float, int]]:
    """Extract horizontal contiguous runs as (row, mean_x, x_center_int)."""
    cols = np.flatnonzero(mask_row)
    if len(cols) == 0:
        return []
    breaks = np.flatnonzero(np.diff(cols) > 1)
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks, len(cols) - 1]
    out = []
    for s, e in zip(starts, ends):
        xm = 0.5 * (cols[s] + cols[e])
        out.append((row_idx, float(xm), int(round(xm))))
    return out


class _DisjointSet:
    def __init__(self, n: int):
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> int:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return ra
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]
        return ra


def decode_curves(
    prob: np.ndarray,
    emb: np.ndarray,
    *,
    thr: int = 90,
    near_r: float = 200.0,
    gap_max: float = 600.0,
    emb_t: float = 1.2,
    absorb: int = 0,
    min_track: int = 100,
    max_curves: int = 300,
) -> list[list[list[float]]]:
    """Decode per-well pixel probability & embedding maps into polyline curves.

    Uses horizontal run-length centroids linked via spatial proximity and pixel
    embedding affinity, parameterized cleanly by (thr, near_r, gap_max, emb_t, absorb).
    """
    h, w = prob.shape[:2]
    nodes: list[tuple[int, float]] = []
    node_emb: list[np.ndarray] = []
    row_nodes: dict[int, list[int]] = {}

    # Sample row centroids from probability >= thr
    for y in range(h):
        runs = _extract_runs(prob[y] >= thr, y)
        if not runs:
            continue
        ids = []
        for _, xm, xi in runs:
            idx = len(nodes)
            nodes.append((y, xm))
            xi_c = min(max(xi, 0), w - 1)
            vec = emb[:, y, xi_c] if emb.ndim == 3 and emb.shape[0] < emb.shape[1] else emb[y, xi_c]
            node_emb.append(np.asarray(vec, dtype=np.float32))
            ids.append(idx)
        row_nodes[y] = ids

    n = len(nodes)
    if n < 2:
        return []

    coords = np.array(nodes, dtype=np.float32)  # (N, 2) -> (y, x)
    embs = np.stack(node_emb, axis=0)
    dsu = _DisjointSet(n)

    # Adjacent row linkage first
    ys_sorted = sorted(row_nodes.keys())
    for k in range(len(ys_sorted) - 1):
        y0, y1 = ys_sorted[k], ys_sorted[k + 1]
        if y1 - y0 > 3:
            continue
        for i in row_nodes[y0]:
            for j in row_nodes[y1]:
                if abs(coords[i, 1] - coords[j, 1]) <= 6.0 + 0.25 * (y1 - y0):
                    if float(np.linalg.norm(embs[i] - embs[j])) <= emb_t:
                        dsu.union(i, j)

    # Fragment endpoints / gap bridge linkage within (gap_max, near_r)
    pts_scaled = np.column_stack([coords[:, 0] / max(gap_max, 1.0), coords[:, 1] / max(near_r, 1.0)])
    tree = cKDTree(pts_scaled)
    for i, j in tree.query_pairs(1.0, output_type="ndarray"):
        if float(np.linalg.norm(embs[i] - embs[j])) <= emb_t:
            dsu.union(int(i), int(j))

    groups: dict[int, list[int]] = {}
    for i in range(n):
        r = dsu.find(i)
        groups.setdefault(r, []).append(i)

    # Optional small fragment absorption
    if absorb > 0 and len(groups) > 1:
        large_roots = [r for r, mem in groups.items() if len(mem) >= absorb]
        small_roots = [r for r, mem in groups.items() if len(mem) < absorb]
        if large_roots and small_roots:
            large_pts = []
            large_owner = []
            for r in large_roots:
                for idx in groups[r]:
                    large_pts.append(coords[idx])
                    large_owner.append(r)
            ltree = cKDTree(np.array(large_pts))
            for r in small_roots:
                rep = groups[r][len(groups[r]) // 2]
                dist, pos = ltree.query(coords[rep])
                if dist <= max(near_r, gap_max):
                    target = large_owner[int(pos)]
                    groups[target].extend(groups.pop(r))

    curves = []
    for mem in groups.values():
        if len(mem) < min_track:
            continue
        mem.sort(key=lambda idx: (coords[idx, 0], coords[idx, 1]))
        curves.append([[float(coords[idx, 1]), float(coords[idx, 0])] for idx in mem])

    curves.sort(key=len, reverse=True)
    return curves[:max_curves]
