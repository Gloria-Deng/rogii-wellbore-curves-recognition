<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# ROGII 2 — Wellbore Curve Tracing (`H20` Final Solution)

This repository contains **only our final selected `H20` solution** (`wide+votes+multi+edge`, Kaggle submission ID `60151445`) for [**ROGII 2 - Wellbore Curve Tracing**](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing).

- **Private Score**: **`0.8634`**
- **Public Score**: **`0.8555`**
- **Final Standing**: **Rank `#172 / 725`** (Top **23.7%**, 36 total submissions)

Predictions are evaluated with **Curve-PQ** over non-overlapping **1,600-pixel depth windows** (at most **300 curves per well**, max **2 × 10⁶ px** arc length per curve):

$$\text{Curve-PQ} = \frac{\sum F}{P + 0.5 \cdot \text{missed} + 0.5 \cdot \text{spurious}}$$

Well scores are averaged across non-empty ground-truth windows, and the final competition score is the mean across wells.

---

## Core Idea Behind `H20`

`H20` starts from upstream curve predictions (based on [MatveyVarfolomeev's Apache-2.0 Risk-Aware Curve Editing](https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing) and refined through stage-D geometry preprocessing), and targets **three orthogonal failure modes** of wellbore polyline extraction without touching raw raster inference or risking destructive merges:

1. **Fragmented curve identities inside a 1,600-px window (`wide`)**: One continuous curve broken by a crossing or fade-out creates both a `missed` penalty (shorter F-score) and a `spurious` penalty (extra fragment). `H20` joins complementary fragments **only** when they do not collide in any other window and both ends exceed a minimum depth span (`>= 48` rows).
2. **Missing tracks in dense depth windows (`votes`)**: When a window contains fewer long curves than its neighboring windows, an independent auxiliary model (`59940903`, from our standalone `m5a`/`mp300` pipeline) can recover genuinely missing parallel tracks—strictly gated by depth-grid coverage, novelty distance, and count deficit.
3. **Opposite geometric biases between sampled and dense strokes (`multi` + `edge`)**:
   - **Regularly sampled curves (`step = 2` or `4` rows)** slightly under-shoot sharp bends due to discrete sampling, so `multi` restores curvature with a positive, bounded 1-step + 2-step discrete Laplacian.
   - **Dense repeated-depth strokes** contain paired left/right edge vertices on the same row that over-widen the stroke envelope, so `edge` pulls paired endpoints slightly **inward** toward the centerline while preserving depth `y`.

```text
Upstream Predictions (59986757)                     Auxiliary Model (59940903)
  │                                                   │
  ▼                                                   ▼
Base Stage-D Preprocessing (geometry.py + methods.py)  +0.5 px vertical shift
  gaps('initial' -> 'dense') -> adjust('wide')        recovery.suggest()
  -> apply('tiny+same+long+mix')                      -> filter (rank<2, deficit>rank, nov>0.4, span>=250)
  │                                                   -> identical Stage-D preprocessing
  └──────────────────────────┬────────────────────────┘
                             ▼
                  H20 Policy: wide+votes+multi+edge (h20_pipeline.py / optimize.py)
                    [1] wide  : separation.connect(curves, 'wide')
                    [2] votes : recovery.supplement(curves, hints, 'votes')
                    [3] multi : optimize.detail(seg, 'multi')
                    [4] edge  : separation.reshape(seg, 'edge')
                             │
                             ▼
                 Official Parser Check (metric._parse_curves)
                             │
                             ▼
               Submission 60151445 -> Private 0.8634 / Public 0.8555
```

---

## Detailed Code Implementation

### 0. Base Stage-D Preprocessing ([`src/geometry.py`](src/geometry.py), [`src/methods.py`](src/methods.py))

Before `H20` runs, both the primary predictions and any recovered auxiliary fragments pass through the same geometry normalization (`preprocess_base_d()` in [`src/h20_pipeline.py`](src/h20_pipeline.py)) so their stroke profiles match:

- **`gaps(parts, 'initial')` & `gaps(parts, 'dense')`** ([`src/geometry.py`](src/geometry.py)): Connects same-window segments (`0 < dy <= 90`, `|dx| <= 12 + 3 * dy`) when **both** endpoints contain repeated-depth samples (`np.any(np.diff(y) == 0)`).
- **`adjust(a, 'wide')`** ([`src/geometry.py`](src/geometry.py)): For three consecutive points spanning `0 <= y_{i+1} - y_{i-1} <= 2` that form a lateral zig-zag (`d_1 * d_2 > 0`, where `d_1 = x_i - x_{i-1}` and `d_2 = x_i - x_{i+1}`), pulls the interior vertex inward:
  $$\Delta x_i = -\operatorname{sign}(d_1) \cdot \operatorname{clip}\bigl((\min(|d_1|, |d_2|) - 5) \cdot 0.32,\; 0,\; 2\bigr)$$
- **`apply(curves, 'tiny+same+long+mix')`** ([`src/methods.py`](src/methods.py)):
  - `tiny`, `same`, `long`: Closes micro-gaps (`0 < dy <= 48`, `|dx| <= 14 + 5 * dy`), slight back-steps (`-2 <= dy <= 0`, `|dx| < 25`), and longer dense-to-dense gaps (`0 < dy <= 300`, `|dx| <= 36 + 0.25 * dy`).
  - `mix`: Blends three normal-direction refinement estimators on repeated-depth strokes:
    $$z_{\text{mix}} = 0.45 \cdot \text{perp} + 0.35 \cdot \text{multiscale} + 0.20 \cdot \text{across}$$
    where `perp` shifts zig-zag vertices inward along the 9-row smoothed normal, `multiscale` pulls paired same-depth endpoints inward weighted by 3-row vs. 9-row tangent coherence, and `across` applies a pure lateral inward pull bounded to `3 px`. Depth `y` is clipped strictly inside its original 1,600-px window `[low, low + 1599.999]`.

---

### 1. Stage 1 — Complementary Fragment Joining (`wide`, [`src/separation.py`](src/separation.py))

`partition(curves)` splits every polyline segment by window index `t = floor(y / 1600)` while preserving its curve identity `i`. For each window `t`, `connect(curves, 'wide')` evaluates ordered candidate pairs `(i, j)` with window spans `[x, y]` and `[l, r]`:

- **Endpoint & span gates**:
  - Segment `i` does not already reach the bottom boundary (`y < 1600 * t + 1590`).
  - Vertical gap satisfies `-2 <= l - y <= 560` (allowing up to 2 px overlap).
  - Combined span `r - x >= 320` rows.
  - **Short-stub guard**: `min(y - x, r - l) >= 48` rows (filtering short stubs eliminated 5,400 noisy cross-window fragments out of 5,446 initial candidates on the test set).
  - Lateral proximity: `|x_end(i) - x_start(j)| < 38 + 0.5 * max(l - y, 0)`.
- **Greedy conflict-free union-find**:
  - Candidates are sorted by `dx + 0.2 * gap`.
  - Two curve roots `a = root(i)` and `b = root(j)` are merged **only if** neither endpoint is already reused (`('e', i)` and `('s', j)`) **and** they do not coexist in any other window:
    $$\text{windows}(a) \cap \text{windows}(b) = \{t\}$$
- **Effect on 1,000 test wells**: **51** validated merges across **46** wells.

---

### 2. Stage 2 — Cross-Model Independent Track Recovery (`votes`, [`src/recovery.py`](src/recovery.py))

Both the primary prediction (`main`) and the auxiliary prediction (`second`, vertically shifted by `+0.5 px`) are rasterized onto a **400-bin depth profile per 1,600-px window** (`bin = floor((y - 1600 * t) / 4)`), taking the mean `x` per bin (`NaN` where unobserved).

1. **Candidate extraction (`suggest(main, second)`)**:
   - Estimates the expected track count `target` as the median count of long tracks (`> 165` valid bins) across neighboring windows `[t-2, t-1, t+1, t+2]`.
   - Processes only **dense windows** where `max(target, n_main_long, n_aux_long) >= 5`.
   - Defines `deficit = target - n_main_long` and `lead = n_aux_long - n_main_long`.
   - Accepts an auxiliary track `j` (`m[j] >= 220` valid bins) only if:
     - **Low coincidence** with every existing long main track (`n >= 90`): fraction of overlapping bins with `|x - v| <= 9 px` is `<= 0.55`.
     - **Novelty**: at least `30%` of valid bins are `> 12 px` away from *all* main tracks.
     - **Self-deduplication**: does not match (`|v - w| < 10 px`) more than `60%` of an earlier accepted auxiliary track in the same window.
   - Ranks proposals by `(adjacent_window_end_matches, novelty, span, j)`.
2. **Preprocessing alignment (`prepare_aux_hints()` in [`src/h20_pipeline.py`](src/h20_pipeline.py))**:
   - Keeps only proposals with `rank < 2`, `rank < deficit`, `novelty > 0.4`, and `span >= 250`, then applies the exact same Stage-D preprocessing (`gaps` → `wide` → `tiny+same+long+mix`).
3. **Final strict voting gate (`supplement(curves, hints, 'votes')`)**:
   - Requires **both** the neighboring-window count deficit and the auxiliary model's track surplus to agree:
     $$\text{rank} < \min(\text{deficit},\; \text{lead}), \quad \text{rank} < 2, \quad \text{novelty} > 0.55, \quad \text{span} \ge 310$$
   - Notice the **blank-gap preservation**: recovered parts are appended as separate segments sorted by `y` so null gaps are never bridged synthetically.
- **Effect on 1,000 test wells**: **236** tracks recovered from 4,176 raw proposals across **106** wells.

---

### 3. Stage 3 — Multiscale Sampled-Extrema Restoration (`multi`, [`src/optimize.py`](src/optimize.py))

Applied strictly to regularly sampled segments (`len(a) >= 8`) where more than `80%` of consecutive depth steps equal `step = 4` (or `step = 2`). For every valid interior point `i` where `dy_{i-1} = dy_i = step`:

$$x_i' = x_i + \operatorname{clip}\!\Bigl(0.09\,\underbrace{(2x_i - x_{i-1} - x_{i+1})}_{\text{1-step curvature}} + 0.03\,\underbrace{(2x_i - x_{i-2} - x_{i+2})}_{\text{2-step curvature}},\; -1.65,\; +1.65\Bigr)$$

(The 2-step term applies to `i ∈ [2, n - 3]`.) Because the sign is **positive**, local peaks and troughs slightly push outward—counteracting corner-rounding introduced by coarse 2-px or 4-px vertical sampling—while `y` coordinates remain untouched and outputs are rounded to `0.001 px`.

---

### 4. Stage 4 — Dense Paired-Edge Correction (`edge`, [`src/separation.py`](src/separation.py))

Applied only to dense strokes where repeated-depth rows exist (`len(unique_y_runs) <= 0.98 * len(a)`). For each run `[u, v]` at depth `floor(y)`:

- Computes the smoothed local double-sampling frequency `freq = uniform_filter1d(u != v, size=25)`.
- Marks rows active when `u != v` **and** `freq > 0.24`.
- Measures lateral width `width = |x_v - x_u| / hypot(1, k)` using the 5-row smoothed tangent slope `k`.
- Pulls both endpoints **inward** horizontally (`dy = 0`) by:
  $$\Delta x = \operatorname{clip}\bigl((\text{width} - 5) \cdot 0.22,\; 0,\; 1.2\bigr)$$
  i.e., `x_u += s * Δx` and `x_v -= s * Δx` where `s = sign(x_v - x_u)`.

- **Combined effect of Stages 3 + 4 on 1,000 test wells**: **52,723,643** vertices adjusted out of **247,416,083** total vertices.

---

## Validation & Ablation Summary

On the 24 full holdout wells (evaluated across 4 proxy prediction configurations, baseline `D = 0.855798`):

| Comparison | 24 Full Holdout Wells | 95% Bootstrap CI (10,000 resamples) | 10 Dense Holdout Wells |
|---|---:|---:|---:|
| **`H20` vs `D` (full pipeline)** | **`+0.001232`** (`0.857030`) | `[+0.000369, +0.002392]` | **`+0.002689`** (9 / 1 W/L) |
| Localization only (`multi + edge` vs `D`) | `+0.000271` | `[+0.000088, +0.000508]` | `+0.000382` |
| Fragment joining (`H20` vs `H20_no_join`) | **`+0.000947`** | `[+0.000156, +0.002027]` | **`+0.002272`** |
| Cross-model recovery (`H20` vs `H20_no_add`) | `+0.000015` | `[-0.000124, +0.000135]` | `+0.000035` |

- Across **40 fresh local-window wells** (disjoint from the original 94 wells), `H20` improved **`+0.005976`** (33 / 7 W/L; dense subset 14 wells: **`+0.003203`**).
- **Remaining headroom decomposition** on the 10 dense holdout wells (`H20 = 0.740991`):
  - Perfect localization on current pairs → `0.784371` (`+0.043380`).
  - Optimal re-matching with fixed window counts → `0.816330` (`+0.031959`).
  - Unrecoverable count mismatch (`2 * min(G, P) / (G + P)`) → `0.183670`.

---

## Repository Structure

```text
rogii-wellbore-curves-recognition/
├── src/
│   ├── h20_pipeline.py    # End-to-end H20 runner (preprocess_base_d, prepare_aux_hints, run_h20)
│   ├── policies.py        # Final policy definition: H = 'wide+votes+multi+edge'
│   ├── optimize.py        # Multiscale sampled-extrema refinement ('multi') & revise() orchestrator
│   ├── separation.py      # Window partitioning, fragment joining ('wide') & dense-edge pull ('edge')
│   ├── recovery.py        # Cross-model depth-profile proposal & voting gate ('votes')
│   ├── geometry.py        # Base preprocessing: dense/initial gap bridging & 'wide' turn correction
│   ├── methods.py         # Base stage-D geometry ensemble ('tiny+same+long+mix')
│   └── metric.py          # Official 1,600-px Curve-PQ evaluator & polyline parser
├── tests/
│   └── test_h20.py        # Unit tests covering every H20 stage + official parser round-trip
├── README.md              # English documentation (primary)
├── README_zh.md           # Chinese documentation
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt

# Run all H20 unit tests
python -m unittest discover -s tests -p "test_*.py" -v
```

```python
import sys
sys.path.insert(0, "src")

from h20_pipeline import run_h20

# base_curves: list[list[np.ndarray]] of (N, 2) [x, y] stage-D segments for one well
# aux_curves:  optional raw curves from an independent model for missing-track recovery
curves_h20, (merges, added_tracks, modified_vertices) = run_h20(
    base_curves,
    aux_curves=aux_curves,
)
```

---

## Attribution

The upstream inference and training baseline (`59986757`, prior to `H20` geometry refinement) builds on the Apache-2.0 public solution published by [MatveyVarfolomeev](https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing). The auxiliary recovery source (`59940903`) comes from our independent ResNet34-UNet embedding model inspired by [Simon Makumi](https://www.kaggle.com/code/mufasasimon/rogii-u-net-pixel-embeddings-lb-0-5999) and [Aeterna Research (`1f4aa49`)](https://github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition/tree/1f4aa49).
