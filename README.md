<p align="right">
  <a href="README_zh.md">
    <img src="https://img.shields.io/badge/Language-%E4%B8%AD%E6%96%87-blue?style=for-the-badge" alt="Switch to Chinese">
  </a>
</p>

# ROGII 2 — Wellbore Curve Tracing & Geometry Optimization

Instance segmentation, curve tracking, and geometry post-processing repository for the Kaggle [**ROGII 2 - Wellbore Curve Tracing**](https://www.kaggle.com/competitions/rogii-2-wellbore-curve-tracing) competition. Given scanned wellbore log images, the goal is to recover individual continuous polylines in original pixel coordinates.

Predictions are evaluated with **Curve-PQ** over non-overlapping **1,600-pixel depth windows** (max **300 curves per well**, max **2 × 10⁶ px** arc length per curve):

$$\text{Curve-PQ} = \frac{\sum F}{P + 0.5 \cdot \text{missed} + 0.5 \cdot \text{spurious}}$$

Well scores are averaged over non-empty ground-truth windows, and the competition score is the mean across wells.

---

## Final Standing & Highlighted Submissions

- **Final Private Leaderboard**: **Rank #172 / 725** (Top **23.7%**, `-17` vs. Public `#155`, 36 total submissions)
- **Best Selected Submission (`H20`, ID `60151445`)**: **Private `0.8634` / Public `0.8555`**
- **Conservative Selected Alternative (`F20`, ID `60151357`)**: **Private `0.8632` / Public `0.8553`**
- **End-to-End Progression**: Public `0.7422` → **`0.8555`** (**`+0.1133`**) | Private `0.7634` → **`0.8634`** (**`+0.1000`**)

![Final Kaggle Private Leaderboard Rank #172 / 725](assets/final_leaderboard.png)

![Final Selected Submissions on Kaggle](assets/final_submissions.jpg)

> Note: Public LB used 30% of test wells; Final Private LB used the remaining 70% (finalized December 21, 2026). Both **H20** and **F20** were selected prior to Private LB reveal based on held-out multi-well validation and cross-configuration stability (`results/dec20_selection.txt`).

---

## Complete Milestone Progression

| Stage | Submission ID | Configuration / Method | Public LB | Private LB | Note |
|---|---|---|---:|---:|---|
| **Final Best (Selected ✓)** | `60151445` | **`H20`**: complementary fragments + independent recovery + multiscale turns | **0.8555** | **0.8634** | **Best Private & Public** |
| Dec 20 — E20 | `60151418` | `E20`: depth counts + independent recovery + slope-adjusted curvature | 0.8555 | 0.8633 | Tied Public |
| Dec 20 — I20 | `60151362` | `I20`: unambiguous 1-to-1 Hungarian relinking + independent recovery | 0.8555 | 0.8633 | Tied Public |
| Dec 20 — G20 | `60151253` | `G20`: retain all identities + sampled-extrema refinement only | 0.8555 | 0.8633 | Geometry-only ablation |
| **Dec 20 — F20 (Selected ✓)** | `60151357` | **`F20`**: conservative fragment association + bounded turns (no add) | 0.8553 | 0.8632 | 10/10 dense holdout improved |
| Dec 19 — B | `60109396` | Short interruptions + tangent-guided depth shift | 0.8555 | 0.8633 | 2nd pass |
| Dec 19 — C | `60109442` | Paired edges in slope-adjusted coordinates | 0.8553 | 0.8633 | 2nd pass |
| Dec 19 — A | `60109349` | Agreement of two local normal estimates | 0.8552 | 0.8631 | 2nd pass |
| Dec 19 — D | `60109419` | Local geometry ensemble (`0.45/0.35/0.20`) + dense continuity | 0.8551 | 0.8630 | Base for Dec 20 |
| Dec 19 — 1st Pass | `60108033` | Dense stroke same-window gaps + bounded width correction | 0.8550 | 0.8630 | +0.0003 vs `59986757` |
| Dec 17 — Pair-Swap | `59986757` | Open pair-swap cuts `0.02/0.60/0.22` | 0.8547 | 0.8626 | Base for Dec 19 |
| Dec 16 — Upstream Replay | `59950189` | Replay of [MatveyVarfolomeev Risk-Aware Curve Editing](https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing) | 0.8545 | 0.8623 | Full 1,000-well baseline |
| Dec 16 — Multiplicity | `59947895` | `mp300` + RGB multiplicity copies | 0.7532 | 0.7836 | Own model family best |
| Dec 16 — ID Merge | `59940903` | `mp300` + endpoint ID merge (`GAP600`, `DX20`) | 0.7531 | 0.7810 | Used as recovery aux source |
| Dec 15 — Length Pruning | `59924008` | `m5a_ema` `NR200 / GAP600` + drop `<300` non-null pts | 0.7519 | 0.7802 | `170 / 10,432` short curves |
| Dec 09 — Decoder Tuning | `59611082` | `m5a_ema` + `NR200 / GAP600 / THR90 / ABSORB=0` | 0.7514 | 0.7804 | 48-well CV `0.75933` |
| Dec 08 — c1 Decoder | `59559795` | `m5a_ema` + `NR45 / GAP300 / THR90 / ABSORB=0` | 0.7416 | 0.7713 | 48-well CV `0.74947` |
| Dec 06 — Retrain | `59463101` | `m2` (b01–b09, 8 ep) + depth-aware selector (807 wells) | 0.7490 | 0.7623 | Early retrain |
| Dec 03 — First Submit | `59295373` | Depth-aware curve selection (`learned_recall`) | 0.7422 | 0.7634 | Initial valid pipeline |

> **Transparency & Attribution**: The `0.8545 → 0.8555` Public (`0.8623 → 0.8634` Private) phase builds on the Apache-2.0 public inference/training pipeline published by [MatveyVarfolomeev](https://www.kaggle.com/code/matveyvarfolomeev/rogii-curve-pq-risk-aware-curve-editing), paired with our independent `m5a`/`mp300` model output (`59940903`) as the cross-model recovery source. Earlier standalone models (`0.7422 → 0.7532`) build on ResNet34-UNet pixel embeddings inspired by [Simon Makumi](https://www.kaggle.com/code/mufasasimon/rogii-u-net-pixel-embeddings-lb-0-5999) and [Aeterna Research (`1f4aa49`)](https://github.com/Aeterna-Data-AI-ML-Research/ROGII-Wellbore-curves-recognition/tree/1f4aa49).

---

## Architecture Overview

```text
Stage 1: Standalone ResNet34-UNet & Embedding Decoder (src/*.py, Public 0.7422 -> 0.7532)
  ├── train4_k.py / train5_k.py       # 7-ch semantic + pull/push instance embedding DDP trainer (EMA)
  ├── embedding_decoder.py            # Probability-run + embedding-gated union-find (NR200/GAP600/ABSORB=0)
  ├── select_curves.py                # Depth-window curve quality regression selector
  └── metric.py / verify_sub.py       # Official 1,600-px Curve-PQ evaluator & archive validator

Stage 2: Dec 19 Stroke Geometry & Normal Ensembles (src/dec19/*.py, Public 0.8547 -> 0.8555)
  ├── geometry.py                     # Same-window dense-stroke gap bridging & bounded width correction (60108033)
  └── methods.py                      # Variants A (normal agreement), B (tangent depth), C (paired edges), D (0.45/0.35/0.20 mix)

Stage 3: Dec 20 Final H20 Pipeline (src/dec20/*.py, Private 0.8634 / Public 0.8555)
  ├── separation.py                   # Window partitioning, complementary fragment joining (span >= 48 rows) & reshaping
  ├── continuity.py                   # Count-constrained & unambiguous 1-to-1 Hungarian relinking (E20 / I20)
  ├── recovery.py                     # Cross-model missing-track supplementation (>=310/400 grid cells, >55% novel)
  └── optimize.py / policies.py       # Multiscale sampled-extrema turn refinement & policy runner (E/F/G/H/I)
```

---

## Key Technical Highlights & Verified Results

### 1. Dec 19 — Dense Stroke Geometry Refinement (`src/dec19/`)
Starting from `59986757` (Public `0.8547`, Private `0.8626`):
- **First pass (`60108033`, `dense+wide`)**:
  - Bridges same-window gaps (`0 < dy <= 90`, `|dx| <= 12 + 3*dy`) when **both** endpoints exhibit repeated-depth vertices (dense strokes).
  - Pulls turning interior vertices inward by `clip((min(|d1|, |d2|) - 5) * 0.32, 0, 2)` pixels while preserving depth coordinates.
  - Across **1,000 test wells**: **42,675** gaps bridged (930 wells), **68,457,078** vertices adjusted (999 wells), **246,527,709** total vertices.
  - **72-well proxy validation** (`results/dec19_statistics.txt`): **`+0.003364`** (`0.794461` → `0.797826`, 95% bootstrap CI `[+0.002389, +0.004476]`, **61 / 11** wins/losses; dense wells >5 curves/window: **28 / 0**, `+0.006305`).
- **Second pass (`A`, `B`, `C`, `D` in `src/dec19/methods.py`)**:
  - `D` blends `0.45 * perp + 0.35 * multiscale + 0.20 * across` with dense continuity, giving the strongest 24-well holdout gain (`+0.003198`, CI `[+0.001741, +0.004981]`, **21 / 3**, `19/24` improved across all 4 proxy configs; `results/dec19_four_stability.csv`).
  - `B` achieved the highest Public LB on Dec 19 (`0.8555`, Private `0.8633`), while `D` served as the clean baseline for Dec 20.

### 2. Dec 20 — Fragment Association, Independent Recovery & Multiscale Turns (`src/dec20/`)
Five variants (`E`, `F`, `G`, `H`, `I`) were built on top of `D` and evaluated across **24 full holdout wells** (4 prediction configs), **40 fresh local-window wells**, and **94 unique full wells** (`results/dec20_delivery.csv`). Policy **`H` (`wide+votes+multi+edge`)** was selected as primary *before* submission (`results/dec20_selection.txt`).

#### Cross-Well Validation Deltas vs. `D` (`results/dec20_delivery.csv`)

| Variant | Policy | 24 Full Holdout Wells | 10 Dense Holdout Wells | W / L (Holdout) | 40 Fresh Local Wells | 14 Dense Fresh Wells | Public / Private LB |
|---|---|---:|---:|---:|---:|---:|---:|
| **E** | `balanced+votes+normal+edge` | `+0.000687` | `+0.001381` | 17 / 7 | `+0.005877` | `+0.003049` | `0.8555` / `0.8633` |
| **F** (Selected ✓) | `shape+conserve+edge` | `+0.000975` | `+0.002073` | 19 / 5 (**10/10** dense) | `+0.002836` | `+0.001273` | `0.8553` / `0.8632` |
| **G** | `strong+edge` | `+0.000271` | `+0.000382` | 18 / 6 | `+0.006034` | `+0.002645` | `0.8555` / `0.8633` |
| **H** (Selected ✓) | `wide+votes+multi+edge` | **`+0.001232`** | **`+0.002689`** | 18 / 6 | `+0.005976` | **`+0.003203`** | **`0.8555` / `0.8634`** |
| **I** | `unique+votes+curve+edge` | `+0.000616` | `+0.001210` | 17 / 7 | `+0.005714` | `+0.002870` | `0.8555` / `0.8633` |

- On **1,000 test wells** (`results/dec20_packages.csv`), **H20** performed **51** validated fragment merges (across 46 wells), recovered **236** independent tracks from `59940903` (selected from 4,176 proposals across 106 wells; requiring `>= 310/400` depth-grid coverage and `> 55%` cells `> 12 px` from existing curves, max 2 per window), and adjusted **52,723,643** vertices (total **247,416,083** vertices).
- Filtering short-end stubs to **`>= 48` rows** eliminated spurious cross-window fragments (5,400 of 5,446 initial candidates spanned `<= 30` rows).

#### Ablation Contrasts on `H20` (`results/dec20_contrast.csv`, 10,000 well-bootstrap resamples)

| Contrast | 24 Full Holdout Wells | 95% Bootstrap CI | 10 Dense Holdout Wells |
|---|---:|---:|---:|
| Localization only (`H_position` vs `D`) | `+0.000271` | `[+0.000088, +0.000508]` | `+0.000382` |
| Fragment merging (`H` vs `H_no_join`) | **`+0.000947`** | `[+0.000156, +0.002027]` | **`+0.002272`** |
| Cross-model recovery (`H` vs `H_no_add`) | `+0.000015` | `[-0.000124, +0.000135]` | `+0.000035` |
| `H` vs conservative `F` | `+0.000257` | `[-0.000090, +0.000791]` | `+0.000616` |

#### Loss Decomposition on Dense Holdout Wells (`results/dec20_limits.csv`)
For the 10 dense holdout wells (mean `7.36` ground-truth curves/window), **H20** reaches `0.740991`. Perfectly localizing all currently matched pairs lifts the score to `0.784371` (`+0.043380`); optimally re-matching under fixed per-window counts reaches `0.816330` (`+0.031959`). The remaining **`0.183670`** stems strictly from curve-count mismatch (`2 * min(G, P) / (G + P)`), pinpointing dense-track counting and instance separation as the dominant headroom beyond post-processing.

---

## Repository Structure

```text
rogii-wellbore-curves-recognition/
├── assets/
│   ├── final_leaderboard.png          # Verified Private LB Rank #172 / 725 (0.8634)
│   └── final_submissions.jpg          # Verified Kaggle final submissions (H20, E20, I20, F20)
├── results/
│   ├── dec19_statistics.txt           # Dec 19 72-well bootstrap validation & ceilings
│   ├── dec19_complexity.csv           # Error breakdown by curve density
│   ├── dec19_four_*.csv               # Variants A-D summary, stability, density, comparisons & bounds
│   ├── dec20_submitted.csv            # Official Kaggle scores for E/F/G/H/I
│   ├── dec20_selection.txt            # Pre-submission selection log (H primary, F conservative)
│   ├── dec20_packages.csv             # Test-set edit statistics across 1,000 wells
│   ├── dec20_delivery.csv             # Full holdout, fresh, dev, and 94-well grouped evaluations
│   ├── dec20_contrast.csv             # Component ablation contrasts (10,000 bootstraps)
│   └── dec20_limits.csv               # Localization vs. matching vs. count-limit decomposition
├── src/
│   ├── train4_k.py / train5_k.py      # ResNet34-UNet semantic & neighbor-repulsion embedding trainers
│   ├── embedding_decoder.py           # Run + embedding-gated union-find decoder (NR200/GAP600)
│   ├── tracer2.py                     # Row-wise slope tracker baseline
│   ├── select_curves.py               # Depth-window quality regression selector
│   ├── fquality.py / smooth_curve.py / merge_frag.py / prune_len.py
│   ├── metric.py / results.py / verify_sub.py / verify_ids.py
│   ├── dec19/                         # geometry.py, methods.py, complexity.py, report.py, risk.py, summarize.py
│   └── dec20/                         # policies.py, separation.py, continuity.py, recovery.py, optimize.py, contrast.py, limits.py, choice.py
├── tests/
│   ├── test_decoder.py                # Parallel-track separation test
│   └── test_dec20_geometry.py         # Dec 19-20 geometry, relinking, recovery & H20 policy tests
├── README.md                          # English documentation (primary)
├── README_zh.md                       # Chinese documentation
├── requirements.txt
└── LICENSE
```

---

## Quick Start

```bash
pip install -r requirements.txt

# 1. Run all unit tests (embedding decoder + Dec 19-20 geometry & H20 pipeline)
python -m unittest discover -s tests -p "test_*.py" -v

# 2. Validate an existing 1,000-well submission archive
python src/verify_sub.py outputs/submission.csv.zip
```
