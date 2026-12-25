"""End-to-end runner for the final H20 wellbore curve post-processing pipeline.

H20 ('wide+votes+multi+edge', Kaggle submission 60151445) operates on a well's
base geometry-refined polylines (stage D: `tiny+same+long+mix` over `dense+wide`)
plus an optional independent prediction from an auxiliary model (`59940903`).

Pipeline per well:
  1. prepare_aux_hints(base_d, aux_curves)
       - Align auxiliary curves vertically (+0.5 px)
       - Propose missing tracks in dense windows (>= 5 tracks) via `recovery.suggest`
       - Filter proposals (rank < 2, rank < deficit, novelty > 0.4, span >= 250 cells)
       - Apply identical base preprocessing (`initial` + `dense` gaps, `wide`,
         and `tiny+same+long+mix`) so supplemented tracks match stage-D geometry
  2. run_h20(base_d, aux_curves=None) -> (curves, stats)
       - Stage 1 (`wide`):  complementary fragment joining inside each 1,600-px window
       - Stage 2 (`votes`): independent missing-track supplementation (max 2/window)
       - Stage 3 (`multi`): multiscale sampled-extrema turn restoration (step = 2 or 4)
       - Stage 4 (`edge`):  paired-edge inward correction on dense repeated-depth rows
"""

from geometry import adjust, gaps
from methods import apply
from optimize import revise
from policies import policies
from recovery import suggest


def preprocess_base_d(curves):
    """Apply the base stage-D stroke preprocessing to raw curve segments."""
    prepared = []
    for parts in curves:
        clean = [a for a in parts if len(a) >= 2]
        if not clean:
            continue
        bridged = gaps(gaps(clean, "initial"), "dense")
        widened = [adjust(a, "wide").round(3) for a in bridged]
        prepared.append(widened)
    return apply(prepared, "tiny+same+long+mix") if prepared else []


def prepare_aux_hints(base_curves, aux_curves):
    """Extract and geometry-align candidate missing tracks from an auxiliary model."""
    aligned_aux = []
    for curve in aux_curves:
        segs = []
        for a in curve:
            b = a.copy()
            b[:, 1] += 0.5
            segs.append(b)
        if segs:
            aligned_aux.append(segs)

    raw_hints = suggest(base_curves, aligned_aux)
    keep = []
    for t, rank, ends, nov, span, deficit, lead, parts in raw_hints:
        if rank >= 2 or deficit <= rank or nov <= 0.4 or span < 250:
            continue
        clean = [a for a in parts if len(a) >= 2]
        if not clean:
            continue
        pts = [[adjust(a, "wide").round(3) for a in gaps(gaps(clean, "initial"), "dense")]]
        normalized = apply(pts, "tiny+same+long+mix")[0]
        keep.append((t, rank, ends, nov, span, deficit, lead, normalized))
    return keep


def run_h20(base_curves, aux_curves=None):
    """Execute the complete H20 policy ('wide+votes+multi+edge') on one well.

    Parameters
    ----------
    base_curves : list[list[np.ndarray]]
        Stage-D preprocessed curves, where each curve is a list of (N, 2) [x, y]
        arrays separated by null gaps.
    aux_curves : list[list[np.ndarray]] or None
        Optional raw curves from an independent auxiliary model for missing-track
        recovery. When omitted, only fragment joining and geometry refinement run.

    Returns
    -------
    curves : list[list[np.ndarray]]
        Post-processed curves in original pixel coordinates.
    stats : tuple[int, int, int]
        (merges, added_tracks, modified_vertices).
    """
    hints = prepare_aux_hints(base_curves, aux_curves) if aux_curves else []
    return revise(base_curves, policies["H"], hints=hints)
