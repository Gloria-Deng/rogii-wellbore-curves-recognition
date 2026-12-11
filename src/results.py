"""Score held-out wells or assemble complete predictions into a Kaggle upload."""

import argparse
import csv
import gzip
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd


def read_curve(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def evaluate(args, metric):
    labels = pd.read_csv(args.data / "train_curves_b12.csv", dtype={"id": str})
    labels["Usage"] = "Public"
    wells = sorted(set.intersection(*[
        {p.stem for p in (args.predictions / name).glob("*.gz")}
        for name in args.variants
    ]) & set(labels["id"]))
    if not wells:
        raise ValueError("No held-out wells present for every requested variant")
    labels = labels[labels["id"].isin(wells)]
    scores = {}
    for name in args.variants:
        rows = [{"id": well, "curves": read_curve(args.predictions / name / f"{well}.gz")}
                for well in wells]
        scores[name] = metric.score_per_well(labels, pd.DataFrame(rows), "id", details=True, n_jobs=args.workers)
    eligible = [well for well in wells if all(scores[name][well] is not None for name in args.variants)]
    rng = np.random.default_rng(592)
    bootstrap = rng.integers(0, len(eligible), size=(3000, len(eligible)))
    reference = np.asarray([scores[args.variants[0]][well][0] for well in eligible])
    print(f"Wells scored: {len(eligible)}", flush=True)
    summary = []
    for name in args.variants:
        values = np.asarray([scores[name][well] for well in eligible])
        delta = values[:, 0] - reference
        low, high = np.quantile(delta[bootstrap].mean(axis=1), [.025, .975])
        pq, matched, missed, spurious = values.mean(axis=0)
        summary.append(dict(variant=name, wells=len(eligible), curve_pq=pq, matched=matched, missed=missed,
                            spurious=spurious, paired_gain=delta.mean(), interval_low=low, interval_high=high))
    table = pd.DataFrame(summary)
    print(table.to_string(index=False, float_format=lambda value: f"{value:.5f}"), flush=True)
    if args.report:
        table.to_csv(args.report, index=False)


def pack(args, metric):
    with (args.data / "sample_submission.csv").open(encoding="utf-8", newline="") as stream:
        ids = [row["id"] for row in csv.DictReader(stream)]
    found = {p.stem for p in args.predictions.glob("*.gz")}
    if set(ids) != found:
        raise ValueError(f"Expected {len(ids)} wells, with {len(set(ids) - found)} missing and {len(found - set(ids))} extra")
    partial = args.archive.with_suffix(".part")
    nonempty = 0
    with zipfile.ZipFile(partial, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as archive:
        with archive.open("submission.csv", "w", force_zip64=True) as binary:
            with io.TextIOWrapper(binary, encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream, lineterminator="\n")
                writer.writerow(["id", "curves"])
                for well in ids:
                    curves = read_curve(args.predictions / f"{well}.gz")
                    metric._parse_curves(curves, metric.ParticipantVisibleError, well)
                    nonempty += bool(curves)
                    writer.writerow([well, json.dumps(curves, separators=(",", ":"))])
    partial.replace(args.archive)
    print(f"{args.archive} contains {len(ids)} wells, {nonempty} with traced curves", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    commands = parser.add_subparsers(dest="command", required=True)
    score = commands.add_parser("score")
    score.add_argument("predictions", type=Path)
    score.add_argument("--variants", nargs="+", default=["ranked", "pruned", "local", "consensus"])
    score.add_argument("--workers", type=int, default=8)
    score.add_argument("--report", type=Path)
    upload = commands.add_parser("pack")
    upload.add_argument("predictions", type=Path)
    upload.add_argument("archive", type=Path)
    args = parser.parse_args()
    sys.path.insert(0, str(args.data.resolve()))
    import metric
    (evaluate if args.command == "score" else pack)(args, metric)


if __name__ == "__main__":
    main()
