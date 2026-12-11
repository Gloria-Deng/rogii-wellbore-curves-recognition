"""Filter predicted curves by length or row span; drop the short ones."""
import argparse
import glob
import gzip
import json
import os


def curve_points(curve):
    return [p for p in curve if p is not None]


def rows_span(points):
    rows = [p[0] for p in points]
    return max(rows) - min(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--dst", required=True)
    ap.add_argument("--min-points", type=int, default=0)
    ap.add_argument("--min-span", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.dst, exist_ok=True)
    kept = 0
    dropped = 0
    for path in sorted(glob.glob(os.path.join(args.src, "*.gz"))):
        with gzip.open(path, "rt") as stream:
            curves = json.load(stream)
        out = []
        for curve in curves:
            points = curve_points(curve)
            if len(points) < args.min_points:
                dropped += 1
                continue
            if rows_span(points) < args.min_span:
                dropped += 1
                continue
            out.append(curve)
            kept += 1
        target = os.path.join(args.dst, os.path.basename(path))
        with gzip.open(target, "wt", compresslevel=3) as stream:
            json.dump(out, stream, separators=(",", ":"))
    print(f"{args.dst}: kept {kept} dropped {dropped}")


if __name__ == "__main__":
    main()
