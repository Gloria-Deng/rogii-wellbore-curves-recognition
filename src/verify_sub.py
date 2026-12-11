"""Light integrity check on a packed submission zip: row count, head/tail ids, curve stats on a sample."""
import csv
import io
import json
import sys
import zipfile

path = sys.argv[1]
with zipfile.ZipFile(path) as archive:
    names = archive.namelist()
    print("members", names)
    total = 0
    head = []
    tail = []
    curve_count = 0
    point_sum = 0
    rows = 0
    with archive.open(names[0]) as binary:
        for raw in binary:
            total += 1
            if total <= 3:
                head.append(raw[:120])
            rows += 1
            tail.append(raw[:120])
            if len(tail) > 3:
                tail.pop(0)
            if rows > 1 and rows % 1000 == 0:
                try:
                    line = raw.decode("utf-8")
                    well, curves_json = next(csv.reader([line]))
                    curves = json.loads(curves_json)
                    curve_count += len(curves)
                    point_sum += sum(1 for c in curves for p in c if p is not None)
                except Exception as exc:
                    print("bad row at", rows, repr(exc))
                    break
print("lines", total)
for line in head:
    print("head", line[:100])
for line in tail:
    print("tail", line[:100])
print("sample1000curve", curve_count, "points", point_sum)
