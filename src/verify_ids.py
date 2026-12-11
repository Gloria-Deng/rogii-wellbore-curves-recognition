"""Compare well ids in a packed submission with sample_submission, without parsing curves."""
import csv
import sys
import zipfile

zip_path, sample_path = sys.argv[1], sys.argv[2]
with open(sample_path, encoding="utf-8", newline="") as stream:
    expected = [row["id"] for row in csv.DictReader(stream)]
ids = []
with zipfile.ZipFile(zip_path) as archive:
    name = archive.namelist()[0]
    with archive.open(name) as binary:
        for index, raw in enumerate(binary):
            if index == 0:
                continue
            ids.append(raw.split(b",", 1)[0].decode("utf-8").strip())
print("rows", len(ids), "expected", len(expected), "unique", len(set(ids)))
print("missing", sorted(set(expected) - set(ids))[:5], len(set(expected) - set(ids)))
print("extra", sorted(set(ids) - set(expected))[:5], len(set(ids) - set(expected)))
print("order_ok", ids == expected)
