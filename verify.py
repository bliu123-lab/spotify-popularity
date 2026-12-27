"""Offline integrity checks. Notebook outputs are read as JSON, never executed."""

import argparse
import json
import re
from pathlib import Path
from zipfile import ZipFile

parser = argparse.ArgumentParser()
parser.add_argument("--archive", type=Path)
parser.add_argument("--results", type=Path)
options = parser.parse_args()
page = Path(__file__).with_name("index.html").read_text()
data = json.JSONDecoder().raw_decode(page.split("const data=", 1)[1])[0]
assert data["counts"] == [114000, 113999, 89740, 81343]
assert sum(data["hist"]) == sum(data["split"]) == 81343
assert len(data["genres"]) == 114
assert sum(g[0] for g in data["genres"].values()) == 64282
assert len(data["corr"]) == 11
assert len(data["models"]) == 5
for m in data["models"]:
    assert sum(map(sum, m["matrix"])) == 17061
    assert len(m["curve"]) == 101 and sorted(m["curve"]) == m["curve"]
    assert all(0 <= x <= 1 for x in m["metrics"])
print("Embedded data checks passed.")
if options.results:
    other = json.loads(options.results.read_text())
    for key in data:
        if data[key] != other[key]:
            raise ValueError(
                f"Rerun differs in {key}. Check input versions and dependencies."
            )
    print("All rerun aggregates matched.")
if options.archive:
    with ZipFile(options.archive) as z:
        name = next(
            n for n in z.namelist() if n.endswith(".ipynb") and "__MACOSX" not in n
        )
        nb = json.loads(z.read(name))
    text = "\n".join(
        "".join(o.get("data", {}).get("text/plain", []))
        for c in nb["cells"]
        for o in c.get("outputs", [])
    )
    source = page.split("const runs=", 1)[1].split(";", 1)[0]
    rows = json.loads(source.replace(",.", ",0."))
    assert len(rows) == 5
    for label, *scores in rows:
        key = label.replace("Boosting · ", "GB: ").replace("Logistic · ", "Logistic: ")
        if "+" not in key:
            key += " only"
        line = next(
            s
            for s in text.splitlines()
            if s.strip().startswith(key) and len(s.split()) == len(key.split()) + 4
        )
        assert list(map(float, line.split()[-4:])) == scores
    print("20 original metrics matched.")
