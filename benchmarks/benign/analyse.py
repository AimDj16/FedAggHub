"""Offline screening of benign updates. No training or client removal."""
import json
import sys
from pathlib import Path

import numpy as np


def flags(values):
    # Three expected flags, sharing boundary ties equally.
    threshold = np.sort(values)[-3]
    above = values > threshold
    equal = values == threshold
    return above + equal*((3-above.sum())/equal.sum())


def analyse(folder):
    meta = json.loads((folder/"allocation.json").read_text())
    rounds = 2 if meta["source"] == "synthetic" else 32
    print("source", meta["source"])
    for key, plan in meta["allocations"].items():
        initial = []
        for method in ("FedAvg", "FedRolex"):
            path = folder/f"{key}-{method}.jsonl"
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            if [v["round"] for v in rows] != list(range(rounds+1)):
                raise ValueError("Incomplete trajectory")
            if rows[0]["allocation"] != plan["allocation"]:
                raise ValueError("Different client allocation")
            if method == "FedAvg":
                fingerprint = rows[0]["initial"]
            elif fingerprint != rows[0]["initial"]:
                raise ValueError("Different initial model")
            initial.append(rows[0]["macro_f1"])
            group = np.asarray(plan["strata"])
            scores = []
            for row in rows[1:]:
                cs = row["clients"]
                expected = np.array([8, 16, 32])[group] if method == "FedRolex" else np.full(30, 32)
                if ([c["client"] for c in cs] != list(range(30))
                        or not np.array_equal([c["width"] for c in cs], expected)
                        or not np.array_equal([c["stratum"] for c in cs], group)):
                    raise ValueError("Invalid client or architecture mapping")
                norms = np.array([c["norm"] for c in cs])
                rms = norms/np.sqrt([c["dimension"] for c in cs])
                scores.append([[flags(v)[group == g].mean() for g in range(3)] for v in (norms, rms)])
            rates = np.mean(scores[rounds//2:], axis=0)
            f1 = np.mean([r["macro_f1"] for r in rows[-min(4, rounds):]])
            print(key, method, "F1 change", round(f1-initial[-1], 4),
                  "norm and RMS flag rates", rates.round(4).tolist())
        if initial[0] != initial[1]:
            raise ValueError("Initial development scores differ")


if __name__ == "__main__":
    analyse(Path(sys.argv[1]))
