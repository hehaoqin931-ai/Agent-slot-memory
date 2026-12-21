"""Resumable records and paired layout-cluster summaries."""
from collections import Counter, defaultdict
import csv
import json
from math import comb
import os
import random
import tempfile

from .public import digest


def atomic(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = content.encode("utf-8")
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
        # Some OSS FUSE mounts accept rename but never expose the target file.
        if path.exists() and path.stat().st_size == len(data):
            return
    except OSError:
        pass
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    if os.path.exists(name):
        os.unlink(name)


def jsonl(path, rows):
    atomic(path, "".join(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in rows))


def csv_table(path, data):
    import io
    data = list(data)
    buffer = io.StringIO(newline="")
    keys = list(dict.fromkeys(k for row in data for k in row))
    writer = csv.DictWriter(buffer, fieldnames=keys)
    writer.writeheader()
    for row in data:
        writer.writerow({k: int(v) if isinstance(v, bool) else json.dumps(v) if
                         isinstance(v, (list, tuple, dict)) else v for k, v in row.items()})
    atomic(path, buffer.getvalue())


def paired(rows, expected, treatment, control, metric="script_success"):
    indexed = {}
    for r in rows:
        key = (r["pair_key"], r["arm"])
        if key in indexed:
            raise ValueError(f"duplicate paired key: {key}")
        indexed[key] = r
    cells, grouped = Counter(), defaultdict(lambda: defaultdict(list))
    missing = []
    for key in expected:
        a, b = indexed.get((key, treatment)), indexed.get((key, control))
        if (a is None or b is None or a.get("infra_error") or b.get("infra_error")
                or a.get(metric) is None or b.get(metric) is None):
            missing.append(key)
            continue
        if any(a.get(k) != b.get(k) for k in ("evidence_digest", "seed", "band", "layout_sha256",
                                               "candidate_set_digest", "split", "protocol")):
            raise ValueError(f"non-comparable evidence: {key}")
        x, y = a[metric], b[metric]
        if x in (0, 1) and y in (0, 1):
            cells[f"n{int(x)}{int(y)}"] += 1
        grouped[a["layout_sha256"]][a["band"]].append(float(x)-float(y))
    values = [sum(sum(d)/len(d) for d in bands.values()) / len(bands)
              for _, bands in sorted(grouped.items())]
    n = len(expected)-len(missing)
    out = {"contrast": f"{treatment}-{control}", "metric": metric, "population": "development",
           "n_expected": len(expected), "n_used": n, "n_layout": len(values), "missing": len(missing),
           "accepted": not missing, "missing_keys": missing, "effect_pp": None, "CI": None,
           "p_cluster": None, "p_exact": None, "p_adjusted": None,
           **{k: cells[k] if sum(cells.values()) == n else None
              for k in ("n11", "n10", "n01", "n00")}}
    if not n or missing:
        if expected:
            # Trial-weighted bounds for a binary outcome; the layout-weighted
            # primary estimate remains unavailable for incomplete pairs.
            numerator = cells["n10"] - cells["n01"]
            if sum(cells.values()) == n:
                out["missing_bounds_trial_pp"] = [
                    100*(numerator-len(missing))/len(expected),
                    100*(numerator+len(missing))/len(expected)]
        return out
    rng = random.Random(20261212)
    k = len(values)
    observed = sum(values)/k
    draws = sorted(100*sum(rng.choices(values, k=k))/k for _ in range(10000))
    extreme = sum(abs(sum(rng.choice((-1, 1))*v for v in values)/k) >= abs(observed)-1e-12
                  for _ in range(100000))
    q = cells["n10"]+cells["n01"]
    exact = min(1., 2*sum(comb(q, j) for j in range(min(cells["n10"], cells["n01"])+1))/(2**q))
    out.update(effect_pp=100*observed, CI=[draws[249], draws[9749]], p_cluster=(extreme+1)/100001,
               p_exact=exact if sum(cells.values()) == n else None)
    return out


class Store:
    def __init__(self, output, stage, metadata):
        self.output = output
        self.stage = stage
        self.config_digest = digest(metadata)
        self.run_id = self.config_digest[:20]
        path = output / stage / "run.json"
        previous = json.loads(path.read_text()) if path.exists() else None
        if previous is not None and previous["config_digest"] != self.config_digest:
            raise ValueError(f"resume configuration changed for {stage}; use a new output directory")
        atomic(path, json.dumps(dict(metadata, config_digest=self.config_digest, run_id=self.run_id),
                                sort_keys=True, indent=2))

    def path(self, scope):
        return self.output / self.stage / "checkpoints" / (digest(scope) + ".json")

    def load(self, scope):
        path = self.path(scope)
        if path.exists():
            record = json.loads(path.read_text())
            if record["scope"] != list(scope) or record["config_digest"] != self.config_digest:
                raise ValueError("checkpoint identity mismatch")
            if record["result_digest"] != digest(record["result"]):
                raise ValueError("checkpoint contents changed")
            return record["result"]
        return None

    def save(self, scope, result):
        record = dict(scope=scope, config_digest=self.config_digest, result=result,
                      result_digest=digest(result))
        atomic(self.path(scope), json.dumps(record, allow_nan=False))


def failures(rows):
    return [r for r in rows if r.get("first_error")]
