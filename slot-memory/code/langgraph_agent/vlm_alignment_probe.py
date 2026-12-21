"""Offline retrieval and loop-closure diagnostic for T2.6.

Input JSON contains frames with image, room_cell, heading_quadrant, and
visible_landmarks fields. Include distinct calibration and evaluation captures
when measuring a threshold selected on the calibration data.
"""

import argparse
import json
from pathlib import Path

import torch

from .episodic_summary.contracts import Observation
from .slot_binding import local_embedding
from .slot_context import _features
from .vlm_embedder import VLMAlignedEncoder, canonical


def evaluate(frames, features, queries, query_vectors, threshold=None):
    positives = torch.tensor([
        [q in row["visible_landmarks"] for row in frames] for q in queries
    ])
    order = (query_vectors @ features[0].T).argsort(descending=True, stable=True)
    ranked = positives.gather(1, order)
    if not positives.any(dim=1).all():
        raise ValueError("every query must have at least one labeled positive frame")
    embeddings = features[1]
    cells = [(row["room_cell"], row["heading_quadrant"]) for row in frames]
    left, right = torch.triu_indices(len(cells), len(cells), offset=1)
    labels = torch.tensor([cells[i] == cells[j] for i, j in zip(left.tolist(), right.tolist())])
    scores = (embeddings[left] * embeddings[right]).sum(-1)
    good, bad = scores[labels], scores[~labels]
    if not len(good) or not len(bad):
        raise ValueError("need both matching and nonmatching frame pairs")
    ascending = bad.sort().values
    lo = torch.searchsorted(ascending, good)
    hi = torch.searchsorted(ascending, good, right=True)
    auc = float(((lo + hi).float() / (2 * len(bad))).mean())
    if threshold is None:
        # Strictly fewer than 1% false matches, including tied scores.
        first_rejected = bad.sort(descending=True).values[(len(bad) - 1) // 100]
        threshold = float(torch.nextafter(first_rejected, torch.tensor(float("inf"))))
    return {
        "top1": float(ranked[:, 0].float().mean()),
        "hit_at_3": float(ranked[:, :3].any(dim=1).float().mean()),
        "roc_auc": auc,
        "threshold": threshold,
        "loop_recall": float((good >= threshold).float().mean()),
        "false_positive_rate": float((bad >= threshold).float().mean()),
        "positive_pairs": len(good),
        "negative_pairs": len(bad),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=[0, 8, 12, 18])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    frames = manifest["frames"]
    queries = manifest["queries"]
    paths = [args.manifest.parent / frame["image"] for frame in frames]
    splits = {name: [i for i, row in enumerate(frames) if row["split"] == name]
              for name in ("calibration", "evaluation")}
    if not all(splits.values()) or sum(map(len, splits.values())) != len(frames):
        raise ValueError("all frames must belong to calibration or evaluation")

    def report(semantic, addresses, texts):
        results = {}
        for name, indices in splits.items():
            threshold = results["calibration"]["threshold"] if name == "evaluation" else None
            results[name] = evaluate([frames[i] for i in indices],
                                     (semantic[indices], addresses[indices]), queries, texts, threshold)
        return results

    hash_embed = local_embedding()
    pixels = hash_embed([_features(Observation(index=i, text="", image=path))
                         for i, path in enumerate(paths)])
    results = {"pixel_hash": report(pixels, pixels, hash_embed(queries))}
    for layer in args.layers:
        encoder = None
        try:
            encoder = VLMAlignedEncoder(args.checkpoint, layer, args.device)
            features = [encoder.encode_observation(path, task_prefix=manifest.get("task", "")) for path in paths]
            results[str(layer)] = report(
                torch.stack([item.semantic for item in features]),
                torch.stack([canonical(item.semantic, item.spatial) for item in features]),
                torch.stack([encoder.encode_text_semantic(query) for query in queries]),
            )
        except Exception as exc:
            results[str(layer)] = {"error": f"{type(exc).__name__}: {exc}"}
        finally:
            if encoder is not None:
                del encoder
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    ready = [layer for layer in args.layers if "calibration" in results[str(layer)]]
    if not ready:
        raise RuntimeError("all requested encoder layers failed")
    selected = max(ready, key=lambda layer: (
        results[str(layer)]["calibration"]["loop_recall"],
        results[str(layer)]["calibration"]["hit_at_3"],
        -layer,
    ))
    results["selection"] = {
        "layer": selected,
        "merge_threshold": results[str(selected)]["calibration"]["threshold"],
        "criterion": "calibration loop recall at FPR < 1%, then hit_at_3, then lower layer",
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
