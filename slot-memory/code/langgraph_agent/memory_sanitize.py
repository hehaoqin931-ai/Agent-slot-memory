"""Repair summariser patches that decode under PATCH_SCHEMA but still violate
cross-record references, before strict NavMemory validation sees them.

JSON-schema decoding fixes syntax and key presence; it cannot express "every
place_id must resolve" or "clear implies a null hypothesis".  A small frozen
summariser writes dangling exits and a bare clear, so the runtime drops the
unresolvable records (and records the drop counts on a ``memory_sanitized``
event) instead of leaving memory at version zero for the whole episode.
"""
from __future__ import annotations

import copy

COLLECTIONS = ("places", "exits", "edges", "goal_sightings", "failed_attempts")


def _records(value):
    return value if isinstance(value, list) else []


def _ids(records):
    return {rec["id"] for rec in records
            if isinstance(rec, dict) and isinstance(rec.get("id"), str)}


def sanitize_patch(patch, snapshot, batch=None, used_ids=None):
    """Return ``(patch, dropped)``; ``dropped`` counts repaired violations.

    ``batch`` is the ``(start_frame, end_frame)`` window that produced this
    patch.  A frozen summariser re-emits records it already wrote (with their
    original evidence) in later batches; strict validation rejects those for
    lacking a current-batch frame, so they are dropped here instead, as is any
    record whose evidence lies entirely outside the window.
    """
    if not isinstance(patch, dict):
        return patch, {}
    patch = copy.deepcopy(patch)
    upsert = patch.get("upsert")
    if not isinstance(upsert, dict):
        upsert = {}
    patch["upsert"] = upsert
    dropped: dict[str, int] = {}

    def drop(kind):
        dropped[kind] = dropped.get(kind, 0) + 1

    snapshot = snapshot or {}
    previous = {name: {rec["id"]: rec for rec in _records(snapshot.get(name))
                       if isinstance(rec, dict) and isinstance(rec.get("id"), str)}
                for name in COLLECTIONS}
    used = set(used_ids or ())

    if batch is not None and patch.get("through_step") != batch[1]:
        patch["through_step"] = batch[1]
        drop("through_step_repaired")

    def batch_evidence(rec, start, end):
        """In-window evidence steps, ``[]`` if none remain, ``None`` if absent."""
        ev = rec.get("evidence_steps")
        if not isinstance(ev, list) or not ev:
            return None  # missing evidence is reported by strict validation
        steps = sorted({s for s in ev
                        if isinstance(s, int) and not isinstance(s, bool)
                        and 0 <= s <= end})
        if not steps or not any(s >= start for s in steps):
            return []
        return steps

    for name in COLLECTIONS:
        if name in upsert and not isinstance(upsert[name], list):
            upsert[name] = []
            drop(f"{name}_not_list")
        seen: set[str] = set()
        unique = []
        for rec in _records(upsert.get(name)):
            rid = rec.get("id") if isinstance(rec, dict) else None
            if isinstance(rid, str):
                if rid in seen:
                    drop(f"{name}_duplicate")
                    continue
                seen.add(rid)
                if batch is not None:
                    steps = batch_evidence(rec, *batch)
                    if steps == []:
                        same = rid in previous[name] and rec == previous[name][rid]
                        drop(f"{name}_stale_evidence" if same
                             else f"{name}_changed_stale_evidence")
                        continue
                    if steps is not None:
                        rec["evidence_steps"] = steps
                        rf = rec.get("ref_frame")
                        if (isinstance(rf, int) and not isinstance(rf, bool)
                                and rf not in steps):
                            rec["ref_frame"] = steps[0]
                            drop(f"{name}_ref_frame_repaired")
                if rid in used and rid not in previous[name]:
                    drop(f"{name}_id_reuse")
                    continue
            unique.append(rec)
        if name in upsert:
            upsert[name] = unique

    places = _ids(_records(snapshot.get("places"))) | _ids(_records(upsert.get("places")))

    if "exits" in upsert:
        kept = []
        for rec in _records(upsert["exits"]):
            if isinstance(rec, dict) and rec.get("place_id") in places:
                kept.append(rec)
            else:
                drop("exits_dangling_place")
        upsert["exits"] = kept

    if "edges" in upsert:
        merged_exits = {rec["id"]: rec for rec in _records(snapshot.get("exits"))
                        if isinstance(rec, dict) and isinstance(rec.get("id"), str)}
        for rec in _records(upsert.get("exits")):
            if isinstance(rec, dict) and isinstance(rec.get("id"), str):
                merged_exits[rec["id"]] = rec
        kept = []
        for rec in _records(upsert["edges"]):
            if not (isinstance(rec, dict)
                    and rec.get("from_place_id") in places
                    and rec.get("to_place_id") in places):
                drop("edges_dangling_reference")
                continue
            exit_id = rec.get("exit_id")
            if exit_id is not None:
                exit_rec = merged_exits.get(exit_id)
                if exit_rec is None:
                    drop("edges_dangling_exit")
                    continue
                if exit_rec.get("place_id") != rec.get("from_place_id"):
                    drop("edges_exit_wrong_place")
                    continue
                if exit_rec.get("status") != "traversed":
                    drop("edges_exit_untraversed")
                    continue
            kept.append(rec)
        upsert["edges"] = kept

    for name in ("goal_sightings", "failed_attempts"):
        if name not in upsert:
            continue
        kept = []
        for rec in _records(upsert[name]):
            if (isinstance(rec, dict)
                    and (rec.get("place_id") is None or rec.get("place_id") in places)):
                kept.append(rec)
            else:
                drop(f"{name}_dangling_place")
        upsert[name] = kept

    clear = patch.get("clear_last_place_hypothesis", False)
    hypothesis = upsert.get("last_place_hypothesis")
    if clear is True:
        if isinstance(hypothesis, dict):
            patch["clear_last_place_hypothesis"] = False
            drop("clear_with_hypothesis")
        elif "last_place_hypothesis" not in upsert:
            upsert["last_place_hypothesis"] = None
            drop("clear_without_key")
    if isinstance(upsert.get("last_place_hypothesis"), dict):
        hyp = upsert["last_place_hypothesis"]
        if hyp.get("place_id") not in places:
            upsert["last_place_hypothesis"] = None
            drop("hypothesis_dangling_place")
        elif batch is not None:
            steps = batch_evidence(hyp, *batch)
            if steps == []:
                rec = upsert.pop("last_place_hypothesis")
                same = rec == snapshot.get("last_place_hypothesis")
                drop("hypothesis_stale_evidence" if same
                     else "hypothesis_changed_stale_evidence")
            elif steps is not None:
                hyp["evidence_steps"] = steps

    if isinstance(patch.get("delete"), list):
        keep = []
        for item in patch["delete"]:
            name = item.get("collection") if isinstance(item, dict) else None
            rid = item.get("id") if isinstance(item, dict) else None
            if name in COLLECTIONS:
                upserted = _ids(_records(upsert.get(name)))
                if rid in upserted:
                    drop("delete_conflicts_upsert")
                    continue
                known = _ids(_records(snapshot.get(name))) | upserted
                if rid in known:
                    keep.append(item)
                    continue
            drop("delete_unknown_id")
        patch["delete"] = keep

    return patch, dropped
