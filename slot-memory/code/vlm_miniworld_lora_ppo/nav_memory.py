"""Typed text memory snapshot and patch semantics (spec §5).

The snapshot is the only cross-window state the actor may read. It is built by
the summariser from public evidence (frames, executed actions), applied as a
patch under strict validation, and committed atomically with the write cursor.
"""
from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass

SCHEMA_VERSION = 1

COLLECTIONS = ("places", "exits", "edges", "goal_sightings", "failed_attempts")
ID_PREFIX = {"places": "P", "exits": "X", "edges": "E",
             "goal_sightings": "G", "failed_attempts": "F"}
PLACE_STATUS = ("tentative", "supported")
EXIT_STATUS = ("untried", "attempted", "traversed")
GOAL_STATUS = ("suspected", "visible")
OUTCOMES = ("likely_no_progress",)
ACTOR_ACTIONS = ("LEFT", "RIGHT", "FORWARD")
HYPOTHESIS_STATUS = ("tentative", "supported")

PATCH_KEYS = ("through_step", "upsert", "clear_last_place_hypothesis", "delete")
UPSERT_KEYS = ("last_place_hypothesis",) + COLLECTIONS
REQUIRED = {
    "places": ("id", "status", "cue", "ref_frame", "evidence_steps"),
    "exits": ("id", "place_id", "status", "cue", "ref_frame", "evidence_steps"),
    "edges": ("id", "from_place_id", "to_place_id", "exit_id", "cue", "evidence_steps"),
    "goal_sightings": ("id", "place_id", "status", "cue", "ref_frame", "evidence_steps"),
    "failed_attempts": ("id", "place_id", "action", "view_cue", "outcome", "evidence_steps"),
}
_ID_RE = re.compile(r"^([PXEGF])(\d+)$")


@dataclass(frozen=True)
class NavMemoryConfig:
    window_frames: int = 4
    snapshot_bytes: int = 12 * 1024
    cue_chars: int = 120
    evidence_max: int = 8
    actor_max_new_tokens: int = 160
    summarizer_max_new_tokens: int = 640


@dataclass(frozen=True)
class Batch:
    """Contiguous transitions ``T_start .. T_end-1``; frames ``start .. end``."""

    start_frame: int
    end_frame: int  # last result frame == expected ``through_step``

    @property
    def transitions(self) -> range:
        return range(self.start_frame, self.end_frame)

    def __post_init__(self):
        if self.end_frame <= self.start_frame:
            raise ValueError("empty batch")


class PatchError(ValueError):
    def __init__(self, problems: list[str]):
        super().__init__("; ".join(problems))
        self.problems = list(problems)


def empty_snapshot() -> dict:
    snapshot = {"schema_version": SCHEMA_VERSION, "memory_version": 0,
                "through_step": None, "last_place_hypothesis": None}
    for name in COLLECTIONS:
        snapshot[name] = []
    return snapshot


def serialized_size(snapshot: dict) -> int:
    return len(json.dumps(snapshot, ensure_ascii=False, sort_keys=True).encode())


def _is_int(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _check_id(value, collection: str, problems: list[str]) -> bool:
    if not isinstance(value, str):
        problems.append(f"{collection} id must be a string")
        return False
    match = _ID_RE.match(value)
    if match is None:
        problems.append(f"{collection} id {value!r} must be <prefix><integer>")
        return False
    if match.group(1) != ID_PREFIX[collection]:
        problems.append(f"{collection} id {value!r} needs prefix "
                        f"{ID_PREFIX[collection]}")
        return False
    return True


def _check_text(value, limit: int, label: str, problems: list[str]) -> bool:
    if not isinstance(value, str) or not value.strip():
        problems.append(f"{label} must be a non-empty string")
        return False
    if len(value) > limit:
        problems.append(f"{label} is {len(value)} characters, over the {limit} cap")
        return False
    return True


def _check_evidence(value, batch: Batch, cfg: NavMemoryConfig, label: str,
                    problems: list[str], require_batch: bool) -> list[int] | None:
    if not isinstance(value, list) or not value:
        problems.append(f"{label}.evidence_steps must be a non-empty list")
        return None
    if not all(_is_int(item) for item in value):
        problems.append(f"{label}.evidence_steps must contain integers")
        return None
    if len(value) > cfg.evidence_max:
        problems.append(f"{label}.evidence_steps has {len(value)} entries, over "
                        f"the {cfg.evidence_max} cap")
        return None
    if any(value[i] >= value[i + 1] for i in range(len(value) - 1)):
        problems.append(f"{label}.evidence_steps must be sorted and unique")
        return None
    if value[0] < 0 or value[-1] > batch.end_frame:
        problems.append(f"{label}.evidence_steps must lie in [0, {batch.end_frame}]")
        return None
    if require_batch and not any(batch.start_frame <= step <= batch.end_frame
                                 for step in value):
        problems.append(f"{label}.evidence_steps needs a frame from this batch "
                        f"[{batch.start_frame}, {batch.end_frame}]")
        return None
    return value


def _check_fields(record: dict, allowed: tuple[str, ...], label: str,
                  problems: list[str]) -> bool:
    if not isinstance(record, dict):
        problems.append(f"{label} must be an object")
        return False
    unknown = set(record) - set(allowed)
    missing = set(allowed) - set(record)
    for key in sorted(missing):
        problems.append(f"{label} is missing {key}")
    for key in sorted(unknown):
        problems.append(f"{label} has unknown field {key}")
    return not missing and not unknown


def _check_record(collection: str, record: dict, batch: Batch, cfg: NavMemoryConfig,
                  problems: list[str]) -> None:
    label = f"{collection}[{record.get('id')}]"
    if not _check_fields(record, REQUIRED[collection], label, problems):
        return
    _check_id(record["id"], collection, problems)
    evidence = _check_evidence(record["evidence_steps"], batch, cfg, label, problems,
                               require_batch=True)
    if collection in ("places", "exits", "goal_sightings"):
        _check_text(record["cue"], cfg.cue_chars, f"{label}.cue", problems)
    if "view_cue" in record:
        _check_text(record["view_cue"], cfg.cue_chars, f"{label}.view_cue", problems)
    if "cue" in record and collection == "edges":
        _check_text(record["cue"], cfg.cue_chars, f"{label}.cue", problems)
    if collection in ("places",):
        if record["status"] not in PLACE_STATUS:
            problems.append(f"{label}.status must be one of {PLACE_STATUS}")
    if collection in ("exits",):
        if record["status"] not in EXIT_STATUS:
            problems.append(f"{label}.status must be one of {EXIT_STATUS}")
        if not _check_id(record["place_id"], "places", problems):
            problems.append(f"{label}.place_id must reference a place id")
    if collection in ("goal_sightings",):
        if record["status"] not in GOAL_STATUS:
            problems.append(f"{label}.status must be one of {GOAL_STATUS}")
        if record["place_id"] is not None and not _check_id(record["place_id"], "places",
                                                            problems):
            problems.append(f"{label}.place_id must be null or a place id")
    if collection in ("edges",):
        for key in ("from_place_id", "to_place_id"):
            if not _check_id(record[key], "places", problems):
                problems.append(f"{label}.{key} must reference a place id")
        if record["exit_id"] is not None and not _check_id(record["exit_id"], "exits",
                                                           problems):
            problems.append(f"{label}.exit_id must be null or an exit id")
    if collection == "failed_attempts":
        if record["place_id"] is not None and not _check_id(record["place_id"], "places",
                                                            problems):
            problems.append(f"{label}.place_id must be null or a place id")
        if record["action"] not in ACTOR_ACTIONS:
            problems.append(f"{label}.action must be one of {ACTOR_ACTIONS}")
        if record["outcome"] not in OUTCOMES:
            problems.append(f"{label}.outcome must be one of {OUTCOMES}")
    if "ref_frame" in record:
        if not _is_int(record["ref_frame"]):
            problems.append(f"{label}.ref_frame must be an integer")
        elif evidence is not None and record["ref_frame"] not in evidence:
            problems.append(f"{label}.ref_frame must appear in evidence_steps")


def _check_hypothesis(value, batch: Batch, cfg: NavMemoryConfig, problems: list[str]):
    if not isinstance(value, dict):
        problems.append("last_place_hypothesis must be null or an object")
        return None
    if not _check_fields(value, ("place_id", "status", "evidence_steps"),
                         "last_place_hypothesis", problems):
        return None
    _check_id(value["place_id"], "places", problems)
    if value["status"] not in HYPOTHESIS_STATUS:
        problems.append(f"last_place_hypothesis.status must be one of {HYPOTHESIS_STATUS}")
    _check_evidence(value["evidence_steps"], batch, cfg, "last_place_hypothesis",
                    problems, require_batch=True)
    return value


def apply_patch(previous: dict, patch, batch: Batch, used_ids: set[str],
                cfg: NavMemoryConfig) -> tuple[dict, bool]:
    """Validate and apply one summary patch. Raises :class:`PatchError`."""
    problems: list[str] = []
    if not isinstance(patch, dict):
        raise PatchError(["patch is not a JSON object"])
    for key in sorted(set(patch) - set(PATCH_KEYS)):
        problems.append(f"patch has unknown field {key}")
    if patch.get("through_step") != batch.end_frame:
        problems.append(f"through_step must be {batch.end_frame}")
    upsert = patch.get("upsert", {})
    if not isinstance(upsert, dict):
        problems.append("upsert must be an object")
        upsert = {}
    for key in sorted(set(upsert) - set(UPSERT_KEYS)):
        problems.append(f"upsert has unknown field {key}")
    clear = patch.get("clear_last_place_hypothesis", False)
    if not isinstance(clear, bool):
        problems.append("clear_last_place_hypothesis must be a boolean")
    delete = patch.get("delete", [])
    if not isinstance(delete, list):
        problems.append("delete must be a list")
        delete = []
    if problems:
        raise PatchError(problems)

    merged = {name: {rec["id"]: copy.deepcopy(rec) for rec in previous[name]}
              for name in COLLECTIONS}
    upserted: dict[str, set[str]] = {name: set() for name in COLLECTIONS}
    for name in COLLECTIONS:
        items = upsert.get(name, [])
        if not isinstance(items, list):
            problems.append(f"upsert.{name} must be a list")
            continue
        for record in items:
            if not isinstance(record, dict):
                problems.append(f"upsert.{name} entries must be objects")
                continue
            record_id = record.get("id")
            if not isinstance(record_id, str):
                problems.append(f"upsert.{name} entry has no string id")
                continue
            if record_id in upserted[name]:
                problems.append(f"upsert.{name} repeats id {record_id}")
                continue
            upserted[name].add(record_id)
            if record_id not in merged[name] and record_id in used_ids:
                problems.append(f"{name} id {record_id} was already used earlier in "
                                "the episode")
            _check_record(name, record, batch, cfg, problems)
            merged[name][record_id] = copy.deepcopy(record)

    for item in delete:
        if not isinstance(item, dict) or set(item) != {"collection", "id"}:
            problems.append("delete entries must be {collection, id}")
            continue
        name, record_id = item["collection"], item["id"]
        if name not in COLLECTIONS:
            problems.append(f"delete collection {name!r} is unknown")
            continue
        if record_id in upserted[name]:
            problems.append(f"{name} id {record_id} is both upserted and deleted")
            continue
        if record_id not in merged[name]:
            problems.append(f"delete of unknown {name} id {record_id}")
            continue
        del merged[name][record_id]

    hypothesis = copy.deepcopy(previous.get("last_place_hypothesis"))
    if "last_place_hypothesis" in upsert:
        value = upsert["last_place_hypothesis"]
        if value is None:
            if clear:
                hypothesis = None
        elif clear:
            problems.append("clear_last_place_hypothesis needs a null hypothesis value")
        else:
            hypothesis = _check_hypothesis(copy.deepcopy(value), batch, cfg, problems)
    elif clear:
        problems.append("clear_last_place_hypothesis needs upsert.last_place_hypothesis")

    candidate = {
        "schema_version": SCHEMA_VERSION,
        "memory_version": previous["memory_version"],
        "through_step": batch.end_frame,
        "last_place_hypothesis": hypothesis,
    }
    for name in COLLECTIONS:
        candidate[name] = list(merged[name].values())

    _check_candidate(candidate, cfg, problems)
    if problems:
        raise PatchError(problems)
    changed = (candidate["last_place_hypothesis"] != previous["last_place_hypothesis"]
               or any(candidate[name] != previous[name] for name in COLLECTIONS))
    return candidate, changed


def _check_candidate(candidate: dict, cfg: NavMemoryConfig, problems: list[str]) -> None:
    places = {rec["id"] for rec in candidate["places"] if "id" in rec}
    exits = {rec["id"]: rec for rec in candidate["exits"] if "id" in rec}
    for name in COLLECTIONS:
        ids = [rec["id"] for rec in candidate[name] if "id" in rec]
        if len(ids) != len(set(ids)):
            problems.append(f"{name} contains duplicate ids")
    for exit_record in candidate["exits"]:
        if "id" not in exit_record or "place_id" not in exit_record:
            continue  # incomplete records are already reported by the field checks
        if exit_record["place_id"] not in places:
            problems.append(f"exit {exit_record['id']} references unknown place "
                            f"{exit_record['place_id']}")
    for edge in candidate["edges"]:
        if "id" not in edge or "from_place_id" not in edge or "to_place_id" not in edge:
            continue
        for key in ("from_place_id", "to_place_id"):
            if edge[key] not in places:
                problems.append(f"edge {edge['id']} references unknown place {edge[key]}")
        if edge.get("exit_id") is not None:
            exit_record = exits.get(edge["exit_id"])
            if exit_record is None:
                problems.append(f"edge {edge['id']} references unknown exit "
                                f"{edge['exit_id']}")
            elif exit_record.get("place_id") != edge["from_place_id"]:
                problems.append(f"edge {edge['id']} exit {edge['exit_id']} belongs to "
                                f"{exit_record.get('place_id')}, not {edge['from_place_id']}")
            elif exit_record.get("status") != "traversed":
                problems.append(f"edge {edge['id']} exit {edge['exit_id']} is not "
                                "traversed")
    for sighting in candidate["goal_sightings"]:
        if "place_id" not in sighting or sighting["place_id"] is None:
            continue
        if sighting["place_id"] not in places:
            problems.append(f"goal sighting {sighting.get('id')} references unknown place "
                            f"{sighting['place_id']}")
    for failure in candidate["failed_attempts"]:
        if "place_id" not in failure or failure["place_id"] is None:
            continue
        if failure["place_id"] not in places:
            problems.append(f"failed attempt {failure.get('id')} references unknown place "
                            f"{failure['place_id']}")
    hypothesis = candidate["last_place_hypothesis"]
    if hypothesis is not None and "place_id" in hypothesis and \
            hypothesis["place_id"] not in places:
        problems.append("last_place_hypothesis references unknown place "
                        f"{hypothesis['place_id']}")
    size = serialized_size(candidate)
    if size > cfg.snapshot_bytes:
        problems.append(f"snapshot is {size} bytes, over the {cfg.snapshot_bytes} cap")


class MemoryStore:
    """Committed snapshot + write cursor + episode-wide id bookkeeping."""

    def __init__(self, cfg: NavMemoryConfig):
        self.cfg = cfg
        self.snapshot = empty_snapshot()
        self.version = 0
        self.used_ids: set[str] = set()

    def allocation_hint(self) -> dict:
        next_available = {}
        for name, prefix in ID_PREFIX.items():
            numbers = [int(rid[1:]) for rid in self.used_ids
                       if rid.startswith(prefix) and rid[1:].isdigit()]
            next_available[prefix] = max(numbers, default=0) + 1
        return {"used_ids": sorted(self.used_ids), "next_available": next_available}

    def apply(self, patch, batch: Batch) -> tuple[dict, bool]:
        """Validate a patch against the committed snapshot (no commit yet)."""
        return apply_patch(self.snapshot, patch, batch, self.used_ids, self.cfg)

    def commit(self, candidate: dict) -> dict:
        self.version += 1
        candidate["schema_version"] = SCHEMA_VERSION
        candidate["memory_version"] = self.version
        self.snapshot = copy.deepcopy(candidate)
        for name in COLLECTIONS:
            for record in self.snapshot[name]:
                self.used_ids.add(record["id"])
        return self.snapshot
