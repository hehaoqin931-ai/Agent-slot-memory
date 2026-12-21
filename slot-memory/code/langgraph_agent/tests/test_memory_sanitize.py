from langgraph_agent.memory_sanitize import sanitize_patch


def _snapshot(places=(), exits=()):
    return {"schema_version": 1, "memory_version": 0, "through_step": -1,
            "last_place_hypothesis": None,
            "places": list(places), "exits": list(exits), "edges": [],
            "goal_sightings": [], "failed_attempts": []}


def _dangling_patch():
    return {"through_step": 8,
            "upsert": {"exits": [{"id": "X001", "place_id": "P001",
                                  "status": "untried", "cue": "pink square",
                                  "ref_frame": 0, "evidence_steps": [0]}]},
            "clear_last_place_hypothesis": True, "delete": []}


def test_drops_exit_without_declared_place_and_repairs_clear():
    patch, dropped = sanitize_patch(_dangling_patch(), _snapshot())
    assert patch["upsert"]["exits"] == []
    assert dropped["exits_dangling_place"] == 1
    assert dropped["clear_without_key"] == 1
    assert patch["clear_last_place_hypothesis"] is True
    assert patch["upsert"]["last_place_hypothesis"] is None


def test_keeps_exit_when_place_declared_in_same_patch():
    patch = _dangling_patch()
    patch["upsert"]["places"] = [{"id": "P001", "status": "tentative",
                                  "cue": "corner", "ref_frame": 0,
                                  "evidence_steps": [0]}]
    patch["upsert"]["last_place_hypothesis"] = {"place_id": "P001",
                                                "status": "tentative",
                                                "evidence_steps": [8]}
    patch["clear_last_place_hypothesis"] = False
    out, dropped = sanitize_patch(patch, _snapshot())
    assert len(out["upsert"]["exits"]) == 1
    assert out["upsert"]["last_place_hypothesis"]["place_id"] == "P001"
    assert dropped == {}


def test_keeps_exit_on_place_from_snapshot():
    snap = _snapshot(places=[{"id": "P001"}])
    out, dropped = sanitize_patch(_dangling_patch(), snap)
    assert len(out["upsert"]["exits"]) == 1
    assert "exits_dangling_place" not in dropped


def test_clear_with_hypothesis_prefers_hypothesis():
    patch = {"through_step": 8,
             "upsert": {"last_place_hypothesis": {"place_id": "P002",
                                                  "status": "tentative",
                                                  "evidence_steps": [8]},
                        "places": [{"id": "P002"}]},
             "clear_last_place_hypothesis": True, "delete": []}
    out, dropped = sanitize_patch(patch, _snapshot())
    assert out["clear_last_place_hypothesis"] is False
    assert dropped["clear_with_hypothesis"] == 1


def test_drops_dangling_edge_hypothesis_and_delete():
    patch = {"through_step": 8,
             "upsert": {"edges": [{"id": "E001", "from_place_id": "P001",
                                   "to_place_id": "P002", "exit_id": None,
                                   "cue": "x", "evidence_steps": [8]}],
                        "last_place_hypothesis": {"place_id": "P009",
                                                  "status": "tentative",
                                                  "evidence_steps": [8]}},
             "clear_last_place_hypothesis": False,
             "delete": [{"collection": "places", "id": "P007"}]}
    out, dropped = sanitize_patch(patch, _snapshot())
    assert out["upsert"]["edges"] == []
    assert out["upsert"]["last_place_hypothesis"] is None
    assert out["delete"] == []
    assert dropped == {"edges_dangling_reference": 1,
                       "hypothesis_dangling_place": 1,
                       "delete_unknown_id": 1}


def test_dedupes_repeated_ids():
    rec = {"id": "P001"}
    patch = {"through_step": 8, "upsert": {"places": [rec, dict(rec)]},
             "clear_last_place_hypothesis": False, "delete": []}
    out, dropped = sanitize_patch(patch, _snapshot())
    assert len(out["upsert"]["places"]) == 1
    assert dropped["places_duplicate"] == 1


def _place(pid, steps, cue="corner"):
    return {"id": pid, "status": "tentative", "cue": cue,
            "ref_frame": steps[0] if steps else 0, "evidence_steps": steps}


def _batch_patch(places):
    return {"through_step": 16, "upsert": {"places": places},
            "clear_last_place_hypothesis": False, "delete": []}


def test_drops_resent_record_with_stale_evidence():
    snap = _snapshot(places=[_place("P001", [0])])
    out, dropped = sanitize_patch(_batch_patch([_place("P001", [0])]), snap,
                                  batch=(8, 16))
    assert out["upsert"]["places"] == []
    assert dropped == {"places_stale_evidence": 1}


def test_drops_changed_resent_record_with_stale_evidence():
    snap = _snapshot(places=[_place("P001", [0])])
    out, dropped = sanitize_patch(_batch_patch([_place("P001", [0], "new")]), snap,
                                  batch=(8, 16))
    assert out["upsert"]["places"] == []
    assert dropped == {"places_changed_stale_evidence": 1}


def test_keeps_resent_record_with_current_batch_evidence():
    snap = _snapshot(places=[_place("P001", [0])])
    out, dropped = sanitize_patch(_batch_patch([_place("P001", [0, 12])]), snap,
                                  batch=(8, 16))
    assert len(out["upsert"]["places"]) == 1
    assert dropped == {}


def test_drops_new_record_with_only_old_evidence():
    snap = _snapshot(places=[_place("P001", [0])])
    out, dropped = sanitize_patch(_batch_patch([_place("P002", [3])]), snap,
                                  batch=(8, 16))
    assert out["upsert"]["places"] == []
    assert dropped == {"places_changed_stale_evidence": 1}


def test_trims_out_of_range_evidence():
    snap = _snapshot()
    out, dropped = sanitize_patch(_batch_patch([_place("P002", [3, 12, 20])]), snap,
                                  batch=(8, 16))
    assert out["upsert"]["places"][0]["evidence_steps"] == [3, 12]
    assert dropped == {}


def test_keeps_resent_record_without_evidence_for_strict_validation():
    snap = _snapshot(places=[{"id": "P001"}])
    out, dropped = sanitize_patch(_batch_patch([{"id": "P001"}]), snap,
                                  batch=(8, 16))
    assert len(out["upsert"]["places"]) == 1
    assert dropped == {}


def test_no_batch_keeps_stale_evidence():
    snap = _snapshot(places=[_place("P001", [0])])
    out, dropped = sanitize_patch(_batch_patch([_place("P001", [0])]), snap)
    assert len(out["upsert"]["places"]) == 1
    assert dropped == {}


def _hypothesis(pid, steps):
    return {"place_id": pid, "status": "tentative", "evidence_steps": steps}


def _hypothesis_patch(hyp):
    return {"through_step": 16, "upsert": {"last_place_hypothesis": hyp},
            "clear_last_place_hypothesis": False, "delete": []}


def test_drops_resent_hypothesis_with_stale_evidence():
    hyp = _hypothesis("P001", [0])
    snap = _snapshot(places=[_place("P001", [0])])
    snap["last_place_hypothesis"] = dict(hyp)
    out, dropped = sanitize_patch(_hypothesis_patch(hyp), snap, batch=(8, 16))
    assert "last_place_hypothesis" not in out["upsert"]
    assert dropped == {"hypothesis_stale_evidence": 1}


def test_drops_changed_hypothesis_with_stale_evidence():
    hyp = _hypothesis("P001", [0])
    snap = _snapshot(places=[_place("P001", [0])])
    snap["last_place_hypothesis"] = {**hyp, "status": "strong"}
    out, dropped = sanitize_patch(_hypothesis_patch(hyp), snap, batch=(8, 16))
    assert "last_place_hypothesis" not in out["upsert"]
    assert dropped == {"hypothesis_changed_stale_evidence": 1}


def test_keeps_hypothesis_with_current_batch_evidence():
    hyp = _hypothesis("P001", [12])
    snap = _snapshot(places=[_place("P001", [0])])
    out, dropped = sanitize_patch(_hypothesis_patch(hyp), snap, batch=(8, 16))
    assert out["upsert"]["last_place_hypothesis"] == hyp
    assert dropped == {}


def test_drops_delete_of_upserted_record():
    patch = _batch_patch([_place("P0", [12])])
    patch["delete"] = [{"collection": "places", "id": "P0"}]
    out, dropped = sanitize_patch(patch, _snapshot(), batch=(8, 16))
    assert len(out["upsert"]["places"]) == 1
    assert out["delete"] == []
    assert dropped == {"delete_conflicts_upsert": 1}


def test_drops_upsert_of_retired_id():
    patch = _batch_patch([_place("P003", [12])])
    out, dropped = sanitize_patch(patch, _snapshot(), batch=(8, 16),
                                  used_ids=["P003"])
    assert out["upsert"]["places"] == []
    assert dropped == {"places_id_reuse": 1}


def test_repairs_through_step():
    patch = _batch_patch([_place("P001", [12])])
    patch["through_step"] = 8
    out, dropped = sanitize_patch(patch, _snapshot(), batch=(8, 16))
    assert out["through_step"] == 16
    assert dropped == {"through_step_repaired": 1}


def test_drops_edge_over_untraversed_exit():
    snap = _snapshot(places=[{"id": "P001"}, {"id": "P002"}],
                     exits=[{"id": "X001", "place_id": "P001", "status": "untried"}])
    patch = {"through_step": 16,
             "upsert": {"edges": [{"id": "E001", "from_place_id": "P001",
                                   "to_place_id": "P002", "exit_id": "X001",
                                   "cue": "x", "evidence_steps": [12]}]},
             "clear_last_place_hypothesis": False, "delete": []}
    out, dropped = sanitize_patch(patch, snap, batch=(8, 16))
    assert out["upsert"]["edges"] == []
    assert dropped == {"edges_exit_untraversed": 1}
