"""Offline evaluation on real dfmodel-summary Crafter and MiniGrid datasets without LLM calls."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

from crafter_agent.src.agent.continual_and_probe_runner import SelectiveMetrics
from crafter_agent.src.core.state_card_and_memory_api import CanonicalFactEmbedder, UniversalStateCard
from crafter_agent.src.memory.embedder import build_embedder
from crafter_agent.src.memory.selective_rollout_readout import ReadoutConfig, SphericalSlotMemory
from crafter_agent.src.memory.spherical_slot_map import SphericalSlotConfig


def _card_from_dict(raw):
    return UniversalStateCard(
        raw["view_context"],
        tuple(raw["agent_state"]),
        tuple(raw["world_facts"]),
        tuple(raw.get("uncertainties", ())),
        raw.get("last_delta", ""),
        None,
        bool(raw.get("valid", True)),
    )


def _transitions(cards_path, episode_id):
    payload = json.loads(Path(cards_path).read_text())
    rows = payload["cards"]
    edges = []
    for k, row in enumerate(rows[:-1]):
        action = row.get("action_to_next") or rows[k + 1].get("action")
        if not action:
            continue
        prev_card = _card_from_dict(row["card"])
        next_card = _card_from_dict(rows[k + 1]["card"])
        summary = row.get("receipt_to_next") or rows[k + 1].get("receipt") or ""
        edges.append((prev_card, action, next_card, (episode_id, k), summary))
    return edges


def _eval_edges(memory, test_edges):
    metrics = SelectiveMetrics()
    exact_matches = 0
    for prev_card, action, next_card, _, _ in test_edges:
        before = set(prev_card.normalized_facts())
        after = set(next_card.normalized_facts())
        pred = memory.predict(prev_card, (action,))
        predicted = (before | set(pred.added)) - set(pred.removed)
        if predicted == after and pred.mode != "uncertain":
            exact_matches += 1
        metrics.add(
            before, after, pred.added, pred.removed, pred.preserved,
            responded=pred.mode != "uncertain",
        )
    report = metrics.report()
    report["exact_next_card_matches"] = exact_matches
    report["total_edges"] = len(test_edges)
    return report


def _check_unseen(memory, cards, candidate_actions):
    seen = {edge.action for edge in memory.replay.buffer.edges}
    unseen = [action for action in candidate_actions if action not in seen]
    if not unseen:
        return {"unseen_actions": [], "abstained": 0, "total": 0}
    last_ep = memory.last_address[0]
    query_obs = SimpleNamespace(address=(last_ep + 1, 0))
    query_card = cards[len(cards) // 2]
    rows = memory.rollout(query_obs, query_card, [(action,) for action in unseen], depth=1)
    abstained = sum(1 for row in rows if row.get("type") == "uncertain")
    return {
        "unseen_actions": unseen,
        "abstained": abstained,
        "total": len(rows),
        "abstain_rate": abstained / max(1, len(rows)),
        "rollout_types": [row.get("type") for row in rows],
    }


def run_eval(data_dir):
    from load_memory_json import load_cards, load_memory

    data_dir = Path(data_dir)
    report = {"data_dir": str(data_dir), "legacy_load_checks": {}, "new_model_eval": {}}

    # 1. Verify legacy exported JSON checkpoints load and decode cleanly, and abstain on unseen noop.
    for mem_name, card_name in (
        ("crafter_expert50.memory.json", "crafter_expert50.cards.json"),
        ("minigrid_seed100_continual.memory.json", "minigrid_planned_expert.cards.json"),
    ):
        mem, payload = load_memory(data_dir / mem_name)
        cards, _ = load_cards(data_dir / card_name)
        edges = _transitions(data_dir / card_name, 0)
        unseen = _check_unseen(mem, cards, ("noop", "sleep", "move_up", "forward", "toggle"))
        report["legacy_load_checks"][mem_name] = {
            "nodes": len(mem.nodes),
            "edges": len(mem.replay.buffer.edges),
            "steps": mem.replay.steps,
            "encoder_type": mem.cfg.encoder_type,
            "dynamics_type": mem.cfg.dynamics_type,
            "fit": _eval_edges(mem, edges),
            "unseen_action_check": unseen,
        }

    # 2. Train fresh rotational + linear SphericalSlotMemory on Crafter & MiniGrid real dfmodel cards.
    base_embed = build_embedder("lexical-hash-v1", 256)
    cfg = SphericalSlotConfig(seed=100, online_replay_steps=8, episode_replay_steps=128)
    readout_cfg = ReadoutConfig()

    # 2a. Crafter expert50: full fit + 80/20 heldout split
    crafter_edges = _transitions(data_dir / "crafter_expert50.cards.json", 0)
    crafter_full = SphericalSlotMemory(cfg, readout_cfg, CanonicalFactEmbedder(base_embed))
    for prev_card, action, next_card, addr, summary in crafter_edges:
        crafter_full.record(prev_card, action, next_card, addr, summary)
    crafter_full_opt = crafter_full.on_episode_end(0, (), {})

    split = int(0.8 * len(crafter_edges))
    crafter_split = SphericalSlotMemory(cfg, readout_cfg, CanonicalFactEmbedder(base_embed))
    for prev_card, action, next_card, addr, summary in crafter_edges[:split]:
        crafter_split.record(prev_card, action, next_card, addr, summary)
    crafter_split_opt = crafter_split.on_episode_end(0, (), {})

    report["new_model_eval"]["crafter_expert50"] = {
        "full_fit": {
            "optimizer": crafter_full_opt,
            "fit": _eval_edges(crafter_full, crafter_edges),
            "unseen_action_check": _check_unseen(crafter_full, [e[0] for e in crafter_edges], ("noop", "sleep")),
        },
        "heldout_last20pct": {
            "train_edges": split,
            "test_edges": len(crafter_edges) - split,
            "optimizer": crafter_split_opt,
            "heldout": _eval_edges(crafter_split, crafter_edges[split:]),
        },
    }

    # 2b. MiniGrid seed-100 continual across 3 strategies (ep 0/1/2)
    ep_files = (
        "minigrid_planned_expert.cards.json",
        "minigrid_right_hand_wall.cards.json",
        "minigrid_random_walk.cards.json",
    )
    ep_edges = [_transitions(data_dir / name, ep_id) for ep_id, name in enumerate(ep_files)]

    mg_continual = SphericalSlotMemory(cfg, readout_cfg, CanonicalFactEmbedder(base_embed))
    mg_ep_opts = []
    for ep_id, edges in enumerate(ep_edges):
        mg_continual.reset(clear_all=False)
        for prev_card, action, next_card, addr, summary in edges:
            mg_continual.record(prev_card, action, next_card, addr, summary)
        mg_ep_opts.append(mg_continual.on_episode_end(ep_id, (), {}))
    all_mg = [e for edges in ep_edges for e in edges]

    # Cross-episode transfer: train ep 0+1, evaluate unseen ep 2
    mg_transfer = SphericalSlotMemory(cfg, readout_cfg, CanonicalFactEmbedder(base_embed))
    for ep_id in (0, 1):
        mg_transfer.reset(clear_all=False)
        for prev_card, action, next_card, addr, summary in ep_edges[ep_id]:
            mg_transfer.record(prev_card, action, next_card, addr, summary)
        mg_transfer.on_episode_end(ep_id, (), {})

    report["new_model_eval"]["minigrid_seed100_continual"] = {
        "continual_3eps": {
            "last_optimizer": mg_ep_opts[-1],
            "all_edges_fit": _eval_edges(mg_continual, all_mg),
            "per_episode_fit": [_eval_edges(mg_continual, edges) for edges in ep_edges],
            "unseen_action_check": _check_unseen(mg_continual, [e[0] for e in all_mg], ("noop", "move_up")),
        },
        "cross_episode_ep01_to_ep2": {
            "heldout": _eval_edges(mg_transfer, ep_edges[2]),
            "unseen_action_check": _check_unseen(mg_transfer, [e[0] for e in ep_edges[2]], ("noop", "move_up")),
        },
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path(__file__).resolve().parents[3] / "results" / "slot_memory_real_summaries_20261216",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    torch.set_num_threads(min(2, torch.get_num_threads()))
    result = run_eval(args.data_dir)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
