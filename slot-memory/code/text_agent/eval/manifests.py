"""Episode manifest build/load with a frozen success rule."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

from ..contracts import EpisodeSpec

SUCCESS_RULE = {
    "type": "scienceworld_score",
    "success_score": 100,
    "note": "done alone is not success: the step limit and score<0 also terminate",
}


def _canonical(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_of(payload: dict) -> str:
    return hashlib.sha256(_canonical(payload).encode("utf-8")).hexdigest()


def build_scienceworld_manifest(
    adapter,
    split: str = "dev",
    tasks: list[str] | None = None,
    variations_per_task: int = 2,
    step_limit: int = 100,
    variation_offset: int = 0,
    task_splits: dict[str, str] | None = None,
    task_offsets: dict[str, int] | None = None,
) -> dict:
    task_names = tasks or adapter.task_names()
    episodes: list[dict] = []
    for task in task_names:
        task_split = (task_splits or {}).get(task, split)
        task_offset = (task_offsets or {}).get(task, variation_offset)
        variations = list(adapter.split_variations(task_split, task=task))[
            task_offset:task_offset + variations_per_task]
        for variation in variations:
            spec = EpisodeSpec(
                episode_id=f"sw-{task}-{task_split}-v{variation:02d}",
                env="scienceworld",
                task=task,
                variation=int(variation),
                split=task_split,
                step_limit=step_limit,
                simplifications="",
                metadata={"success_rule": "score==100", "goal_path_used": False},
            )
            episodes.append(spec.to_dict())
    manifest = {
        "schema_version": 1,
        "env": "scienceworld",
        "split": split,
        "created_unix": int(time.time()),
        "step_limit_default": step_limit,
        "success_rule": SUCCESS_RULE,
        "episodes": episodes,
    }
    manifest["episode_sha256"] = sha256_of(episodes)
    return manifest


def build_alfworld_manifest(
    games: list[dict],
    split: str = "dev",
    step_limit: int = 50,
) -> dict:
    episodes = []
    for game in games:
        episode_id = game["episode_id"]
        episodes.append(
            EpisodeSpec(
                episode_id=episode_id,
                env="alfworld",
                task=game.get("task", "alfworld"),
                variation=int(game.get("variation", 0)),
                split=split,
                step_limit=step_limit,
                metadata={"game_files": game["game_files"]},
            ).to_dict()
        )
    manifest = {
        "schema_version": 1,
        "env": "alfworld",
        "split": split,
        "created_unix": int(time.time()),
        "step_limit_default": step_limit,
        "success_rule": {"type": "alfworld_won", "note": "uses infos['won']"},
        "episodes": episodes,
    }
    manifest["episode_sha256"] = sha256_of(episodes)
    return manifest


def save_manifest(manifest: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, ensure_ascii=False, indent=1))


def load_manifest(path: str | Path) -> dict:
    manifest = json.loads(Path(path).read_text())
    episodes = manifest.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("manifest has no episodes")
    if manifest.get("episode_sha256") and sha256_of(episodes) != manifest["episode_sha256"]:
        raise ValueError("manifest episode hash mismatch")
    ids = [item["episode_id"] for item in episodes]
    if len(ids) != len(set(ids)):
        raise ValueError("manifest has duplicate episode_id values")
    return manifest


def manifest_specs(manifest: dict, limit: int | None = None) -> list[EpisodeSpec]:
    specs = [EpisodeSpec.from_dict(item) for item in manifest["episodes"]]
    return specs[:limit] if limit else specs
