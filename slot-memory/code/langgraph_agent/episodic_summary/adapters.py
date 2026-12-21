"""Read the public projection of existing ScienceWorld and MiniGrid traces."""

import json
from pathlib import Path

from .contracts import Observation, Receipt, Trace


def _read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def scienceworld(root: Path, *, with_commands: bool = False) -> Trace:
    manifest = _read(root / "manifest.json")
    specification = manifest["episode"]
    if specification["environment"] != "scienceworld":
        raise ValueError("not a ScienceWorld LangGraph archive")
    observations = []
    goal = specification.get("task") or "Follow the environment task."
    for path in sorted((root / "observations").glob("*.json")):
        public = _read(path)["public"]
        index = int(path.stem)
        if index == 0 and public.get("task"):
            goal = public["task"]
        text = public["text"]
        if with_commands and public.get("admissible") is not None:
            text += "\nPublic admissible commands: " + json.dumps(public["admissible"])
        observations.append(Observation(index=index, text=text))
    actions = []
    for path in sorted((root / "transitions").glob("*.json")):
        item = _read(path)
        if int(path.stem) != len(actions) or item["index"] != len(actions):
            raise ValueError("ScienceWorld transitions are not contiguous")
        actions.append(Receipt(action=item["action"],
                               reward=item.get("reward_components", {}).get("native"),
                               terminated=item["terminated"],
                               truncated=item["truncated"] or item.get("collector_truncated", False)))
    return Trace(episode_id=specification["episode_id"], domain="scienceworld", goal=goal,
                 observations=observations, actions=actions, complete=(root / "result.json").is_file())


def minigrid(path: Path, episode: int, *, goal: str, view: str = "rgb") -> Trace:
    if view not in {"rgb", "assisted"}:
        raise ValueError("view must be rgb or assisted")
    observations, actions = [], []
    env_ids = set()
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            if row["episode"] != episode:
                continue
            env_ids.add(row.get("env"))
            text = ""
            if view == "assisted":
                context = row["local_context"]
                text = json.dumps({k: context[k] for k in ("front", "visible_objects", "inventory")
                                   if k in context}, ensure_ascii=False, sort_keys=True)
            image_path = None
            if row.get("obs_ref"):
                reference = Path(row["obs_ref"])
                image_path = (path.parent / reference).resolve()
                if not image_path.is_relative_to(path.parent.resolve()):
                    raise ValueError("MiniGrid image reference is outside the trace root")
                if not image_path.is_file():
                    raise ValueError(f"MiniGrid image is missing: {reference}")
            observations.append(Observation(index=row["step"], text=text, image=image_path))
            # P0 logs the action and pre-action frame. It does not log a terminal frame.
            actions.append(Receipt(action=row["action"], reward=row.get("reward"),
                                   feedback=row["feedback"] if view == "assisted" else "",
                                   done=bool(row.get("done", False))))
    if len(env_ids) != 1:
        raise ValueError("select exactly one recorded MiniGrid episode")
    return Trace(episode_id=f"{path.stem}-{episode}", domain="minigrid", goal=goal,
                 observations=observations, actions=actions)
