from pathlib import Path
import json
import os

from pydantic import BaseModel, ConfigDict, Field
import yaml

from ..vlm.policy import ModeConfig


class Experiment(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = "crafter_slot_agent_bench"
    output_dir: Path
    seeds: list[int] = Field(min_length=1)
    max_steps_per_episode: int = Field(200, ge=1)
    cross_episode_memory: bool = True


def overlay(base, new):
    result = dict(base)
    for key, val in new.items():
        if key in result and isinstance(result[key], dict) and isinstance(val, dict):
            result[key] = overlay(result[key], val)
        else:
            result[key] = val
    return result


def load_yaml(paths):
    data = {}
    for path in paths:
        with Path(path).open() as handle:
            data = overlay(data, yaml.safe_load(handle))
    return data


def mode_from_config(config):
    vlm = config["vlm"]
    invocation = {key: vlm[key] for key in ("enable_thinking", "temperature", "max_tokens", "max_retries") if key in vlm}
    return ModeConfig.model_validate({**invocation, **config["invocation"]})


def openai_receipt_writer(config):
    """Optional auxiliary model for choosing or maintaining immutable observed receipts."""
    import httpx
    from ..vlm.policy import strict_json

    url = os.path.expandvars(config["base_url"]).rstrip("/") + "/chat/completions"
    model = os.path.expandvars(config.get("writer_model") or config["model"])
    key = os.getenv("VLM_API_KEY", os.getenv("OPENAI_API_KEY", "EMPTY"))
    contracts = {
        "mem0_crud": ('Receipt 0 is new. Later receipts are existing, indexed from 0. '
                     'Return {"op":"ADD"|"UPDATE"|"DELETE"|"NOOP","target":integer|null}. '
                     'Only update/delete when evidence establishes redundancy or contradiction.'),
        "memorybank_summary": ('Select up to four most important receipt indices for a durable summary. '
                               'Return {"indices":[integer,...]}.'),
        "reflexion_evidence": ('Select up to five failure receipt indices that could inform another attempt. '
                               'Return {"indices":[integer,...]}.'),
    }

    def write(purpose, receipts):
        response = httpx.post(url, headers={"Authorization": f"Bearer {key}"}, timeout=120,
            json={"model": model, "temperature": 0.0, "max_tokens": 128,
                  "messages": [{"role": "system", "content": contracts[purpose]},
                               {"role": "user", "content": json.dumps(receipts)}]})
        response.raise_for_status()
        try:
            data = strict_json(response.json()["choices"][0]["message"]["content"])
        except (ValueError, TypeError, KeyError, IndexError):
            return None
        return data if purpose == "mem0_crud" else data.get("indices")

    return write
