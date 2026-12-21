"""Real safetensors tests of logical BF16 weights, packing and stale reloads."""
from types import SimpleNamespace
import json

import pytest
import torch
from safetensors.torch import save_file

from vlm_miniworld_lora_ppo import served_weights as sw


def _case(monkeypatch, tmp_path, packed=True, shard=True):
    # q includes the Qwen output gate: never infer its size from k/v.
    sizes = {"q_proj": 8, "k_proj": 2, "v_proj": 2, "o_proj": 4,
             "gate_proj": 6, "up_proj": 6, "down_proj": 4}
    values = {}
    for i, (name, rows) in enumerate(sizes.items()):
        group = "self_attn" if name in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"
        values[f"model.language_model.layers.0.{group}.{name}.weight"] = (
            torch.arange(rows * 4).reshape(rows, 4).to(torch.bfloat16) + i * 100)
    keys = list(values)
    if shard:
        mapping = {}
        for i, subset in enumerate((keys[:3], keys[3:])):
            filename = f"model-{i}.safetensors"
            save_file({key: values[key] for key in subset}, str(tmp_path / filename))
            mapping.update({key: filename for key in subset})
        (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    else:
        save_file(values, str(tmp_path / "model.safetensors"))
    params = {key.replace("model.language_model.", "model."): tensor.clone()
              for key, tensor in values.items()}
    if packed:
        for group, parts, name in (("self_attn", ("q_proj", "k_proj", "v_proj"), "qkv_proj"),
                                    ("mlp", ("gate_proj", "up_proj"), "gate_up_proj")):
            tensors = [params.pop(f"model.layers.0.{group}.{part}.weight") for part in parts]
            params[f"model.layers.0.{group}.{name}.weight"] = torch.cat(tensors)
    model = SimpleNamespace(named_parameters=lambda: list(params.items()))
    monkeypatch.setattr(sw, "resolve_model_runner", lambda _: SimpleNamespace(model=model))
    return params, [key.removesuffix(".weight") for key in values]


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("shard", [False, True])
def test_exact_checkpoint_match_with_different_prefixes(monkeypatch, tmp_path, packed, shard):
    params, targets = _case(monkeypatch, tmp_path, packed, shard)
    record = sw.verify_served_lora_weights(object(), tmp_path, targets)
    assert record["pass"] and record["matched"] == len(targets) == 7
    assert record["expected_sha256"] == record["served_sha256"]


def test_one_stale_value_in_packed_k_is_detected(monkeypatch, tmp_path):
    params, targets = _case(monkeypatch, tmp_path)
    first = sw.verify_served_lora_weights(object(), tmp_path, targets)
    params["model.layers.0.self_attn.qkv_proj.weight"][8, 0] += 1
    second = sw.verify_served_lora_weights(object(), tmp_path, targets)
    assert not second["pass"] and second["matched"] == 6
    assert second["expected_sha256"] == first["expected_sha256"]
    assert second["served_sha256"] != first["served_sha256"]
    assert [r["target"] for r in second["rows"] if not r["equal"]] == [targets[1]]


@pytest.mark.parametrize("kind", ["missing", "wrong_shape", "wrong_dtype", "ambiguous"])
def test_unknown_or_invalid_served_layout_fails_closed(monkeypatch, tmp_path, kind):
    params, targets = _case(monkeypatch, tmp_path)
    key = "model.layers.0.self_attn.qkv_proj.weight"
    if kind == "missing":
        del params[key]
    elif kind == "wrong_shape":
        params[key] = params[key][:-1]
    elif kind == "wrong_dtype":
        params[key] = params[key].float()
    else:
        params["other.layers.0.self_attn.qkv_proj.weight"] = params[key]
    if kind == "wrong_dtype":
        assert not sw.verify_served_lora_weights(object(), tmp_path, targets)["pass"]
    else:
        with pytest.raises(ValueError):
            sw.verify_served_lora_weights(object(), tmp_path, targets)


def test_empty_targets_never_pass(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="nonempty"):
        sw.verify_served_lora_weights(object(), tmp_path, [])
