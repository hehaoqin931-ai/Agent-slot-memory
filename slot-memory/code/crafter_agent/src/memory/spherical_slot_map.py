"""Train a compositional transition model on a product of unit spheres."""
from collections import deque
from dataclasses import dataclass
from itertools import islice
import math
import random
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
import torch
from torch import nn

from .slot_per_rollout import PrioritizedTransitionBuffer


class SphericalSlotConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    geometry: Literal["spherical_product"] = "spherical_product"
    encoder_type: Literal["linear", "mlp"] = "linear"
    dynamics_type: Literal["rotation", "additive"] = "rotation"
    slots: int = Field(16, ge=1)
    slot_dim: int = Field(4, ge=2)
    hidden_dim: int = Field(256, ge=1)
    soft_temperature: float = Field(.08, gt=0)
    lambda_sparse: float = Field(.05, ge=0)
    lambda_util: float = Field(.15, ge=0)
    lambda_decorr: float = Field(.05, ge=0)
    lambda_residual: float = Field(.05, ge=0)
    lambda_uniform: float = Field(.15, ge=0)
    lambda_balance: float = Field(.05, ge=0)
    operator: Literal["conditional", "gate_only", "static"] = "conditional"
    memory_batch: int = Field(8, ge=1)
    online_replay_steps: int = Field(16, ge=0)
    episode_replay_steps: int = Field(256, ge=0)
    replay_batch_size: int = Field(64, ge=2)
    replay_capacity: int = Field(4096, ge=2)
    replay_sampler: Literal["per", "uniform"] = "per"
    changed_sample_ratio: float | None = Field(.70, ge=0, le=1)
    active_slot_threshold: float = Field(.08, gt=0, le=2)
    per_alpha: float = Field(.6, ge=0, le=1)
    per_beta_start: float = Field(.4, ge=0, le=1)
    per_beta_end: float = Field(1., ge=0, le=1)
    learning_rate: float = Field(.005, gt=0)
    early_stop: bool = False
    warmup_steps: int = Field(16, ge=0)
    seed: int = Field(0, ge=0)

    @model_validator(mode="after")
    def schedule(self):
        if self.per_beta_start > self.per_beta_end:
            raise ValueError("PER beta must be nondecreasing")
        return self


def unit_sphere(vectors, fallback=None):
    norms = vectors.norm(dim=-1, keepdim=True)
    if fallback is None:
        fallback = torch.zeros_like(vectors)
        fallback[..., 0] = 1.
    return torch.where(norms > 1e-12, vectors / norms.clamp_min(1e-12), fallback)


def slot_similarity(left, right):
    """Pairwise mean slot cosine, identical for training and whole-node readout."""
    return left.flatten(-2) @ right.flatten(-2).transpose(-1, -2) / left.shape[-2]


def slot_logits(left, right, temperature):
    return slot_similarity(left, right) / temperature


def spherical_regularizers(z, predicted, residual, expected=None, distinct_mask=None):
    displacement = (1 - (predicted * z).sum(-1)).clamp_min(0)
    disp_sum = displacement.sum(-1)
    active_rows = disp_sum > 1e-3
    if active_rows.any():
        active_d = displacement[active_rows]
        hoyer = (active_d.sum(-1) / active_d.norm(dim=-1).clamp_min(1e-6)).mean()
    else:
        hoyer = z.new_zeros(())
    means = z.mean(0)
    slot_act = displacement.detach().mean(0)
    if float(slot_act.sum()) > 1e-6:
        weights = slot_act / slot_act.sum()
    else:
        weights = z.new_full((z.shape[-2],), 1.0 / z.shape[-2])
    utilization = (weights * means.square().sum(-1)).sum()
    centered = z - means
    cov = torch.einsum("bmd,bne->mnde", centered, centered) / len(z)
    slots = z.shape[-2]
    mask = ~torch.eye(slots, dtype=torch.bool, device=z.device)
    decorrelation = cov[mask].square().sum((-1, -2)).mean() if slots > 1 else z.new_zeros(())
    if expected is not None and distinct_mask is not None and distinct_mask.any():
        pair_sq_dist = (2.0 * slots * (1.0 - slot_similarity(expected, expected))).clamp_min(0.0)
        mask_f = distinct_mask.to(expected.dtype)
        uniformity = (torch.exp(-1.0 * pair_sq_dist) * mask_f).sum() / mask_f.sum().clamp_min(1.0)
    else:
        uniformity = z.new_zeros(())
    if slots > 1:
        disp_total = displacement.mean(0)
        balance = disp_total.square().sum() / (disp_total.sum().square() + 1e-8)
    else:
        balance = z.new_zeros(())
    return hoyer, utilization, decorrelation, residual.square().mean(), uniformity, balance


class SphericalSlotMapModel(nn.Module):
    def __init__(self, embed_dim, action_dim, cfg):
        super().__init__()
        self.cfg = cfg
        width = cfg.slots * cfg.slot_dim
        if cfg.encoder_type == "linear":
            self.projector = nn.Linear(embed_dim, width)
        else:
            self.projector = nn.Sequential(nn.Linear(embed_dim, cfg.hidden_dim), nn.GELU(),
                                           nn.Linear(cfg.hidden_dim, width))
        self.gate = None
        self.action_vector = None
        self.residual = None
        self.action_rot = None
        self.residual_rot = None
        if cfg.dynamics_type == "additive":
            self.action_vector = nn.Linear(action_dim, width)
            if cfg.operator != "static":
                self.gate = nn.Sequential(nn.Linear(width + action_dim, 128), nn.GELU(), nn.Linear(128, cfg.slots))
            if cfg.operator == "conditional":
                self.residual = nn.Sequential(nn.Linear(width + action_dim, 64), nn.GELU(), nn.Linear(64, width))
        else:
            if cfg.slot_dim == 2:
                self._rot_dim = 1
            elif cfg.slot_dim == 3:
                self._rot_dim = 3
            elif cfg.slot_dim == 4:
                self._rot_dim = 6
            else:
                self._rot_dim = (cfg.slot_dim // 2) + ((cfg.slot_dim - 1) // 2)
            rot_width = cfg.slots * self._rot_dim
            self.action_rot = nn.Linear(action_dim, rot_width, bias=False)
            nn.init.normal_(self.action_rot.weight, std=0.15)
            if cfg.operator != "static":
                self.gate = nn.Sequential(nn.Linear(width + action_dim, 128), nn.GELU(), nn.Linear(128, cfg.slots))
                nn.init.normal_(self.gate[-1].weight, std=0.02)
                nn.init.constant_(self.gate[-1].bias, 1.5)
            if cfg.operator == "conditional":
                self.residual_rot = nn.Sequential(nn.Linear(width + action_dim, 64), nn.GELU(), nn.Linear(64, rot_width))
                nn.init.zeros_(self.residual_rot[-1].weight)
                nn.init.zeros_(self.residual_rot[-1].bias)

    def encode(self, embedding):
        raw = self.projector(embedding).unflatten(-1, (self.cfg.slots, self.cfg.slot_dim))
        return unit_sphere(raw)

    def _apply_rotation(self, z, params):
        k = self.cfg.slot_dim
        c, s = params.cos(), params.sin()
        if k == 2:
            z0, z1 = z.unbind(-1)
            c0, s0 = c[..., 0], s[..., 0]
            return torch.stack((c0 * z0 - s0 * z1, s0 * z0 + c0 * z1), dim=-1)
        if k == 3:
            z0, z1, z2 = z.unbind(-1)
            a0 = c[..., 0] * z0 - s[..., 0] * z1
            a1 = s[..., 0] * z0 + c[..., 0] * z1
            b1 = c[..., 1] * a1 - s[..., 1] * z2
            b2 = s[..., 1] * a1 + c[..., 1] * z2
            w0 = c[..., 2] * a0 - s[..., 2] * b2
            w2 = s[..., 2] * a0 + c[..., 2] * b2
            return torch.stack((w0, b1, w2), dim=-1)
        if k == 4:
            z0, z1, z2, z3 = z.unbind(-1)
            a0 = c[..., 0] * z0 - s[..., 0] * z1
            a1 = s[..., 0] * z0 + c[..., 0] * z1
            a2 = c[..., 1] * z2 - s[..., 1] * z3
            a3 = s[..., 1] * z2 + c[..., 1] * z3
            b0 = c[..., 2] * a0 - s[..., 2] * a2
            b2 = s[..., 2] * a0 + c[..., 2] * a2
            b1 = c[..., 3] * a1 - s[..., 3] * a3
            b3 = s[..., 3] * a1 + c[..., 3] * a3
            w0 = c[..., 4] * b0 - s[..., 4] * b3
            w3 = s[..., 4] * b0 + c[..., 4] * b3
            w1 = c[..., 5] * b1 - s[..., 5] * b2
            w2 = s[..., 5] * b1 + c[..., 5] * b2
            return torch.stack((w0, w1, w2, w3), dim=-1)
        p = k // 2
        x1 = z[..., :2 * p]
        x_even, x_odd = x1[..., 0::2], x1[..., 1::2]
        c1, s1 = c[..., :p], s[..., :p]
        rot1 = torch.stack((c1 * x_even - s1 * x_odd, s1 * x_even + c1 * x_odd), dim=-1).flatten(-2)
        h = torch.cat((rot1, z[..., 2 * p:]), dim=-1) if 2 * p < k else rot1
        q = (k - 1) // 2
        y = h[..., 1:1 + 2 * q]
        y_even, y_odd = y[..., 0::2], y[..., 1::2]
        c2, s2 = c[..., p:p + q], s[..., p:p + q]
        rot2 = torch.stack((c2 * y_even - s2 * y_odd, s2 * y_even + c2 * y_odd), dim=-1).flatten(-2)
        return torch.cat((h[..., :1], rot2, h[..., 1 + 2 * q:]), dim=-1)

    def step(self, z, action):
        joint = torch.cat((z.flatten(-2), action), dim=-1)
        gates = self.gate(joint).sigmoid().unsqueeze(-1) if self.gate is not None else 1.
        if self.cfg.dynamics_type == "additive":
            direction = self.action_vector(action).unflatten(-1, (self.cfg.slots, self.cfg.slot_dim))
            residual = self.residual(joint).reshape_as(z) if self.residual is not None else torch.zeros_like(z)
            return unit_sphere(z + gates * (direction + residual), fallback=z), residual
        base_params = self.action_rot(action).unflatten(-1, (self.cfg.slots, self._rot_dim))
        base_next = unit_sphere(self._apply_rotation(z, gates * base_params), fallback=z)
        if self.residual_rot is not None:
            res_params = self.residual_rot(joint).unflatten(-1, (self.cfg.slots, self._rot_dim))
            predicted = unit_sphere(self._apply_rotation(z, gates * (base_params + res_params)), fallback=z)
            return predicted, predicted - base_next
        return base_next, torch.zeros_like(z)

    def objective(self, source, action, target, aliases, correction):
        z, expected = self.encode(source), self.encode(target)
        predicted, residual = self.step(z, action)
        mean_logits = slot_logits(predicted, expected, self.cfg.soft_temperature)
        mean_pos = mean_logits.masked_fill(~aliases, -torch.inf).logsumexp(-1)
        mean_nce = mean_logits.logsumexp(-1) - mean_pos
        sum_logits = mean_logits * self.cfg.slots
        sum_pos = sum_logits.masked_fill(~aliases, -torch.inf).logsumexp(-1)
        sum_nce = sum_logits.logsumexp(-1) - sum_pos
        per_slot_err = (1 - (predicted * expected).sum(-1)).clamp_min(0)
        errors = per_slot_err.mean(-1)
        losses = 0.25 * mean_nce + 0.75 * sum_nce + per_slot_err.sum(-1)
        regs = spherical_regularizers(z, predicted, residual, expected=expected, distinct_mask=~aliases)
        coefficients = (self.cfg.lambda_sparse, self.cfg.lambda_util,
                        self.cfg.lambda_decorr, self.cfg.lambda_residual,
                        self.cfg.lambda_uniform, self.cfg.lambda_balance)
        loss = (correction * losses).mean() + sum(a * b for a, b in zip(coefficients, regs))
        correct = aliases.gather(1, sum_logits.argmax(-1, keepdim=True)).flatten()
        changed = (1 - (predicted * z).sum(-1)) >= self.cfg.active_slot_threshold
        return loss, losses, errors, correct, regs, changed


@dataclass
class SphericalEdge:
    address: tuple[int, int]
    source_id: int
    target_id: int
    source: torch.Tensor
    target: torch.Tensor
    source_facts: frozenset[str]
    target_facts: frozenset[str]
    action: str
    summary: str = ""
    priority: float = 1.


def jaccard(left, right):
    return len(left & right) / len(left | right) if left or right else 0.


class SphericalReplay:
    def __init__(self, config, embed, exact_cos, exact_jaccard):
        self.cfg, self.embed = config, embed
        self.exact_cos, self.exact_jaccard = exact_cos, exact_jaccard
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(config.seed)
            self.model = SphericalSlotMapModel(embed.width, embed.width, config)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.buffer = PrioritizedTransitionBuffer(config, random.Random(config.seed))
        self.steps = 0
        self.actions = {}

    def action_vectors(self, actions):
        missing = list(dict.fromkeys(action for action in actions if action not in self.actions))
        if missing:
            self.actions.update(zip(missing, self.embed(missing)))
        return torch.stack([self.actions[action] for action in actions])

    def batch(self, rows, weights):
        source = torch.stack([row.source for row in rows])
        target = torch.stack([row.target for row in rows])
        same_facts = torch.tensor([[jaccard(a.target_facts, b.target_facts) >= self.exact_jaccard
                                   for b in rows] for a in rows], dtype=torch.bool)
        aliases = same_facts & ((target @ target.T) >= self.exact_cos)
        aliases.fill_diagonal_(True)
        return self.model.objective(source, self.action_vectors([row.action for row in rows]),
                                    target, aliases, source.new_tensor(weights))

    @torch.no_grad()
    def append(self, edge):
        if self.cfg.replay_sampler == "per":
            recent = list(islice(reversed(self.buffer.edges), self.cfg.replay_batch_size - 1))
            losses = self.batch([edge, *recent], [1.] * (len(recent) + 1))[1]
            self.buffer.prioritize(edge, float(losses[0]))
        self.buffer.edges.append(edge)

    def _sample_pool(self, pool, k, beta):
        if k <= 0 or not pool:
            return [], []
        rng = self.buffer.rng
        if self.cfg.replay_sampler == "uniform":
            selected = rng.sample(pool, k) if k <= len(pool) else rng.choices(pool, k=k)
            return selected, [1.0] * k
        weights = [max(row.priority, 1e-6) for row in pool]
        total = sum(weights)
        selected = rng.choices(pool, weights=weights, k=k)
        correction = [(len(pool) * max(row.priority, 1e-6) / total) ** -beta for row in selected]
        scale = max(correction) if correction else 1.0
        return selected, [value / scale for value in correction]

    def _sample_batch(self, beta):
        if self.cfg.changed_sample_ratio is None:
            return self.buffer.sample(beta)
        rows = list(self.buffer.edges)
        changed = [row for row in rows if row.source_facts != row.target_facts]
        selfloops = [row for row in rows if row.source_facts == row.target_facts]
        if not changed or not selfloops:
            return self.buffer.sample(beta)
        total = min(len(rows), self.cfg.replay_batch_size)
        if self.cfg.changed_sample_ratio <= 0.0:
            n_changed = 0
        elif self.cfg.changed_sample_ratio >= 1.0:
            n_changed = total
        else:
            n_changed = max(1, min(total - 1, round(total * self.cfg.changed_sample_ratio)))
        c_rows, c_w = self._sample_pool(changed, n_changed, beta)
        s_rows, s_w = self._sample_pool(selfloops, total - n_changed, beta)
        return c_rows + s_rows, c_w + s_w

    @torch.no_grad()
    def diagnostics(self, rows):
        _, losses, errors, correct, regs, displacement = self.batch(rows, [1.] * len(rows))
        source = torch.stack([row.source for row in rows])
        z = self.model.encode(source)
        action_vecs = self.action_vectors([row.action for row in rows])
        predicted, _ = self.model.step(z, action_vecs)
        disp_mag = (1 - (predicted * z).sum(-1)).clamp_min(0)
        disp_15 = disp_mag >= 0.15
        if self.model.gate is not None:
            joint = torch.cat((z.flatten(-2), action_vecs), dim=-1)
            gate_mean = float(self.model.gate(joint).sigmoid().mean())
        else:
            gate_mean = 1.0
        changed = torch.tensor([row.source_facts != row.target_facts for row in rows])
        result = {"loss": float(losses.mean()), "top1": float(correct.float().mean()),
                  "util_mean_norm": float(regs[1]), "uniformity": float(regs[4]),
                  "balance": float(regs[5]),
                  "active_slot_ratio": float(displacement.float().mean()),
                  "active_slot_ratio_15": float(disp_15.float().mean()),
                  "mean_changed_slots": float(displacement.sum(-1).float().mean()),
                  "gate_mean": gate_mean,
                  "residual_rms": math.sqrt(max(0.0, float(regs[3])))}
        if changed.any():
            chg_disp = disp_mag[changed].flatten()
            result["changed_mean_displacement"] = float(chg_disp.mean())
            result["changed_p90_displacement"] = float(torch.quantile(chg_disp, 0.9))
        else:
            result["changed_mean_displacement"] = None
            result["changed_p90_displacement"] = None
        for label, eligible in (("changed", changed), ("selfloop", ~changed)):
            result[f"{label}_count"] = int(eligible.sum())
            result[f"{label}_top1"] = float(correct[eligible].float().mean()) if eligible.any() else None
            result[f"{label}_mean_error"] = float(errors[eligible].mean()) if eligible.any() else None
        return result

    def train(self, updates, *, report=False):
        if updates == 0 or len(self.buffer.edges) < 2:
            return {}
        probe = list(islice(reversed(self.buffer.edges), self.cfg.replay_batch_size))
        before = self.diagnostics(probe)["loss"] if report else None
        accuracy_history = deque(maxlen=16)
        for i in range(updates):
            beta = self.cfg.per_beta_start + (self.cfg.per_beta_end - self.cfg.per_beta_start) * i / max(1, updates - 1)
            rows, weights = self._sample_batch(beta)
            total, _, _, accuracy, _, _ = self.batch(rows, weights)
            self.optimizer.zero_grad(set_to_none=True)
            total.backward()
            self.optimizer.step()
            self.steps += 1
            if self.cfg.replay_sampler == "per":
                with torch.no_grad():
                    losses = self.batch(rows, weights)[1]
                for row, loss in zip(rows, losses.tolist()):
                    self.buffer.prioritize(row, loss)
            if self.cfg.early_stop and report:
                accuracy_history.append(float(accuracy.float().mean()))
                if i >= 63 and min(accuracy_history) >= .995:
                    break
        if not report:
            return {}
        result = self.diagnostics(probe)
        result["loss_before"], result["loss_after"] = before, result.pop("loss")
        return {**result, "episode_replay_updates": i + 1}
