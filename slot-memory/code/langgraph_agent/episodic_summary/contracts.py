"""Public trace inputs and model-authored memory patches."""

from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator


Name = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,63}$")]
Description = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=240)]
Evidence = Annotated[list[str], Field(min_length=1, max_length=4)]


class StrictModel(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", allow_inf_nan=False)


class Entity(StrictModel):
    ref: Name
    kind: Name
    label: Description
    evidence: Evidence


class EntityRef(StrictModel):
    ref: Name


class Fact(StrictModel):
    subject: Name
    predicate: Name
    value: bool | int | float | Description | EntityRef
    evidence: Evidence


class Uncertainty(StrictModel):
    subject: Name
    predicate: Name
    reason: Literal["occluded", "ambiguous", "contradicted"]
    evidence: Evidence


class Attention(StrictModel):
    hypothesis: Description
    check: Description
    evidence: Evidence


class Patch(StrictModel):
    entities: list[Entity] = Field(max_length=24)
    facts: list[Fact] = Field(max_length=40)
    uncertainties: list[Uncertainty] = Field(max_length=24)
    attention: list[Attention] = Field(max_length=4)


class Observation(StrictModel):
    index: int = Field(ge=0)
    text: str = ""
    image: Path | None = None


class Receipt(StrictModel):
    action: str = Field(min_length=1)
    feedback: str = ""
    reward: float | None = None
    done: bool = False
    terminated: bool = False
    truncated: bool = False


class Trace(StrictModel):
    episode_id: str = Field(min_length=1)
    domain: Literal["scienceworld", "minigrid", "miniworld", "memory_decision", "alfworld"]
    goal: str = Field(min_length=1)
    observations: list[Observation] = Field(min_length=1)
    actions: list[Receipt]
    complete: bool = True

    @model_validator(mode="after")
    def verify_alignment(self):
        if [obs.index for obs in self.observations] != list(range(len(self.observations))):
            raise ValueError("observations must start at zero and be contiguous")
        if len(self.actions) not in {len(self.observations) - 1, len(self.observations)}:
            raise ValueError("actions must align with their before/after observations")
        if len(self.actions) == len(self.observations) and not self.complete:
            raise ValueError("an open trace cannot have an action without an after-observation")
        if any(r.done or r.terminated or r.truncated for r in self.actions[:-1]):
            raise ValueError("trajectory continues after a terminal receipt")
        if not self.complete and self.actions and (self.actions[-1].done or self.actions[-1].terminated or self.actions[-1].truncated):
            raise ValueError("a terminal receipt requires a complete trace")
        if any(not (obs.text.strip() or obs.image) for obs in self.observations):
            raise ValueError("every observation needs public text or an image")
        return self
