"""Post-action evaluation of the evidence that was actually shown to the actor."""
from dataclasses import replace
import json

from ..core.state_card_and_memory_api import MemoryObservation

from .within_seed_runner import WithinSeedContinualRunner


class SelectiveMetrics:
    def __init__(self):
        self.predicted = self.truth = self.correct = self.preserved = self.preserved_correct = 0
        self.samples = self.responded = 0

    def add(self, before, after, added, removed, kept, *, responded):
        changes = {(fact, "+") for fact in after - before} | {(fact, "-") for fact in before - after}
        prediction = {(fact, "+") for fact in added} | {(fact, "-") for fact in removed}
        preserved = before & after
        self.samples += 1
        self.responded += responded
        self.predicted += len(prediction)
        self.truth += len(changes)
        self.correct += len(changes & prediction)
        self.preserved += len(preserved)
        self.preserved_correct += len(preserved & set(kept))

    def report(self):
        precision = self.correct / self.predicted if self.predicted else None
        coverage = self.correct / self.truth if self.truth else None
        return {"samples": self.samples, "responded": self.responded, "predicted_deltas": self.predicted,
                "true_deltas": self.truth, "selective_precision": precision, "factor_coverage": coverage,
                "preservation_accuracy": self.preserved_correct / self.preserved if self.preserved else None,
                "readout_fact_f1": 2 * self.correct / (self.predicted + self.truth)
                if self.predicted or self.truth else None}


class ContinualAndProbeRunner(WithinSeedContinualRunner):
    def memory_feedback(self, feedback):
        return replace(feedback, prev_obs=MemoryObservation.from_actor(feedback.prev_obs),
                       next_obs=MemoryObservation.from_actor(feedback.next_obs))

    def episode_diagnostics(self, trajectory, rows, terminal_metrics):
        metrics = SelectiveMetrics()
        inferred_metrics = SelectiveMetrics()
        observed_responses = 0
        inferred_facts = 0
        for feedback, row in zip(trajectory, rows):
            previous, following = feedback.prev_perception, feedback.next_perception
            if not previous.valid or not following.valid:
                continue
            before, after = set(previous.normalized_facts()), set(following.normalized_facts())
            evidence = [json.loads(line) for block in row["decision"]["evidence"]
                        for line in block.split("\n")[1:-1]]
            forecast = next((entry for entry in evidence if entry.get("sequence") == [feedback.action_name]
                             and entry.get("type") in {"partial_delta", "inferred_match", "observed", "no_change"}), None)
            if forecast is None and any(feedback.action_name in entry.get("no_change_actions", ()) for entry in evidence):
                forecast = {"sequence": [feedback.action_name], "type": "no_change"}
            added, removed = (), ()
            if forecast:
                added, removed = forecast.get("added", ()), forecast.get("removed", ())
                observed_responses += int(forecast["type"] == "observed")
                inferred_facts += (len(added) + len(removed)) if forecast["type"] != "observed" else 0
            metrics.add(before, after, added, removed, (), responded=forecast is not None)
            inferred = forecast is not None and forecast["type"] != "observed"
            inferred_metrics.add(before, after, added if inferred else (), removed if inferred else (), (),
                                 responded=inferred)
        inference_report = inferred_metrics.report()
        inference_report.pop("preservation_accuracy")
        report = metrics.report()
        # Runtime measures stated deltas; preserved-factor assertions are only scored in CPU probes.
        report.pop("preservation_accuracy")
        return {"summary_terminal": {"requests": terminal_metrics.requests,
                                      "parse_failures": terminal_metrics.parse_failures},
                "selective_readout": {**report, "observed_responses": observed_responses,
                                      "inferred_facts": inferred_facts, "inferred_only": inference_report}}
