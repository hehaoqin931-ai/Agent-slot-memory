"""Provide the same Summary VLM state and executed delta to the text backends."""
from dataclasses import replace

import torch

from .unified_baselines import TextMemoryAdapter


class FactCardTextMemory(TextMemoryAdapter):
    def __init__(self, name, embed, writer, config):
        self.state_embed = embed
        super().__init__(name, embed, writer, config)

    def search(self, obs, card, query, top_k):
        if self.name != "incontext_rag":
            return super().search(obs, card, query, top_k)
        self._check_cursor(obs)
        records = [record for record in self.receipts if record["card"].valid]
        if not records:
            return []
        vector = self.state_embed.encode(card)
        if query.strip():
            vector = .75 * vector + .25 * self.state_embed([query])[0]
        matrix = torch.stack([item["embedding"] for item in records])
        ranked = (matrix @ vector).argsort(descending=True, stable=True).tolist()
        # Combine one recent receipt with a same-budget semantic retrieval.
        order = list(dict.fromkeys((len(records) - 1, *ranked)))[:top_k]
        return [{"episode_id": records[i]["episode_id"], "step_id": records[i]["step_id"],
                 "action": records[i]["action"], "summary": records[i]["summary"],
                 "state_facts": records[i]["card"].normalized_facts(), "type": "observed_card"} for i in order]

    def write_and_maintain(self, feedback):
        card = feedback.next_perception
        source = feedback.prev_perception
        before = "; ".join(source.normalized_facts())
        after = "; ".join(card.normalized_facts())
        summary = (f"{feedback.verified_summary} | Before: {before} | After: {after} "
                   f"| Summary delta: {card.last_delta}")
        super().write_and_maintain(replace(feedback, verified_summary=summary))
        if self.name == "incontext_rag":
            self.receipts[-1].update(card=card, embedding=self.state_embed.encode(card))

    def rollout(self, obs, card, sequences, depth):
        results = super().rollout(obs, card, sequences, depth)
        for result in results:
            if "steps" in result:
                result["steps"] = [{key: value for key, value in row.items()
                                    if key not in {"card", "embedding"}} for row in result["steps"]]
        return results
