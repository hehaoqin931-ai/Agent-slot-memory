from abc import ABC, abstractmethod
import re


class MemoryBackend(ABC):
    @abstractmethod
    def recall(self, obs, current_subgoal, top_k=6): ...

    @abstractmethod
    def write_and_maintain(self, feedback): ...

    @abstractmethod
    def on_episode_end(self, episode_id, trajectory, final_metrics): ...

    @abstractmethod
    def reset(self, clear_semantic=False): ...

    @abstractmethod
    def save(self, path): ...

    @abstractmethod
    def load(self, path): ...


def count_tokens(text):
    """Common UTF-8 byte estimator specified in the protocol."""
    return (len(text.encode("utf-8")) + 3) // 4


def fit_lines(lines, budget, counter=count_tokens):
    kept = []
    for line in lines:
        candidate = "\n".join([*kept, line])
        if counter(candidate) <= budget:
            kept.append(line)
    return "\n".join(kept)


def terms(text):
    return set(re.findall(r"[\w]+", text.casefold().replace("_", " ")))
