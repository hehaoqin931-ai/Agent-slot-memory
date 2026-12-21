"""Qwen3.5-0.8B LoRA SFT -> online PPO on one fixed 8x8 MiniWorld maze."""
import sys

# pyglet binds its display backend when pyglet.display is first imported, so
# headless must be requested before anything else imports MiniWorld/pyglet.
if sys.platform == "linux":
    import pyglet

    pyglet.options["headless"] = True

__all__ = ["config", "maze", "rewards", "env", "teacher", "data", "policy", "sft",
           "ppo", "evaluate", "run_primus"]
