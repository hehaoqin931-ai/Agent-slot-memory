"""Seeded Crafter adapter with actor-facing RGB and HUD and no semantic map."""
from base64 import b64encode
from io import BytesIO

from PIL import Image

from ..core.schemas import CRAFTER_ACTIONS, StepObservation

VITALS = ("health", "food", "drink", "energy")


def image_b64(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return b64encode(buffer.getvalue()).decode("ascii")


class CrafterEnvWrapper:
    def __init__(self, horizon: int = 200):
        self.horizon = horizon
        self.env = None

    def reset(self, episode_id: int, seed: int | None = None) -> StepObservation:
        import crafter

        self.close()
        self.env = crafter.Env(seed=seed, length=self.horizon, reward=True)
        self.episode_id, self.step_id = episode_id, 0
        frame = self.env.reset()
        if list(self.env.action_names) != CRAFTER_ACTIONS:
            raise ValueError("Crafter action vocabulary changed")
        player = self.env._player
        return self._observation(frame, player.inventory, player.achievements, player.pos)

    def _observation(self, frame, inventory, achievements, position):
        player = self.env._player
        image = Image.fromarray(frame).convert("RGB").resize((256, 256), Image.Resampling.NEAREST)
        pos, facing = tuple(map(int, position)), tuple(map(int, player.facing))
        stats = {key: int(inventory[key]) for key in VITALS}
        inventory = {key: int(value) for key, value in inventory.items() if key not in VITALS}
        achievements = {key: int(value) for key, value in achievements.items()}
        hud = f"Position={pos} Facing={facing} Stats={stats} Inventory={inventory}"
        return StepObservation(episode_id=self.episode_id, step_id=self.step_id,
                               image_b64=image_b64(image), player_pos=pos, facing=facing,
                               stats=stats, inventory=inventory, achievements=achievements,
                               hud_summary=hud, sleeping=bool(player.sleeping),
                               legal_actions=CRAFTER_ACTIONS)

    def step(self, action_id: int):
        if not 0 <= action_id < len(CRAFTER_ACTIONS):
            raise ValueError(f"Invalid Crafter action index {action_id}")
        frame, reward, done, info = self.env.step(action_id)
        self.step_id += 1
        obs = self._observation(frame, info["inventory"], info["achievements"], info["player_pos"])
        # Avoid passing the private simulator semantic map downstream.
        return obs, float(reward), bool(done), {"discount": float(info["discount"])}

    def close(self):
        if self.env is not None:
            close = getattr(self.env, "close", None)
            if close:
                close()
            self.env = None
