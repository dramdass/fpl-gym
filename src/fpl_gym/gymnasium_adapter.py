"""Optional Gymnasium adapter for the four fixed public demo actions only."""
import json
import string
from copy import deepcopy
import gymnasium as gym
from gymnasium import spaces
from .dataset import Dataset
from .environment import FplGym

POLICIES = ('hold', 'captain', 'transfer', 'unaffordable')


class DemoEnv(gym.Env):
    """A replayable public toy, not the full lineup/action or blind evaluation API.

    The observation is canonical JSON text; use a text policy or explicit feature
    encoder. Discrete choices select fixed published actions, not a planner.
    """
    metadata = {'render_modes': []}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(len(POLICIES))
        self.observation_space = spaces.Text(min_length=1, max_length=16384,
                                             charset=string.printable)
        self._dataset = Dataset()
        self._core = None

    def _encode(self, observation):
        text = json.dumps(observation, sort_keys=True, separators=(',', ':'), ensure_ascii=True)
        if not self.observation_space.contains(text):
            raise ValueError('predeadline observation outside adapter text space')
        return text

    def reset(self, *, seed=None, options=None):
        if isinstance(seed, bool) or (hasattr(seed, 'item') and isinstance(seed.item(), bool)):
            raise ValueError('seed must be a nonnegative integer')
        super().reset(seed=seed)
        if options:
            raise ValueError('demo adapter has no reset options')
        # Gymnasium expects repeatable resets, including abandoned episodes.
        # Only this public demo creates a fresh core for each reset; the core
        # evaluator itself still forbids repeat or abandoned decisions.
        if self._core is not None:
            self._core.close()
        self._core = FplGym(self._dataset, split='demo')
        episode_seed = int(seed) if seed is not None else int(self.np_random.integers(0, 2**63))
        observation, info = self._core.reset(seed=episode_seed)
        return self._encode(observation), info

    def step(self, action):
        if self._core is None:
            raise RuntimeError('reset required before action')
        if not self.action_space.contains(action):
            raise ValueError('action outside Discrete(4)')
        observation, reward, terminated, truncated, info = self._core.step(
            deepcopy(self._dataset._demo_actions[POLICIES[int(action)]]))
        return self._encode(observation), reward, terminated, truncated, info

    def export_episode(self, directory):
        if self._core is None:
            raise RuntimeError('complete one episode before export')
        return self._core.export_episode(directory)

    def close(self):
        if self._core is not None:
            self._core.close()
            self._core = None
