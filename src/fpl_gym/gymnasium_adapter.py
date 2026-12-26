"""Optional Gymnasium adapter for the four fixed public demo actions only."""
import json
import string
from copy import deepcopy
import gymnasium as gym
from gymnasium import spaces
import numpy as np
from .dataset import Dataset
from .environment import FplGym

POLICIES = ('hold', 'captain', 'transfer', 'unaffordable')


def _is_bool_like(value):
    if isinstance(value, bool):
        return True
    dtype = getattr(value, 'dtype', None)
    if getattr(dtype, 'kind', None) == 'b':
        return True
    if hasattr(value, 'item') and getattr(value, 'ndim', 0) == 0:
        try:
            return isinstance(value.item(), bool)
        except (TypeError, ValueError):
            return False
    return False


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
        text = json.dumps(observation, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)
        if not self.observation_space.contains(text):
            raise ValueError('predeadline observation outside adapter text space')
        return text

    def reset(self, *, seed=None, options=None):
        if seed is not None and (
            _is_bool_like(seed)
            or not isinstance(seed, (int, np.integer))
            or int(seed) < 0
        ):
            raise ValueError('seed must be a nonnegative integer')
        if options is not None and not (type(options) is dict and not options):
            raise ValueError('demo adapter has no reset options')
        seed_int = None if seed is None else int(seed)
        super().reset(seed=seed_int)
        # Gymnasium expects repeatable resets, including abandoned episodes.
        # Only this public demo creates a fresh core for each reset; the core
        # evaluator itself still forbids repeat or abandoned decisions.
        new_core = FplGym(self._dataset, split='demo')
        try:
            episode_seed = seed_int if seed_int is not None else int(self.np_random.integers(0, 2**63))
            observation, info = new_core.reset(seed=episode_seed)
            encoded = self._encode(observation)
        except BaseException:
            new_core.close()
            raise
        old_core = self._core
        self._core = new_core
        if old_core is not None:
            old_core.close()
        return encoded, info

    def step(self, action):
        if self._core is None:
            raise RuntimeError('reset required before action')
        if _is_bool_like(action):
            raise ValueError('action must not be a boolean')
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
