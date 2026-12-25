"""Contextual, one-decision episodes. No model calls or Gymnasium dependency."""
from .dataset import Dataset
from .environment import FplGym, EpisodeExhausted, ACTION_SCHEMA

__version__ = "0.1.0"
__all__ = ["Dataset", "FplGym", "EpisodeExhausted", "ACTION_SCHEMA"]
