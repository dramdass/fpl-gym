"""Contextual, one-decision episodes. No model calls; Gymnasium integration is optional."""
from .dataset import Dataset
from .environment import FplGym, EpisodeExhausted, ACTION_SCHEMA

__version__ = "0.1.3"
__all__ = ["Dataset", "FplGym", "EpisodeExhausted", "ACTION_SCHEMA"]
