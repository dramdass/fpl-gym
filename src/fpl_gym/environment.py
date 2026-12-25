"""Gymnasium-style reset/step protocol over the canonical FPL Bench verifier."""
from copy import deepcopy
import json
import math
from pathlib import Path
import random
import subprocess
import sys
from tempfile import TemporaryDirectory
from fpl_bench.environment import apply
from fpl_bench.replay import action_from, digest, offer, require, read
from fpl_bench.verifier import evaluate_receipt
from .dataset import Dataset

# A JSON contract, deliberately not a gymnasium.Space or a claim of compliance.
ACTION_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["transfers", "starters", "bench", "captain", "vice", "chip"],
    "properties": {
        "transfers": {"type": "array", "items": {"type": "array", "minItems": 2, "maxItems": 2, "items": {"type": "string", "minLength": 1}}},
        "starters": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "bench": {"type": "array", "items": {"type": "string", "minLength": 1}},
        "captain": {"type": "string", "minLength": 1}, "vice": {"type": "string", "minLength": 1},
        "chip": {"type": ["string", "null"]},
    },
}

class EpisodeExhausted(RuntimeError):
    pass


def _write(path: Path, value):
    with path.open("x") as f:
        json.dump(value, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")


def _normalize(value):
    # Coerce malformed/non-JSON input into a canonical invalid candidate, not
    # a scoring exception or a repeated chance to inspect this episode.
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError, OverflowError, RecursionError):
        return None


class FplGym:
    """One contextual bandit episode per distinct visible digest per instance.

    reset -> (predeadline observation, info)
    step -> (unchanged terminal observation, reward, terminated, truncated, info)
    Legal reward equals independently verified net points. Illegal actions
    terminate with a configurable finite protocol penalty (not fantasy points).
    """
    def __init__(self, dataset: Dataset | None = None, *, split="demo", invalid_reward=-100.0):
        self._dataset = dataset if dataset is not None else Dataset()
        self.split = split
        self._keys = self._dataset.observations(split)
        require(type(invalid_reward) in (int, float) and math.isfinite(invalid_reward) and invalid_reward < 0, "invalid reward must be finite and negative")
        self.invalid_reward = float(invalid_reward)
        self._rng = random.Random()
        self._consumed = set()
        self._active = False
        self._closed = False
        self._entry = self._outcome = self._key = self._last = None

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        if self._closed:
            raise RuntimeError("environment closed")
        if self._active:
            raise RuntimeError("one action required before reset")
        require(seed is None or type(seed) is int and seed >= 0, "seed must be a nonnegative integer")
        opts = {} if options is None else options
        require(type(opts) is dict and set(opts) <= {"observation_sha256"}, "unsupported reset options")
        available = [key for key in self._keys if key not in self._consumed]
        if not available:
            raise EpisodeExhausted("no unused observations in this split")
        if seed is not None:
            self._rng.seed(seed)
        if "observation_sha256" in opts:
            key = opts["observation_sha256"]
            require(type(key) is str and key in self._keys, "observation not in this split")
            if key in self._consumed:
                raise EpisodeExhausted("observation already consumed")
        else:
            key = available[0] if len(available) == 1 else self._rng.choice(available)
        entry = self._dataset._observations[key]
        # Resolve privately before the policy acts. Variants of a visible
        # observation remain in one split and cannot be retried in this instance.
        self._outcome = self._rng.choice(entry.outcomes)
        self._entry, self._key, self._active, self._last = entry, key, True, None
        self._consumed.add(key)
        return deepcopy(entry.document), {"synthetic": True, "split": self.split, "observation_sha256": key}

    def _require_active(self):
        if self._closed or not self._active:
            raise RuntimeError("reset required before action")

    def validate_action(self, action) -> dict:
        """Check only visible-state legality (can be used to mask actions)."""
        self._require_active()
        try:
            apply(self._entry.rules, self._entry.state, self._entry.players, action_from(_normalize(action)))
        except ValueError as e:
            return {"legal": False, "reason": str(e)}
        return {"legal": True}

    def step(self, action):
        self._require_active()
        # Consume even an illegal attempt; no second opportunity after seeing
        # a score. Evaluation errors surface rather than fabricate a reward.
        self._active = False
        candidate = _normalize(action)
        with TemporaryDirectory(prefix="fpl-gym-") as tmp:
            root = Path(tmp)
            visible, actions = root / "visible.json", root / "actions.json"
            _write(visible, self._entry.document)
            _write(actions, {"policy": candidate})
            receipt = offer(visible, actions)
            report = evaluate_receipt(self._entry.document, receipt, self._outcome)
        result = report["results"]["policy"]
        legal = result["legal"]
        net = result["net"] if legal else None
        reward = float(net) if legal else self.invalid_reward
        info = {"synthetic": True, "split": self.split, "observation_sha256": self._key,
                "legal": legal, "net_points": net, "reward_kind": "verified_net_points" if legal else "invalid_action_penalty",
                "candidate_sha256": digest(receipt), "report_sha256": digest(report)}
        if not legal:
            info["reason"] = result["reason"]
        self._last = (deepcopy(self._entry.document), receipt, report)
        return deepcopy(self._entry.document), reward, True, False, info

    def export_episode(self, directory):
        """Export post-terminal evidence, including canonical ATIF decision receipt.

        No raw oracle file is exported. The caller controls the local destination;
        sharing a receipt is separate. Refuse to overwrite an existing directory.
        """
        if self._last is None or self._active:
            raise RuntimeError("complete one episode before export")
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=False)
        visible, candidate, report = self._last
        _write(root / "observation.json", visible)
        _write(root / "candidate.json", candidate)
        _write(root / "report.json", report)
        subprocess.run([sys.executable, "-m", "fpl_bench", "trace", str(root / "observation.json"), str(root / "candidate.json"), str(root / "trace.json")], check=True)
        trace = read(root / "trace.json")
        require(trace["extra"]["visible_sha256"] == digest(visible) and trace["extra"]["candidate_sha256"] == digest(candidate) and report["candidates_sha256"] == digest(candidate), "trace/report ancestry mismatch")
        return {"observation_sha256": digest(visible), "candidate_sha256": digest(candidate), "report_sha256": digest(report), "trajectory_id": trace["trajectory_id"]}

    def close(self):
        self._closed, self._active = True, False
        self._entry = self._outcome = self._last = None
