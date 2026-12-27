"""Gymnasium-style reset/step protocol over the canonical FPL Bench verifier."""
from copy import deepcopy
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import fpl_bench
from fpl_bench.environment import apply
from fpl_bench.replay import MAX_JSON_BYTES, action_from, digest, offer, require, read
from fpl_bench.verifier import evaluate_receipt
from .dataset import Dataset

MAX_ACTION_BYTES = MAX_JSON_BYTES // 4
MAX_ACTION_DEPTH = 56
MAX_ACTION_NODES = 90_000
MAX_ACTION_INT_BITS = 1024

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
    payload = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode("utf-8")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as f:
            fd = None
            f.write(payload)
    except BaseException:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _normalize(value):
    # Coerce malformed/non-JSON/oversized input into a canonical invalid
    # candidate, not a scoring exception or a repeated chance to inspect.
    try:
        stack = [(value, 0)]
        nodes = 0
        enqueued = 1
        approx_bytes = 0
        while stack:
            x, depth = stack.pop()
            nodes += 1
            if depth > MAX_ACTION_DEPTH or nodes > MAX_ACTION_NODES:
                return None
            t = type(x)
            approx_bytes += 2 + depth * 2
            if t is dict:
                n = len(x)
                if n > MAX_ACTION_NODES - enqueued or (n and depth >= MAX_ACTION_DEPTH):
                    return None
                enqueued += n
                for k, v in x.items():
                    if type(k) is not str:
                        return None
                    approx_bytes += len(k) * 6 + 4
                    if approx_bytes > MAX_ACTION_BYTES:
                        return None
                    stack.append((v, depth + 1))
            elif t is list or t is tuple:
                n = len(x)
                if n > MAX_ACTION_NODES - enqueued or (n and depth >= MAX_ACTION_DEPTH):
                    return None
                enqueued += n
                for v in x:
                    stack.append((v, depth + 1))
            elif t is str:
                approx_bytes += len(x) * 6 + 2
            elif t is int:
                if x.bit_length() > MAX_ACTION_INT_BITS:
                    return None
                approx_bytes += x.bit_length() // 3 + 2
            elif t is float:
                if not math.isfinite(x):
                    return None
                approx_bytes += 24
            elif t is bool or x is None:
                approx_bytes += 5
            else:
                return None
            if approx_bytes > MAX_ACTION_BYTES:
                return None
        encoded = json.dumps({"policy": value}, sort_keys=True, indent=2, allow_nan=False).encode("utf-8")
        if len(encoded) > MAX_ACTION_BYTES:
            return None
        def unique(pairs):
            d = {}
            for k, v in pairs:
                if k in d:
                    raise ValueError("duplicate JSON key")
                d[k] = v
            return d
        return json.loads(encoded, object_pairs_hook=unique)["policy"]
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
        if "observation_sha256" in opts:
            key = opts["observation_sha256"]
            require(type(key) is str and key in self._keys, "observation not in this split")
            if key in self._consumed:
                raise EpisodeExhausted("observation already consumed")
            if seed is not None:
                self._rng.seed(seed)
        else:
            if seed is not None:
                self._rng.seed(seed)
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
        if root.exists() or root.is_symlink():
            raise FileExistsError(f"export directory already exists: {root}")
        root.parent.mkdir(parents=True, exist_ok=True)
        # Claim destination atomically before populating; POSIX mkdir fails
        # on existing files, directories (even empty), and symlinks.
        root.mkdir(mode=0o700, exist_ok=False)
        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        visible, candidate, report = self._last
        bench_parent = str(Path(fpl_bench.__file__).resolve().parent.parent)
        root_fd = None
        try:
            root_fd = os.open(root, dir_flags)
            parent = root.parent.resolve()
            with TemporaryDirectory(prefix=".fpl-gym-export-", dir=parent) as tmp:
                stage = Path(tmp) / "episode"
                work = Path(tmp) / "work"
                stage.mkdir(mode=0o700)
                work.mkdir(mode=0o700)
                stage_fd = os.open(stage, dir_flags)
                try:
                    _write(stage / "observation.json", visible)
                    _write(stage / "candidate.json", candidate)
                    _write(stage / "report.json", report)
                    env = {
                        "PATH": "/usr/bin:/bin",
                        "HOME": str(work),
                        "TMPDIR": str(work),
                        "LANG": "C.UTF-8",
                        "PYTHONNOUSERSITE": "1",
                        "PYTHONPATH": bench_parent,
                    }
                    subprocess.run(
                        [sys.executable, "-m", "fpl_bench", "trace", "--", str(stage / "observation.json"), str(stage / "candidate.json"), str(stage / "trace.json")],
                        cwd=str(work),
                        env=env,
                        timeout=30,
                        check=True,
                    )
                    os.chmod(stage / "trace.json", 0o600)
                    trace = read(stage / "trace.json")
                    require(trace["extra"]["visible_sha256"] == digest(visible) and trace["extra"]["candidate_sha256"] == digest(candidate) and report["candidates_sha256"] == digest(candidate), "trace/report ancestry mismatch")
                    for name in ("observation.json", "candidate.json", "report.json", "trace.json"):
                        os.rename(name, name, src_dir_fd=stage_fd, dst_dir_fd=root_fd)
                finally:
                    os.close(stage_fd)
        except BaseException:
            if not root.is_symlink():
                shutil.rmtree(root, ignore_errors=True)
            raise
        finally:
            if root_fd is not None:
                try:
                    os.close(root_fd)
                except OSError:
                    pass
        return {"observation_sha256": digest(visible), "candidate_sha256": digest(candidate), "report_sha256": digest(report), "trajectory_id": trace["trajectory_id"]}

    def close(self):
        self._closed, self._active = True, False
        self._entry = self._outcome = self._last = None
