"""Versioned synthetic input/outcome grouping; no historical or live data."""
from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import stat
from fpl_bench.replay import MAX_JSON_BYTES, action_from, digest, parse_visible, require
from fpl_bench.verifier import evaluate_receipt

try:
    from fpl_bench.verifier import validate_outcome as _validate_outcome
except ImportError:
    _validate_outcome = None

BENCH_COMMIT = "a0c9e8490273ffaff0568e86b155a4bebc3f0155"
DATA_ROOT = Path(__file__).with_name("data")
SPLITS = ("demo", "train", "evaluation")
DEMO_POLICIES = ("hold", "captain", "transfer", "unaffordable")
MAX_LOCK_FILES = 2500
MAX_LOCK_TOTAL_BYTES = 64 * 1024 * 1024


def _read_regular_bytes(root: Path, parts: tuple[str, ...]) -> bytes:
    require(bool(parts) and all(isinstance(p, str) and p and p not in (".", "..") and "/" not in p and "\\" not in p for p in parts), "fixture path escapes dataset")
    dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    nofollow = getattr(os, "O_NOFOLLOW", 0)
    nonblock = getattr(os, "O_NONBLOCK", 0)
    cur_fd = None
    try:
        cur_fd = os.open(root, dir_flags)
        for segment in parts[:-1]:
            next_fd = os.open(segment, dir_flags | nofollow, dir_fd=cur_fd)
            os.close(cur_fd)
            cur_fd = next_fd
        fd = os.open(parts[-1], os.O_RDONLY | nofollow | nonblock, dir_fd=cur_fd)
        try:
            require(stat.S_ISREG(os.fstat(fd).st_mode), "expected regular fixture file")
        except BaseException:
            os.close(fd)
            raise
        with os.fdopen(fd, "rb") as f:
            data = f.read(MAX_JSON_BYTES + 1)
    except OSError as e:
        raise ValueError("unreadable or non-regular fixture file") from e
    finally:
        if cur_fd is not None:
            try:
                os.close(cur_fd)
            except OSError:
                pass
    require(len(data) <= MAX_JSON_BYTES, "fixture exceeds byte limit")
    return data


def _parse_json_bytes(data: bytes):
    def unique(pairs):
        d = {}
        for k, v in pairs:
            require(k not in d, "duplicate JSON key")
            d[k] = v
        return d

    def finite(s):
        v = float(s)
        require(math.isfinite(v), "nonfinite JSON")
        return v

    require(len(data) <= MAX_JSON_BYTES, "JSON exceeds byte limit")
    try:
        result = json.loads(
            data,
            object_pairs_hook=unique,
            parse_float=finite,
            parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")),
        )
        stack = [(result, 0)]
        nodes = 0
        while stack:
            x, depth = stack.pop()
            nodes += 1
            require(depth <= 64 and nodes <= 100000, "JSON exceeds nesting/node limit")
            if isinstance(x, dict):
                stack.extend((v, depth + 1) for v in x.values())
            elif isinstance(x, list):
                stack.extend((v, depth + 1) for v in x)
        return result
    except (UnicodeError, RecursionError) as e:
        raise ValueError("unreadable, non-regular or deeply nested JSON") from e


def _basename(name: object) -> str:
    require(isinstance(name, str) and bool(name) and Path(name).name == name and name not in (".", "..") and "/" not in name and "\\" not in name, "asset must be basename")
    return name


@dataclass(frozen=True)
class _Observation:
    document: dict
    rules: object
    state: object
    players: dict
    outcomes: tuple[dict, ...]


class Dataset:
    """Validate exact public fixture ancestry and disjoint observation groups.

    The evaluator owns this object. It is not an adversarial sandbox. Only pass
    observations returned from reset to a policy; never pass Dataset to it.
    """
    def __init__(self, root: Path | None = None):
        root = Path(root) if root is not None else DATA_ROOT
        lock = _parse_json_bytes(_read_regular_bytes(root, ("fixture-lock.json",)))
        require(isinstance(lock, dict) and set(lock) == {"schema", "bench_commit", "sha256"} and lock["schema"] == "fpl-gym-fixtures/v1" and lock["bench_commit"] == BENCH_COMMIT, "fixture lock mismatch")
        files = lock["sha256"]
        require(type(files) is dict and 1 <= len(files) <= MAX_LOCK_FILES, "missing or excessive fixture digests")
        locked_bytes = {}
        total_bytes = 0
        for name, expected in files.items():
            require(isinstance(name, str) and isinstance(expected, str) and re.fullmatch(r"[a-f0-9]{64}", expected), "invalid fixture digest entry")
            parts = tuple(name.split("/"))
            require(bool(parts) and all(p and p not in (".", "..") and "\\" not in p for p in parts), "fixture path escapes dataset")
            raw = _read_regular_bytes(root, parts)
            total_bytes += len(raw)
            require(total_bytes <= MAX_LOCK_TOTAL_BYTES, "fixture dataset exceeds total byte limit")
            require(sha256(raw).hexdigest() == expected, "fixture byte digest mismatch")
            locked_bytes[name] = raw
        for required_file in ("visible/manifest.json", "verifier/manifest.json", "demo-actions.json", "split-manifest.json"):
            require(required_file in locked_bytes, "fixture lock missing required file")
        visible = _parse_json_bytes(locked_bytes["visible/manifest.json"])
        require(isinstance(visible, dict) and set(visible) == {"schema", "inputs"} and visible["schema"] == "fpl-suite-visible/v1" and isinstance(visible["inputs"], list) and 1 <= len(visible["inputs"]) <= 256, "invalid visible manifest")
        seen_inputs, eligible, rejected = set(), {}, {}
        for row in visible["inputs"]:
            require(isinstance(row, dict) and set(row) == {"id", "file", "sha256"} and isinstance(row["id"], str) and row["id"] and row["id"] not in seen_inputs, "duplicate/invalid input")
            seen_inputs.add(row["id"])
            rel = f"visible/{_basename(row['file'])}"
            require(rel in locked_bytes, "fixture lock missing visible input")
            doc = _parse_json_bytes(locked_bytes[rel])
            require(digest(doc) == row["sha256"], "visible input manifest mismatch")
            try:
                doc, rules, state, players = parse_visible(doc)
            except ValueError as e:
                rejected[row["id"]] = str(e)
                continue
            key = digest(doc)
            require(key not in eligible, "duplicate visible digest")
            eligible[key] = (doc, rules, state, players)
        oracle = _parse_json_bytes(locked_bytes["verifier/manifest.json"])
        split = _parse_json_bytes(locked_bytes["split-manifest.json"])
        require(isinstance(split, dict) and set(split) == {"schema", "synthetic", "bench_commit", "visible_manifest_sha256", "oracle_manifest_sha256", "splits"} and split["schema"] == "fpl-gym-split/v1" and split["synthetic"] is True and split["bench_commit"] == BENCH_COMMIT, "split schema/provenance mismatch")
        require(split["visible_manifest_sha256"] == digest(visible) and split["oracle_manifest_sha256"] == digest(oracle), "split manifest ancestry mismatch")
        groups = split["splits"]
        require(type(groups) is dict and set(groups) == set(SPLITS) and all(type(v) is list and v and all(type(k) is str for k in v) for v in groups.values()), "invalid split assignment")
        keys = [key for group in groups.values() for key in group]
        require(len(keys) == len(set(keys)) and set(keys) == set(eligible), "split overlap, omission, or rejected input")
        require(isinstance(oracle, dict) and set(oracle) == {"schema", "visible_manifest_sha256", "cases"} and oracle["schema"] == "fpl-suite-oracle/v1" and oracle["visible_manifest_sha256"] == digest(visible) and isinstance(oracle["cases"], list) and 1 <= len(oracle["cases"]) <= 2048, "oracle manifest mismatch")
        self._split_digest = digest(split)
        self._groups = {name: tuple(sorted(values)) for name, values in groups.items()}
        key_split = {key: name for name, values in self._groups.items() for key in values}
        loaded = {}
        for key, (doc, rules, state, players) in sorted(eligible.items()):
            require(digest(doc) == key, "visible input changed after validation")
            loaded[key] = (doc, rules, state, players)
        by_key = {key: [] for key in loaded}
        seen, seen_outcomes, family_splits = set(), set(), {}
        for case in oracle["cases"]:
            require(isinstance(case, dict) and set(case) == {"id", "family", "visible_sha256", "outcome", "outcome_sha256"} and all(isinstance(case[k], str) and case[k] for k in ("id", "family", "visible_sha256", "outcome", "outcome_sha256")), "invalid or duplicate oracle case")
        for case in sorted(oracle["cases"], key=lambda row: row["id"]):
            require(case["id"] not in seen, "invalid or duplicate oracle case")
            seen.add(case["id"])
            key = case["visible_sha256"]
            require(key in loaded, "oracle for noneligible observation")
            require(family_splits.setdefault(case["family"], key_split[key]) == key_split[key], "oracle family crosses splits")
            rel = f"verifier/{_basename(case['outcome'])}"
            require(rel in locked_bytes, "fixture lock missing oracle outcome")
            doc = _parse_json_bytes(locked_bytes[rel])
            outcome_digest = digest(doc)
            require(outcome_digest == case["outcome_sha256"], "mismatched outcome digest")
            # Upstream verifier independently validates outcome ancestry/coverage.
            # Do not infer or implement scoring here.
            if _validate_outcome is not None:
                _validate_outcome(loaded[key][0], doc)
            else:
                empty_receipt = {"schema": "fpl-candidates/v1", "visible_sha256": key, "candidates": {}}
                evaluate_receipt(loaded[key][0], empty_receipt, doc)
            label_digest = digest(sorted(doc["scores"], key=lambda r: r["id"]))
            require((key, label_digest) not in seen_outcomes, "duplicate outcome for observation")
            seen_outcomes.add((key, label_digest))
            by_key[key].append(doc)
        require(all(by_key.values()), "eligible observation without outcome")
        self._observations = {key: _Observation(doc, rules, state, players, tuple(by_key[key])) for key, (doc, rules, state, players) in loaded.items()}
        demo_actions = _parse_json_bytes(locked_bytes["demo-actions.json"])
        require(isinstance(demo_actions, dict) and set(demo_actions) == set(DEMO_POLICIES), "invalid demo actions")
        for action in demo_actions.values():
            action_from(action)
        self._demo_actions = demo_actions
        self._rejected_count = len(rejected)

    def observations(self, split: str) -> tuple[str, ...]:
        """Only eligible predeadline observation digests in one split."""
        require(split in SPLITS, "unknown split")
        return self._groups[split]

    def summary(self) -> dict:
        return {"synthetic": True, "bench_commit": BENCH_COMMIT, "split_sha256": self._split_digest, "observation_counts": {s: len(self._groups[s]) for s in SPLITS}, "rejected_visible_inputs": self._rejected_count}
