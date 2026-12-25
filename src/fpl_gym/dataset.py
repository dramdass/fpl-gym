"""Versioned synthetic input/outcome grouping; no historical or live data."""
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from fpl_bench.replay import read, digest, require
from fpl_bench.suite import load_inputs, asset
from fpl_bench.verifier import evaluate_receipt

BENCH_COMMIT = "6db598ab58759f66ee90fc7581a5cdb9be77e4f2"
DATA_ROOT = Path(__file__).with_name("data")
SPLITS = ("demo", "train", "evaluation")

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
        lock = read(root / "fixture-lock.json")
        require(set(lock) == {"schema", "bench_commit", "sha256"} and lock["schema"] == "fpl-gym-fixtures/v1" and lock["bench_commit"] == BENCH_COMMIT, "fixture lock mismatch")
        files = lock["sha256"]
        require(type(files) is dict and files, "missing fixture digests")
        for name, expected in files.items():
            path = root / name
            require(path.resolve().is_relative_to(root.resolve()) and path.is_file(), "fixture path escapes dataset")
            require(sha256(path.read_bytes()).hexdigest() == expected, "fixture byte digest mismatch")
        visible_path = root / "visible" / "manifest.json"
        visible, eligible, rejected = load_inputs(visible_path)
        oracle = read(root / "verifier" / "manifest.json")
        split = read(root / "split-manifest.json")
        require(set(split) == {"schema", "synthetic", "bench_commit", "visible_manifest_sha256", "oracle_manifest_sha256", "splits"} and split["schema"] == "fpl-gym-split/v1" and split["synthetic"] is True and split["bench_commit"] == BENCH_COMMIT, "split schema/provenance mismatch")
        require(split["visible_manifest_sha256"] == digest(visible) and split["oracle_manifest_sha256"] == digest(oracle), "split manifest ancestry mismatch")
        groups = split["splits"]
        require(type(groups) is dict and set(groups) == set(SPLITS) and all(type(v) is list and v and all(type(k) is str for k in v) for v in groups.values()), "invalid split assignment")
        keys = [key for group in groups.values() for key in group]
        require(len(keys) == len(set(keys)) and set(keys) == set(eligible), "split overlap, omission, or rejected input")
        require(set(oracle) == {"schema", "visible_manifest_sha256", "cases"} and oracle["schema"] == "fpl-suite-oracle/v1" and oracle["visible_manifest_sha256"] == digest(visible), "oracle manifest mismatch")
        self._split_digest = digest(split)
        self._groups = {name: tuple(sorted(values)) for name, values in groups.items()}
        key_split = {key: name for name, values in self._groups.items() for key in values}
        loaded = {}
        for key, (doc, rules, state, players) in sorted(eligible.items()):
            require(digest(doc) == key, "visible input changed after validation")
            loaded[key] = (doc, rules, state, players)
        by_key = {key: [] for key in loaded}
        seen, seen_outcomes, family_splits = set(), set(), {}
        for case in sorted(oracle["cases"], key=lambda row: row["id"]):
            require(set(case) == {"id", "family", "visible_sha256", "outcome", "outcome_sha256"} and case["id"] not in seen, "invalid or duplicate oracle case")
            seen.add(case["id"])
            key = case["visible_sha256"]
            require(key in loaded, "oracle for noneligible observation")
            require(family_splits.setdefault(case["family"], key_split[key]) == key_split[key], "oracle family crosses splits")
            path = asset(root / "verifier", case["outcome"])
            doc = read(path)
            outcome_digest = digest(doc)
            require(outcome_digest == case["outcome_sha256"] and (key, outcome_digest) not in seen_outcomes, "duplicate or mismatched outcome")
            seen_outcomes.add((key, outcome_digest))
            # Upstream verifier independently validates outcome ancestry/coverage
            # even with no candidates. Do not infer or implement scoring here.
            empty_receipt = {"schema": "fpl-candidates/v1", "visible_sha256": key, "candidates": {}}
            evaluate_receipt(loaded[key][0], empty_receipt, doc)
            by_key[key].append(doc)
        require(all(by_key.values()), "eligible observation without outcome")
        self._observations = {key: _Observation(doc, rules, state, players, tuple(by_key[key])) for key, (doc, rules, state, players) in loaded.items()}
        self._demo_actions = read(root / "demo-actions.json")
        self._rejected_count = len(rejected)

    def observations(self, split: str) -> tuple[str, ...]:
        """Only eligible predeadline observation digests in one split."""
        require(split in SPLITS, "unknown split")
        return self._groups[split]

    def summary(self) -> dict:
        return {"synthetic": True, "bench_commit": BENCH_COMMIT, "split_sha256": self._split_digest, "observation_counts": {s: len(self._groups[s]) for s in SPLITS}, "rejected_visible_inputs": self._rejected_count}
