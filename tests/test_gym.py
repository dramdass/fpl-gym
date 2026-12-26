import json
from pathlib import Path
from tempfile import TemporaryDirectory
import shutil
import subprocess
import sys
import unittest
from fpl_bench.replay import digest, offer, read
from fpl_bench.verifier import evaluate_receipt
from fpl_gym import Dataset, FplGym, EpisodeExhausted, ACTION_SCHEMA
from fpl_gym.dataset import DATA_ROOT, BENCH_COMMIT

class GymTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = Dataset()
        cls.actions = read(DATA_ROOT / "demo-actions.json")

    def new_demo(self):
        env = FplGym(self.data)
        observation, info = env.reset(seed=2)
        return env, observation, info

    def test_dataset_disjoint_by_visible_observation(self):
        groups = [set(self.data.observations(split)) for split in ("demo", "train", "evaluation")]
        self.assertEqual(list(map(len, groups)), [1, 3, 2])
        self.assertEqual(len(set.union(*groups)), 6)
        self.assertEqual(self.data.summary()["rejected_visible_inputs"], 3)
        self.assertEqual(self.data.summary()["bench_commit"], BENCH_COMMIT)
        self.assertEqual(len(self.data.summary()["split_sha256"]), 64)

    def test_seeded_reset_deterministic_and_no_oracle_fields(self):
        left, right = FplGym(self.data, split="train"), FplGym(self.data, split="train")
        a, ai = left.reset(seed=31)
        b, bi = right.reset(seed=31)
        self.assertEqual(a, b)
        self.assertEqual(ai, bi)
        self.assertEqual(set(a), {"schema", "synthetic", "deadline", "evidence", "rules", "state", "players"})
        self.assertEqual(set(ai), {"synthetic", "split", "observation_sha256"})
        self.assertEqual(digest(a), ai["observation_sha256"])
        self.assertEqual(set(a["players"][0]), {"id", "club", "pos", "price"})
        self.assertNotIn("scores", a)
        self.assertNotIn("outcome", ai)
        self.assertNotIn("case", ai)

    def test_reset_copy_protects_frozen_evidence(self):
        env, obs, info = self.new_demo()
        obs["state"]["bank"] = 9999
        obs["players"][0]["price"] = 1
        terminal, reward, done, truncated, result = env.step(self.actions["transfer"])
        self.assertEqual(digest(terminal), info["observation_sha256"])
        self.assertEqual(reward, 46)
        self.assertEqual(result["net_points"], 46)
        self.assertTrue(done)
        self.assertFalse(truncated)

    def test_bench_exact_scoring_and_legal_invalid(self):
        visible = DATA_ROOT / "visible" / "input-1.json"
        outcome = read(DATA_ROOT / "verifier" / "case-1-base.json")
        for name, score in [("hold", 32), ("captain", 37), ("transfer", 46), ("unaffordable", None)]:
            with self.subTest(policy=name), TemporaryDirectory() as tmp:
                path = Path(tmp) / "action.json"
                path.write_text(json.dumps({"policy": self.actions[name]}))
                receipt = offer(visible, path)
                canonical = evaluate_receipt(visible, receipt, outcome)
                env, observation, _ = self.new_demo()
                legality = env.validate_action(self.actions[name])
                terminal, reward, terminated, truncated, result = env.step(self.actions[name])
                self.assertEqual(result["candidate_sha256"], digest(receipt))
                self.assertEqual(result["report_sha256"], digest(canonical))
                self.assertEqual(result["legal"], legality["legal"])
                self.assertEqual(result["net_points"], score)
                self.assertEqual(reward, score if score is not None else -100)
                self.assertEqual(terminal, observation)
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                if score is None:
                    self.assertIn("insufficient funds", result["reason"])
                    self.assertEqual(result["reward_kind"], "invalid_action_penalty")

    def test_illegal_malformed_and_repeat_rejected(self):
        env, _, _ = self.new_demo()
        self.assertFalse(env.validate_action({"bad": True})["legal"])
        _, reward, terminated, truncated, info = env.step(object())
        self.assertEqual(reward, -100)
        self.assertTrue(terminated)
        self.assertFalse(truncated)
        self.assertIsNone(info["net_points"])
        with self.assertRaises(RuntimeError): env.step(self.actions["hold"])
        with self.assertRaises(RuntimeError): env.validate_action(self.actions["hold"])
        with self.assertRaises(EpisodeExhausted): env.reset(seed=2)

    def test_one_observation_no_skip_and_no_cross_split(self):
        env = FplGym(self.data, split="train")
        with self.assertRaises(ValueError): env.reset(options={"observation_sha256": self.data.observations("evaluation")[0]})
        with self.assertRaises(ValueError): env.reset(options={"outcome": "case-1-base"})
        keys = []
        for _ in range(3):
            _, info = env.reset(seed=7)
            keys.append(info["observation_sha256"])
            with self.assertRaises(RuntimeError): env.reset(seed=7)
            env.step({})
        self.assertEqual(set(keys), set(self.data.observations("train")))
        with self.assertRaises(EpisodeExhausted): env.reset()
        with self.assertRaises(ValueError): FplGym(self.data, invalid_reward=0)

    def test_replay_export_canonical_atif_linkage(self):
        env, obs, info = self.new_demo()
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "episode"
            with self.assertRaises(RuntimeError): env.export_episode(out)
            env.step(self.actions["transfer"])
            link = env.export_episode(out)
            candidate, report, trace = [read(out / n) for n in ("candidate.json", "report.json", "trace.json")]
            self.assertEqual(trace["schema_version"], "ATIF-v1.8")
            self.assertEqual(trace["extra"]["visible_sha256"], digest(obs))
            self.assertEqual(trace["extra"]["candidate_sha256"], digest(candidate))
            self.assertEqual(report["candidates_sha256"], digest(candidate))
            self.assertEqual(link["report_sha256"], digest(report))
            self.assertEqual(report["results"]["policy"]["net"], 46)
            self.assertTrue(trace["extra"]["partial_capture"])
            self.assertNotIn("outcome_sha256", trace["extra"])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["candidate.json", "observation.json", "report.json", "trace.json"])
            with self.assertRaises(FileExistsError): env.export_episode(out)

    def test_pure_baseline_on_all_visible_groups(self):
        from fpl_gym.baseline import hold_policy
        for split in ("demo", "train", "evaluation"):
            env = FplGym(self.data, split=split)
            for _ in self.data.observations(split):
                obs, _ = env.reset(seed=2)
                action = hold_policy(obs)
                self.assertTrue(env.validate_action(action)["legal"])
                _, _, _, _, info = env.step(action)
                self.assertTrue(info["legal"])
        env, obs, _ = self.new_demo()
        self.assertEqual(env.step(hold_policy(obs))[1], 32)

    def test_fixture_and_split_tamper_rejected(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "data"
            shutil.copytree(DATA_ROOT, target)
            data = target / "visible" / "input-1.json"
            data.write_text(data.read_text() + "\n")
            with self.assertRaisesRegex(ValueError, "digest mismatch"): Dataset(target)
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "data"
            shutil.copytree(DATA_ROOT, target)
            path = target / "split-manifest.json"
            split = read(path)
            split["splits"]["evaluation"].append(split["splits"]["train"][0])
            path.write_text(json.dumps(split))
            with self.assertRaisesRegex(ValueError, "overlap"): Dataset(target)

    def test_cli_public_fixture_and_actions_schema(self):
        self.assertEqual(set(ACTION_SCHEMA["required"]), set(self.actions["hold"]))
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "episode"
            result = subprocess.run([sys.executable, "-m", "fpl_gym", "demo", "--policy", "captain", "--seed", "2", "--out", str(out)], check=True, capture_output=True, text=True)
            row = json.loads(result.stdout)
            self.assertEqual(row["reward"], 37)
            self.assertEqual(row["evaluation"]["net_points"], 37)
            self.assertTrue(row["terminated"])
            self.assertEqual(read(out / "report.json")["results"]["policy"]["net"], 37)

    def test_step_rejects_oversized_deep_and_huge_node_actions_without_crash(self):
        from fpl_bench.replay import MAX_JSON_BYTES
        deep = "leaf"
        for _ in range(75):
            deep = [deep]
        cyclic = []
        cyclic.append(cyclic)
        pathological = [
            {"junk": "x" * (MAX_JSON_BYTES + 16)},
            deep,
            [0] * 100_005,
            cyclic,
            {"nan": float("nan")},
            {"inf": float("inf")},
            {1: "a", "1": "b"},
        ]
        for idx, action in enumerate(pathological):
            with self.subTest(case=idx):
                env, obs, _ = self.new_demo()
                self.assertFalse(env.validate_action(action)["legal"])
                terminal, reward, terminated, truncated, info = env.step(action)
                self.assertEqual(terminal, obs)
                self.assertEqual(reward, -100.0)
                self.assertTrue(terminated)
                self.assertFalse(truncated)
                self.assertFalse(info["legal"])
                self.assertIsNone(info["net_points"])
                self.assertEqual(info["reward_kind"], "invalid_action_penalty")
                with TemporaryDirectory() as tmp:
                    link = env.export_episode(Path(tmp) / "ep")
                    self.assertEqual(link["observation_sha256"], digest(obs))

    def test_export_episode_sanitized_env_timeout_and_atomic_cleanup(self):
        import os
        from unittest.mock import patch
        env, _, _ = self.new_demo()
        env.step(self.actions["hold"])
        seen_kwargs = {}
        real_run = subprocess.run
        def spy_run(*args, **kwargs):
            seen_kwargs.update(kwargs)
            return real_run(*args, **kwargs)
        os.environ["FPL_GYM_SECRET_TEST"] = "must-not-leak"
        try:
            with TemporaryDirectory() as tmp:
                out = Path(tmp) / "episode"
                with patch("fpl_gym.environment.subprocess.run", side_effect=spy_run):
                    env.export_episode(out)
                self.assertEqual(seen_kwargs.get("timeout"), 30)
                self.assertNotIn("FPL_GYM_SECRET_TEST", seen_kwargs.get("env", {}))
                # Existing empty directory must also raise FileExistsError.
                empty_dir = Path(tmp) / "empty"
                empty_dir.mkdir()
                with self.assertRaises(FileExistsError):
                    env.export_episode(empty_dir)
                # Failed subprocess must leave zero partial directory/files at destination.
                failed_out = Path(tmp) / "failed-export"
                with patch("fpl_gym.environment.subprocess.run", side_effect=subprocess.TimeoutExpired(["fpl_bench"], 30)):
                    with self.assertRaises(subprocess.TimeoutExpired):
                        env.export_episode(failed_out)
                self.assertFalse(failed_out.exists())
        finally:
            os.environ.pop("FPL_GYM_SECRET_TEST", None)

    def test_dataset_single_pass_lock_coverage_demo_actions_and_semantic_dedup(self):
        from hashlib import sha256
        from unittest.mock import patch
        import fpl_gym.dataset as ds_mod

        # Single-pass read: every locked fixture file is read at most once.
        calls = {}
        real_reader = ds_mod._read_regular_bytes
        def counted(root, parts):
            key = "/".join(parts)
            calls[key] = calls.get(key, 0) + 1
            if calls[key] > 1:
                raise AssertionError(f"reread locked fixture: {key}")
            return real_reader(root, parts)
        with patch.object(ds_mod, "_read_regular_bytes", side_effect=counted):
            Dataset(DATA_ROOT)
        self.assertIn("visible/manifest.json", calls)
        self.assertIn("verifier/manifest.json", calls)
        self.assertIn("demo-actions.json", calls)

        def copy_data(tmp):
            target = Path(tmp) / "data"
            shutil.copytree(DATA_ROOT, target)
            return target

        def relock(target):
            lock_path = target / "fixture-lock.json"
            lock = read(lock_path)
            for name in list(lock["sha256"]):
                lock["sha256"][name] = sha256((target / name).read_bytes()).hexdigest()
            lock_path.write_text(json.dumps(lock, sort_keys=True, indent=2) + "\n")

        # Symlink inside dataset rejected via O_NOFOLLOW.
        with TemporaryDirectory() as tmp:
            target = copy_data(tmp)
            orig = target / "visible" / "input-1.json"
            moved = Path(tmp) / "outside.json"
            shutil.move(orig, moved)
            orig.symlink_to(moved)
            with self.assertRaises(ValueError):
                Dataset(target)

        # Missing required entries from fixture-lock.json rejected.
        for omitted in ("visible/manifest.json", "verifier/manifest.json", "demo-actions.json", "visible/input-1.json", "verifier/case-1-base.json"):
            with self.subTest(omitted=omitted), TemporaryDirectory() as tmp:
                target = copy_data(tmp)
                lock_path = target / "fixture-lock.json"
                lock = read(lock_path)
                del lock["sha256"][omitted]
                lock_path.write_text(json.dumps(lock))
                with self.assertRaisesRegex(ValueError, "fixture lock missing"):
                    Dataset(target)

        # Invalid demo-actions.json structure/keys rejected even if re-hashed in fixture-lock.json.
        for bad_demo in ({"hold": self.actions["hold"]}, {**self.actions, "hold": {"bad": True}}, {**self.actions, "extra": self.actions["hold"]}):
            with TemporaryDirectory() as tmp:
                target = copy_data(tmp)
                (target / "demo-actions.json").write_text(json.dumps(bad_demo))
                relock(target)
                with self.assertRaises(ValueError):
                    Dataset(target)

        # Semantic duplicate outcome (reordered scores + new resolved_at) rejected.
        with TemporaryDirectory() as tmp:
            target = copy_data(tmp)
            oracle_path = target / "verifier" / "manifest.json"
            oracle = read(oracle_path)
            first = oracle["cases"][0]
            alt = read(target / "verifier" / first["outcome"])
            alt["scores"].reverse()
            alt["resolved_at"] = "2027-01-05T00:00:00+00:00"
            alt_path = target / "verifier" / "case-1-dup.json"
            alt_path.write_text(json.dumps(alt, sort_keys=True))
            oracle["cases"].append({**first, "id": "case-1-dup", "outcome": "case-1-dup.json", "outcome_sha256": digest(alt)})
            oracle_path.write_text(json.dumps(oracle, sort_keys=True))
            split_path = target / "split-manifest.json"
            split = read(split_path)
            split["oracle_manifest_sha256"] = digest(oracle)
            split_path.write_text(json.dumps(split, sort_keys=True))
            lock_path = target / "fixture-lock.json"
            lock = read(lock_path)
            lock["sha256"]["verifier/case-1-dup.json"] = sha256(alt_path.read_bytes()).hexdigest()
            lock["sha256"]["verifier/manifest.json"] = sha256(oracle_path.read_bytes()).hexdigest()
            lock_path.write_text(json.dumps(lock, sort_keys=True))
            with self.assertRaisesRegex(ValueError, "duplicate outcome"):
                Dataset(target)

if __name__ == "__main__": unittest.main()
