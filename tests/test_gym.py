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
        from hashlib import sha256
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
            # Untracked split-manifest tamper fails fixture lock digest check first.
            with self.assertRaisesRegex(ValueError, "digest mismatch"): Dataset(target)
            # Even if re-hashed in fixture-lock.json, split overlap is still rejected.
            lock_path = target / "fixture-lock.json"
            lock = read(lock_path)
            lock["sha256"]["split-manifest.json"] = sha256(path.read_bytes()).hexdigest()
            lock_path.write_text(json.dumps(lock, sort_keys=True))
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
        self.assertIn("fixture-lock.json", calls)
        self.assertIn("split-manifest.json", calls)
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

        # Symlink inside dataset rejected via O_NOFOLLOW (including lock and split manifests).
        for rel_link in ("visible/input-1.json", "fixture-lock.json", "split-manifest.json"):
            with self.subTest(symlink=rel_link), TemporaryDirectory() as tmp:
                target = copy_data(tmp)
                orig = target / rel_link
                moved = Path(tmp) / "outside.json"
                shutil.move(orig, moved)
                orig.symlink_to(moved)
                with self.assertRaises(ValueError):
                    Dataset(target)

        # Missing required entries from fixture-lock.json rejected.
        for omitted in ("visible/manifest.json", "verifier/manifest.json", "demo-actions.json", "split-manifest.json", "visible/input-1.json", "verifier/case-1-base.json"):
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
            lock["sha256"]["split-manifest.json"] = sha256(split_path.read_bytes()).hexdigest()
            lock_path.write_text(json.dumps(lock, sort_keys=True))
            with self.assertRaisesRegex(ValueError, "duplicate outcome"):
                Dataset(target)

    def test_normalize_rejects_dos_subclasses_bigints_and_escape_expansion(self):
        import time
        from fpl_gym.environment import _normalize
        class SubDict(dict): pass
        class SubList(list): pass
        class SubTuple(tuple): pass
        class SubStr(str): pass
        class SubInt(int): pass
        class SubFloat(float): pass
        # Huge flat container rejected in O(1) before pushing children.
        t0 = time.monotonic()
        self.assertIsNone(_normalize([0] * 5_000_000))
        self.assertLess(time.monotonic() - t0, 0.5)
        # Multi-branch container exceeding MAX_ACTION_NODES rejected.
        self.assertIsNone(_normalize([[0] * 50_000, [0] * 50_000]))
        # Exponential DAG rejected quickly.
        dag = ["x"]
        for _ in range(30):
            dag = [dag, dag]
        t0 = time.monotonic()
        self.assertIsNone(_normalize(dag))
        self.assertLess(time.monotonic() - t0, 1.0)
        # Huge int bit-length rejected without string conversion blowup.
        self.assertIsNone(_normalize({"n": 1 << 2000}))
        self.assertIsNone(_normalize({"n": -(1 << 2000)}))
        # Control-char escape expansion (\u0000 -> 6 bytes each) rejected before json.dumps.
        self.assertIsNone(_normalize({"s": "\x00" * 100_000}))
        # Subclasses rejected (exact built-in types only).
        for sub in (SubDict(a=1), SubList([1]), SubTuple((1,)), SubStr("x"), SubInt(1), SubFloat(1.0), {SubStr("k"): 1}):
            self.assertIsNone(_normalize(sub))
        # Valid tuple/dict action normalizes cleanly.
        norm = _normalize({**self.actions["hold"], "starters": tuple(self.actions["hold"]["starters"])})
        self.assertEqual(norm, self.actions["hold"])

    def test_reset_rejected_observation_does_not_mutate_rng(self):
        a, b = FplGym(self.data, split="train"), FplGym(self.data, split="train")
        obs_a1, info_a1 = a.reset(seed=11)
        obs_b1, info_b1 = b.reset(seed=11)
        self.assertEqual(obs_a1, obs_b1)
        a.step(self.actions["hold"])
        b.step(self.actions["hold"])
        consumed_key = info_a1["observation_sha256"]
        # Rejected resets with a new seed must NOT reseed a._rng.
        with self.assertRaises(ValueError):
            a.reset(seed=999, options={"observation_sha256": "not-in-split"})
        with self.assertRaises(ValueError):
            a.reset(seed=999, options={"observation_sha256": 12345})
        with self.assertRaises(EpisodeExhausted):
            a.reset(seed=999, options={"observation_sha256": consumed_key})
        self.assertEqual(a._rng.getstate(), b._rng.getstate())
        obs_a2, info_a2 = a.reset()
        obs_b2, info_b2 = b.reset()
        self.assertEqual((obs_a2, info_a2), (obs_b2, info_b2))

    def test_export_episode_atomic_claim_and_symlink_protection(self):
        import stat
        env, _, _ = self.new_demo()
        env.step(self.actions["hold"])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            # Dangling symlink rejected without creating target.
            target = root / "target-dir"
            link = root / "link-dir"
            link.symlink_to(target)
            with self.assertRaises(FileExistsError):
                env.export_episode(link)
            self.assertFalse(target.exists())
            # Existing empty dir is rejected and preserved untouched.
            empty = root / "empty-dir"
            empty.mkdir()
            with self.assertRaises(FileExistsError):
                env.export_episode(empty)
            self.assertTrue(empty.is_dir())
            # Successful export uses private 0o700 directory permissions.
            out = root / "exported"
            env.export_episode(out)
            self.assertEqual(stat.S_IMODE(out.stat().st_mode), 0o700)

    def test_baseline_stdio_hardening(self):
        from fpl_bench.replay import MAX_JSON_BYTES
        from fpl_gym.baseline import hold_policy
        env, obs, info = self.new_demo()
        key = info["observation_sha256"]
        valid_bundle = {"schema": "fpl-policy-inputs/v1", "manifest_sha256": "synthetic", "observations": {key: obs}}
        proc = subprocess.run(
            [sys.executable, "-m", "fpl_gym.baseline"],
            input=json.dumps(valid_bundle).encode("utf-8"),
            capture_output=True,
            check=True,
        )
        out = json.loads(proc.stdout.decode("utf-8"))
        self.assertEqual(out, {"schema": "fpl-policies/v1", "policies": {"hold442": {key: hold_policy(obs)}}})
        # Reject oversized, duplicate keys, nonfinite, extra bundle keys, digest mismatch.
        bad_payloads = [
            b" " * (MAX_JSON_BYTES + 1),
            b'{"schema":"fpl-policy-inputs/v1","schema":"fpl-policy-inputs/v1","manifest_sha256":"x","observations":{}}',
            b'{"schema":"fpl-policy-inputs/v1","manifest_sha256":"x","observations":{},"extra":NaN}',
            json.dumps({**valid_bundle, "outcomes": {}}).encode("utf-8"),
            json.dumps({"schema": "fpl-policy-inputs/v1", "observations": {key: obs}}).encode("utf-8"),
            json.dumps({"schema": "fpl-policy-inputs/v1", "manifest_sha256": "x", "observations": {"0" * 64: obs}}).encode("utf-8"),
        ]
        for idx, payload in enumerate(bad_payloads):
            with self.subTest(bad_case=idx):
                proc = subprocess.run([sys.executable, "-m", "fpl_gym.baseline"], input=payload, capture_output=True)
                self.assertNotEqual(proc.returncode, 0)

    def test_wave3_dataset_aggregate_file_count_and_total_byte_caps(self):
        from unittest.mock import patch
        import fpl_gym.dataset as ds_mod
        # Entry-count cap (> MAX_LOCK_FILES rejected before reading files).
        with TemporaryDirectory() as tmp:
            target = Path(tmp) / "data"
            shutil.copytree(DATA_ROOT, target)
            lock_path = target / "fixture-lock.json"
            lock = read(lock_path)
            for i in range(ds_mod.MAX_LOCK_FILES + 1):
                lock["sha256"][f"extra/f{i}.json"] = "0" * 64
            lock_path.write_text(json.dumps(lock))
            with self.assertRaisesRegex(ValueError, "excessive"):
                Dataset(target)
        # Aggregate total-byte cap (> MAX_LOCK_TOTAL_BYTES rejected inside loading loop).
        with patch.object(ds_mod, "MAX_LOCK_TOTAL_BYTES", 1024):
            with self.assertRaisesRegex(ValueError, "total byte limit"):
                Dataset(DATA_ROOT)

    def test_wave3_export_episode_trace_permissions_and_dir_fd_rename(self):
        import os, stat
        from unittest.mock import patch
        env, _, _ = self.new_demo()
        env.step(self.actions["hold"])
        seen_renames = []
        real_rename = os.rename
        def spy_rename(src, dst, *, src_dir_fd=None, dst_dir_fd=None):
            seen_renames.append((src, dst, src_dir_fd is not None, dst_dir_fd is not None))
            return real_rename(src, dst, src_dir_fd=src_dir_fd, dst_dir_fd=dst_dir_fd)
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "exported"
            with patch("fpl_gym.environment.os.rename", side_effect=spy_rename):
                env.export_episode(out)
            self.assertEqual(len(seen_renames), 4)
            self.assertTrue(all(has_src and has_dst for _, _, has_src, has_dst in seen_renames))
            for name in ("observation.json", "candidate.json", "report.json", "trace.json"):
                self.assertEqual(stat.S_IMODE((out / name).stat().st_mode), 0o600, name)

    def test_wave3_baseline_hold_policy_squad_validation_and_player_cap(self):
        from copy import deepcopy
        from fpl_gym.baseline import hold_policy
        env, obs, _ = self.new_demo()
        # Valid 15-player 2-5-5-3 squad works.
        self.assertEqual(len(hold_policy(obs)["starters"]), 11)
        # > 1000 players rejected.
        too_many = deepcopy(obs)
        too_many["players"] = [*too_many["players"], *[{"id": f"x{i}", "club": "c", "pos": "MID", "price": 50} for i in range(1001)]]
        with self.assertRaises(ValueError):
            hold_policy(too_many)
        # != 15 squad players rejected (e.g. 14 or 16).
        short_squad = deepcopy(obs)
        short_squad["state"]["squad"].pop()
        with self.assertRaises(ValueError):
            hold_policy(short_squad)
        long_squad = deepcopy(obs)
        long_squad["state"]["squad"].append({"id": "p16", "purchase": 55})
        with self.assertRaises(ValueError):
            hold_policy(long_squad)
        # Wrong position quotas (15 players but 1 GK / 6 DEF instead of 2 GK / 5 DEF) rejected.
        bad_quota = deepcopy(obs)
        for p in bad_quota["players"]:
            if p["id"] == "p02":
                p["pos"] = "DEF"
        with self.assertRaises(ValueError):
            hold_policy(bad_quota)

    def test_export_episode_allows_dash_prefixed_relative_path(self):
        import os
        from unittest.mock import patch

        env, obs, _ = self.new_demo()
        env.step(self.actions["transfer"])
        seen_cmds = []
        real_run = subprocess.run

        def spy_run(cmd, *args, **kwargs):
            seen_cmds.append(list(cmd))
            return real_run(cmd, *args, **kwargs)

        with TemporaryDirectory() as tmp:
            old_cwd = os.getcwd()
            try:
                os.chdir(tmp)
                for rel in ("-dash-parent/episode", "-dash-episode"):
                    with self.subTest(rel=rel):
                        seen_cmds.clear()
                        with patch("fpl_gym.environment.subprocess.run", side_effect=spy_run):
                            link = env.export_episode(rel)
                        self.assertEqual(len(seen_cmds), 1)
                        cmd = seen_cmds[0]
                        self.assertEqual(cmd[:4], [sys.executable, "-m", "fpl_bench", "trace"])
                        self.assertEqual(cmd[4], "--")
                        for arg in cmd[5:]:
                            self.assertTrue(Path(arg).is_absolute(), arg)
                        out = Path(tmp) / rel
                        self.assertEqual(link["observation_sha256"], digest(obs))
                        self.assertEqual(read(out / "report.json")["results"]["policy"]["net"], 46)
                        self.assertEqual(
                            sorted(p.name for p in out.iterdir()),
                            ["candidate.json", "observation.json", "report.json", "trace.json"],
                        )
            finally:
                os.chdir(old_cwd)

if __name__ == "__main__": unittest.main()
