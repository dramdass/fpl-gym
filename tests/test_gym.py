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

if __name__ == "__main__": unittest.main()
