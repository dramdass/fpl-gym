import json
import unittest
try:
    from gymnasium.utils.env_checker import check_env
except ImportError:
    check_env = None

@unittest.skipIf(check_env is None, 'install the gymnasium extra')
class TestGymnasium(unittest.TestCase):
    def test_gymnasium_checker(self):
        from fpl_gym.gymnasium_adapter import DemoEnv
        env = DemoEnv()
        check_env(env, skip_render_check=True)
        env.close()

    def test_exact_policy_rewards_and_repeatable_reset(self):
        from fpl_gym.gymnasium_adapter import DemoEnv
        env = DemoEnv()
        for action, expected in enumerate((32,37,46,-100)):
            obs, reset_info = env.reset(seed=2)
            self.assertTrue(env.observation_space.contains(obs))
            self.assertEqual(json.loads(obs)['schema'], 'fpl-visible/v1')
            self.assertEqual(set(reset_info), {'synthetic','split','observation_sha256'})
            self.assertNotIn('outcome_sha256', obs)
            end, reward, terminated, truncated, info = env.step(action)
            self.assertEqual((end,reward,terminated,truncated),(obs,float(expected),True,False))
            self.assertEqual(info['net_points'], expected if action != 3 else None)
            with self.assertRaises(RuntimeError): env.step(action)
        obs1, _ = env.reset(seed=2)
        obs2, _ = env.reset(seed=2)
        self.assertEqual(obs1, obs2)
        self.assertEqual(env.step(2)[1],46)
        env.close()

    def test_unsupported_action_cannot_be_scored(self):
        from fpl_gym.gymnasium_adapter import DemoEnv
        env = DemoEnv(); env.reset(seed=2)
        with self.assertRaises(ValueError): env.step(4)
        env.close()

    def test_bool_seed_rejected(self):
        from fpl_gym.gymnasium_adapter import DemoEnv
        env = DemoEnv()
        for bad_seed in (True, False):
            with self.assertRaises(ValueError):
                env.reset(seed=bad_seed)
        env.close()

    def test_bool_action_rejected(self):
        import numpy as np
        from fpl_gym.gymnasium_adapter import DemoEnv
        env = DemoEnv()
        env.reset(seed=2)
        for bad_action in (True, False, np.bool_(True), np.bool_(False)):
            with self.assertRaises(ValueError):
                env.step(bad_action)
        # Episode remains usable after rejected bool action.
        _, reward, terminated, _, _ = env.step(0)
        self.assertEqual((reward, terminated), (32.0, True))
        env.close()

    def test_invalid_and_falsy_options_rejected_without_mutating_rng(self):
        from fpl_gym.gymnasium_adapter import DemoEnv
        class SubDict(dict):
            pass
        env = DemoEnv()
        env.reset(seed=42, options={})
        state_before = env.np_random.bit_generator.state
        for bad_options in ([], 0, "", False, {"observation_sha256": "x"}, SubDict()):
            with self.subTest(bad_options=bad_options):
                with self.assertRaises(ValueError):
                    env.reset(seed=999, options=bad_options)
                self.assertEqual(env.np_random.bit_generator.state, state_before)
        env.close()
