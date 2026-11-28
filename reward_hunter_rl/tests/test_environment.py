import unittest

import numpy as np
import torch
from torch import nn

from agents import load_compatible_weights
from environment import OBSERVATION_LAYOUT_VERSION, RewardHunterEnv


class RewardHunterEnvironmentTests(unittest.TestCase):
    def test_difficulty_controls_environment_features(self):
        level1 = RewardHunterEnv(seed=1, difficulty=1)
        level1.reset()
        self.assertEqual(level1.obstacles, [])
        self.assertEqual(level1.spike_balls, [])
        self.assertFalse(level1.treasure_available)

        level2 = RewardHunterEnv(seed=1, difficulty=2)
        level2.reset()
        self.assertTrue(level2.obstacles)
        self.assertEqual(level2.spike_balls, [])
        self.assertTrue(level2.treasure_available)

        level3 = RewardHunterEnv(seed=1, difficulty=3)
        level3.reset()
        self.assertTrue(level3.spike_balls)
        self.assertTrue(level3.treasure_available)

    def test_spiked_ball_hit_removes_one_health_point(self):
        env = RewardHunterEnv(seed=1)
        env.obstacles = []
        spike = env.spike_balls[0]
        env.agent_pos[:] = (spike[0], spike[1] + 24)
        env.agent_vel[:] = 0
        env.grounded = False

        _, _, _, _, info = env.step(np.zeros(2, dtype=np.float32))

        self.assertTrue(info["hit_spike"])
        self.assertEqual(info["health"], env.max_health - 1)

    def test_only_third_spiked_ball_hit_restarts_from_the_left(self):
        env = RewardHunterEnv(seed=12)
        env.obstacles = []
        spike = np.array([400.0, env.ground_y - 48], dtype=np.float32)
        env.spike_balls = [spike]

        for expected_health in (2, 1):
            env.agent_pos[:] = (spike[0], spike[1] + 24)
            env.agent_vel[:] = 0
            env.grounded = False
            env.spike_invulnerability_timer = 0
            _, _, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
            self.assertFalse(terminated)
            self.assertEqual(info["health"], expected_health)
            self.assertGreater(env.agent_pos[0], env.width * 0.12 + 100)

        env.agent_pos[:] = (spike[0], spike[1] + 24)
        env.agent_vel[:] = 0
        env.grounded = False
        env.spike_invulnerability_timer = 0
        _, _, terminated, _, info = env.step(np.zeros(2, dtype=np.float32))
        self.assertTrue(terminated)
        self.assertEqual(info["health"], 0)
        self.assertAlmostEqual(float(env.agent_pos[0]), env.width * 0.12)

    def test_obstacles_and_falls_do_not_remove_health(self):
        env = RewardHunterEnv(seed=11)
        env.spike_balls = []
        env.obstacles = [{
            "x": 200.0, "width": 40.0, "height": 40.0, "kind": 1,
        }]
        env.agent_pos[:] = (220.0, env.ground_y - 20.0)
        env.agent_vel[:] = 0
        env.grounded = False

        _, _, _, _, obstacle_info = env.step(np.zeros(2, dtype=np.float32))
        self.assertTrue(obstacle_info["hit_obstacle"])
        self.assertEqual(obstacle_info["health"], env.max_health)
        self.assertNotEqual(float(env.agent_pos[0]), env.width * 0.12)

        env.obstacles = []
        env.agent_pos[1] = env.height + 31
        env.agent_vel[:] = 0
        env.grounded = False
        _, _, _, _, fall_info = env.step(np.zeros(2, dtype=np.float32))
        self.assertTrue(fall_info["fell"])
        self.assertEqual(fall_info["health"], env.max_health)

    def test_jump_strength_scales_launch_velocity(self):
        env = RewardHunterEnv(seed=2)
        env.reset()
        env.step(np.array([0.0, -0.5], dtype=np.float32))
        low_jump_speed = abs(float(env.agent_vel[1]))
        env.reset()
        env.step(np.array([0.0, -1.0], dtype=np.float32))

        self.assertGreater(abs(float(env.agent_vel[1])), low_jump_speed)
        self.assertEqual(len(env.action_vectors), 12)
        self.assertIn(-0.6, env.action_vectors[:, 1])

    def test_treasure_is_fixed_and_collected_once_for_higher_reward(self):
        env = RewardHunterEnv(seed=3)
        fixed_position = env.treasure_pos.copy()
        env.target_pos[:] = (env.width * 0.4, env.ground_y - 100)
        env.target_vel[:] = 0
        env.agent_pos[:] = fixed_position
        env.grounded = False

        _, reward, _, _, info = env.step(np.zeros(2, dtype=np.float32))
        _, _, _, _, second_info = env.step(np.zeros(2, dtype=np.float32))

        self.assertTrue(info["treasure_caught"])
        self.assertGreater(reward, 10.0)
        self.assertFalse(second_info["treasure_caught"])
        np.testing.assert_array_equal(env.treasure_pos, fixed_position)

    def test_older_checkpoint_rays_and_health_are_remapped(self):
        model = nn.Sequential(nn.Linear(25, 4, bias=False))
        saved_weights = torch.arange(4 * 22, dtype=torch.float32).reshape(4, 22)
        load_compatible_weights(
            model, {"0.weight": saved_weights}, observation_layout=2)
        adapted = model[0].weight.detach()

        torch.testing.assert_close(adapted[:, :14], saved_weights[:, :14])
        torch.testing.assert_close(adapted[:, 14:17], torch.zeros(4, 3))
        torch.testing.assert_close(adapted[:, 17:24], saved_weights[:, 14:21])
        torch.testing.assert_close(adapted[:, 24], saved_weights[:, 21])
        self.assertEqual(OBSERVATION_LAYOUT_VERSION, 3)

    def test_older_dqn_actions_are_preserved_when_partial_jump_is_added(self):
        model = nn.Sequential(
            nn.Linear(2, 2), nn.ReLU(), nn.Linear(2, 2), nn.ReLU(),
            nn.Linear(2, 12),
        )
        current_state = model.state_dict()
        saved_state = {key: value.clone() for key, value in current_state.items()}
        saved_state["4.weight"] = torch.arange(18, dtype=torch.float32).reshape(9, 2)
        saved_state["4.bias"] = torch.arange(9, dtype=torch.float32)
        partial_jump_initialization = current_state["4.weight"][3:6].clone()

        load_compatible_weights(model, saved_state, observation_layout=2)

        loaded = model.state_dict()
        for old_index, new_index in enumerate((0, 1, 2, 6, 7, 8, 9, 10, 11)):
            torch.testing.assert_close(
                loaded["4.weight"][new_index], saved_state["4.weight"][old_index])
            torch.testing.assert_close(
                loaded["4.bias"][new_index], saved_state["4.bias"][old_index])
        torch.testing.assert_close(loaded["4.weight"][3:6], partial_jump_initialization)

    def test_episode_limit_includes_three_extra_seconds(self):
        self.assertEqual(RewardHunterEnv().max_steps, 880)


if __name__ == "__main__":
    unittest.main()
