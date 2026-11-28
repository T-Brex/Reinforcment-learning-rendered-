"""Watch a trained agent. Example: python play.py --algo ppo --model runs/ppo_latest.pt"""
import argparse
import pygame
from environment import RewardHunterEnv
from agents import DQNAgent, PPOAgent
from visualization import (
    create_fullscreen_scene,
    draw_activation_panel,
    draw_fullscreen_scene,
    dqn_action_labels,
    handle_inspector_event,
    network_parameters,
    new_inspector_state,
)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["dqn", "ppo"], required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--difficulty", "--level", type=int, choices=[1, 2, 3], default=3,
                   help="difficolta: 1 bersaglio, 2 bersaglio + tesoro sfidante, 3 + palle spinate")
    args = p.parse_args()

    pygame.init()
    screen, scene, world_view_width = create_fullscreen_scene(pygame)
    env = RewardHunterEnv(width=scene.get_width(), height=scene.get_height(),
                          difficulty=args.difficulty)
    pygame.display.set_caption(f"Reward Hunter — {args.algo.upper()}")
    font = pygame.font.SysFont("consolas", max(16, screen.get_height() // 48))
    clock = pygame.time.Clock()
    agent = (DQNAgent(obs_size=env.observation_size, action_count=len(env.action_vectors))
             if args.algo == "dqn" else PPOAgent(obs_size=env.observation_size))
    agent.load(args.model)
    agent.track_activations = True
    inspector = new_inspector_state(args.algo)

    episode = 1
    state = env.reset(episode=0)
    running = True
    while running and episode <= args.episodes:
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                running = False
            handle_inspector_event(pygame, event, inspector, args.algo)
        if args.algo == "dqn":
            action = agent.act(state, explore=False)
            next_state, reward, terminated, truncated, info = env.step_discrete(action)
        else:
            action, _, _ = agent.act(state, explore=False)
            next_state, reward, terminated, truncated, info = env.step(action)
        state = next_state
        draw_fullscreen_scene(
            pygame, screen, scene, world_view_width, env, font, episode, args.algo.upper())
        if args.algo == "dqn":
            model = agent.online
            activations = agent.last_activations
            output_labels = dqn_action_labels(env.action_vectors)
        elif inspector["network"] == "value":
            model = agent.net.critic
            activations = agent.last_critic_activations
            output_labels = ["stima valore dello stato"]
        else:
            model = agent.net.actor
            activations = agent.last_activations
            output_labels = ["movimento orizzontale", "intensita salto"]
        weights, biases = network_parameters(model)
        panel = pygame.Rect(
            world_view_width, 0,
            screen.get_width() - world_view_width, screen.get_height())
        draw_activation_panel(
            pygame, screen, font, activations, args.algo, panel,
            weights, biases, inspector, output_labels)
        pygame.display.flip()
        if terminated or truncated:
            episode += 1
            state = env.reset(episode=(episode-1)*150)
        clock.tick(args.fps)
    pygame.quit()


if __name__ == "__main__":
    main()
