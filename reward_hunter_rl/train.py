"""Train DQN, PPO, or both. Add --render to watch and control training."""
import argparse
import csv
from pathlib import Path
import time

import numpy as np
import torch

from environment import RewardHunterEnv
from agents import DQNAgent, PPOAgent, DEVICE
from visualization import (
    create_fullscreen_scene,
    draw_activation_panel,
    draw_fullscreen_scene,
    draw_training_charts,
    dqn_action_labels,
    handle_inspector_event,
    network_parameters,
    new_inspector_state,
)


def draw_dashboard(pygame, screen, world_view_width, font, small_font, algo,
                   episode, episodes, episode_reward, caught, rows, paused, fps,
                   global_step, loss, loss_history, agent, env, inspector):
    panel_x = world_view_width
    panel_width = screen.get_width() - panel_x
    panel_height = screen.get_height()
    pygame.draw.rect(screen, (23, 29, 43), (panel_x, 0, panel_width, panel_height))
    white = (230, 236, 247)
    muted = (155, 169, 190)
    padding = max(10, panel_width // 36)

    def label(text, x, y, color=white, f=font):
        screen.blit(f.render(str(text), True, color), (x, y))

    metrics_height = max(120, int(panel_height * 0.145))
    line_height = max(font.get_height() + 3, metrics_height // 6)
    label(f"REWARD HUNTER / {algo.upper()}", panel_x + padding, 8)
    label(f"Episodio {episode}/{episodes} | step globale {global_step}",
          panel_x + padding, 8 + line_height, muted, small_font)
    label(f"Ricompensa: {episode_reward:.1f} | target catturati: {caught}",
          panel_x + padding, 8 + line_height * 2)
    label(f"Ultima loss: {loss:.4f}" if loss is not None else "Ultima loss: --",
          panel_x + padding, 8 + line_height * 3, muted, small_font)
    status = "IN PAUSA" if paused else "ALLENAMENTO"
    status_color = (255, 195, 75) if paused else (90, 220, 145)
    label(f"{status} | {fps} FPS", panel_x + padding, 8 + line_height * 4,
          status_color, small_font)

    activation_top = metrics_height
    charts_height = max(145, int(panel_height * 0.23))
    activation_rect = pygame.Rect(
        panel_x + padding // 2, activation_top,
        panel_width - padding, panel_height - activation_top - charts_height - 6)
    if algo == "dqn":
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
    draw_activation_panel(
        pygame, screen, small_font, activations, algo, activation_rect,
        weights, biases, inspector, output_labels)

    charts_rect = pygame.Rect(
        panel_x + padding // 2, panel_height - charts_height,
        panel_width - padding, charts_height - 4)
    draw_training_charts(
        pygame, screen, charts_rect, rows, episode_reward,
        caught, loss_history)


def save_progress(agent, output, algo, rows):
    output.mkdir(parents=True, exist_ok=True)
    agent.save(output / f"{algo}_latest.pt")
    if rows:
        with (output / f"{algo}_training.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)


def train_one(algo, episodes, seed, output, render=False, speed=60, resume=None, difficulty=3):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if render:
        import pygame
        pygame.init()
        screen, scene, world_view_width = create_fullscreen_scene(pygame)
        env = RewardHunterEnv(
            width=scene.get_width(), height=scene.get_height(), seed=seed,
            difficulty=difficulty)
        font = pygame.font.SysFont("consolas", max(16, screen.get_height() // 48))
        small_font = pygame.font.SysFont("consolas", max(13, screen.get_height() // 66))
        clock = pygame.time.Clock()
        inspector = new_inspector_state(algo)
    else:
        env = RewardHunterEnv(seed=seed, difficulty=difficulty)
    agent = (DQNAgent(obs_size=env.observation_size, action_count=len(env.action_vectors))
             if algo == "dqn" else PPOAgent(obs_size=env.observation_size))
    agent.track_activations = render
    output.mkdir(parents=True, exist_ok=True)
    if resume is not None:
        resume_path = Path(resume).resolve()
        save_path = (output / f"{algo}_latest.pt").resolve()
        if resume_path == save_path:
            raise ValueError("Il checkpoint sorgente e quello di output coincidono; scegli un'altra cartella con --output")
        agent.load(resume_path)
        print(f"Ripresa dei pesi da {resume_path}")
    rows = []
    global_step = 0
    stopped = False
    last_loss = None
    loss_history = []
    if render:
        pygame.display.set_caption(f"Reward Hunter — training {algo.upper()}")
        paused = False

    for ep in range(episodes):
        state = env.reset(episode=ep)
        episode_reward = 0.0
        caught = 0
        losses = []
        done = False

        while not done:
            if render:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT:
                        stopped = True
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_ESCAPE:
                            stopped = True
                        elif event.key == pygame.K_SPACE:
                            paused = not paused
                        elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                            speed = min(240, speed + 10)
                        elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                            speed = max(1, speed - 10)
                    handle_inspector_event(pygame, event, inspector, algo)
                if stopped:
                    break
                while paused and not stopped:
                    for event in pygame.event.get():
                        if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                            stopped = True
                        elif event.type == pygame.KEYDOWN and event.key == pygame.K_SPACE:
                            paused = False
                        elif event.type == pygame.KEYDOWN and event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                            speed = min(240, speed + 10)
                        elif event.type == pygame.KEYDOWN and event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                            speed = max(1, speed - 10)
                        handle_inspector_event(pygame, event, inspector, algo)
                    if not stopped:
                        draw_fullscreen_scene(
                            pygame, screen, scene, world_view_width, env,
                            font, ep + 1, algo.upper())
                        draw_dashboard(
                            pygame, screen, world_view_width, font, small_font,
                            algo, ep + 1, episodes, episode_reward, caught, rows,
                            paused, speed, global_step, last_loss, loss_history,
                            agent, env, inspector)
                        pygame.display.flip()
                        clock.tick(15)
                if stopped:
                    break

            if algo == "dqn":
                action = agent.act(state, explore=True)
                next_state, reward, terminated, truncated, info = env.step_discrete(action)
                done = terminated or truncated
                agent.remember(state, action, reward, next_state, done)
                loss = agent.learn()
            else:
                action, logp, value = agent.act(state, explore=True)
                next_state, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                agent.remember(state, action, logp, value, reward, done)
                loss = None
                if len(agent.rollout) >= 2048 or done:
                    loss = agent.learn(next_state)

            if loss is not None:
                losses.append(loss)
                loss_history.append(loss)
                last_loss = loss
            state = next_state
            episode_reward += reward
            caught += int(info["caught"])
            global_step += 1

            if render:
                draw_fullscreen_scene(
                    pygame, screen, scene, world_view_width, env,
                    font, ep + 1, algo.upper())
                draw_dashboard(
                    pygame, screen, world_view_width, font, small_font,
                    algo, ep + 1, episodes, episode_reward, caught, rows,
                    paused, speed, global_step, last_loss, loss_history,
                    agent, env, inspector)
                pygame.display.flip()
                clock.tick(speed)

        if stopped:
            break

        row = {
            "episode": ep + 1,
            "curriculum_level": env.level,
            "reward": episode_reward,
            "caught": caught,
            "mean_loss": float(np.mean(losses)) if losses else "",
            "epsilon": agent.epsilon if algo == "dqn" else "",
        }
        rows.append(row)
        if (ep + 1) % 10 == 0:
            recent = np.mean([r["reward"] for r in rows[-10:]])
            recent_caught = np.mean([r["caught"] for r in rows[-10:]])
            print(f"{algo.upper()} ep {ep+1:4d}/{episodes} | level {env.level} | "
                  f"reward(10) {recent:7.2f} | caught(10) {recent_caught:.2f} | device {DEVICE}")
        if (ep + 1) % 100 == 0:
            save_progress(agent, output, algo, rows)

    save_progress(agent, output, algo, rows)
    if render:
        pygame.quit()
    print(f"{algo.upper()} {'stopped' if stopped else 'complete'} — {len(rows)} episodes saved in {output}")
    return agent, stopped


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--algo", choices=["dqn", "ppo", "both"], default="both")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("runs"))
    parser.add_argument("--resume", type=Path, help="continue training from an existing DQN or PPO checkpoint")
    parser.add_argument("--render", action="store_true", help="show live game and training dashboard")
    parser.add_argument("--speed", type=int, default=60, help="render FPS (adjustable with +/- keys)")
    parser.add_argument("--difficulty", "--level", type=int, choices=[1, 2, 3], default=3,
                        help="difficolta: 1 bersaglio, 2 bersaglio + tesoro sfidante, 3 + palle spinate")
    args = parser.parse_args()
    if args.episodes < 1:
        parser.error("--episodes must be >= 1")
    if args.speed < 1:
        parser.error("--speed must be >= 1")
    if args.resume is not None:
        if args.algo == "both":
            parser.error("--resume richiede un solo algoritmo: scegli --algo dqn oppure --algo ppo")
        if not args.resume.is_file():
            parser.error(f"checkpoint non trovato: {args.resume}")
        save_path = (args.output / f"{args.algo}_latest.pt").resolve()
        if args.resume.resolve() == save_path:
            parser.error("--resume e --output puntano allo stesso checkpoint; scegli un'altra cartella con --output")

    algos = ["dqn", "ppo"] if args.algo == "both" else [args.algo]
    for algo in algos:
        print(f"\nStarting {algo.upper()} training on {DEVICE}...")
        _, stopped = train_one(algo, args.episodes, args.seed, args.output,
                               render=args.render, speed=args.speed, resume=args.resume,
                               difficulty=args.difficulty)
        if stopped:
            break
    if len(algos) == 2:
        print("\nCompare dqn_training.csv and ppo_training.csv in the runs folder.")


if __name__ == "__main__":
    main()
