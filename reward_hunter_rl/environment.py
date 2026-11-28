"""Side-view platform environment for the Reward Hunter RL project."""
from dataclasses import dataclass
import math
import numpy as np

MAX_HEALTH = 3
CORE_OBSERVATION_SIZE = 14
BASE_OBSERVATION_SIZE = CORE_OBSERVATION_SIZE + 3
VISION_RAY_ANGLES_DEGREES = np.linspace(-45, 45, 7, dtype=np.float32)
OBSERVATION_SIZE = BASE_OBSERVATION_SIZE + len(VISION_RAY_ANGLES_DEGREES) + 1
OBSERVATION_LAYOUT_VERSION = 3


@dataclass
class Curriculum:
    """Progressively increases target speed and movement unpredictability."""
    max_level: int = 5
    episodes_per_level: int = 150

    def level(self, episode: int) -> int:
        return min(self.max_level, max(0, episode // self.episodes_per_level))

    def settings(self, episode: int):
        level = self.level(episode)
        return {
            "level": level,
            "target_speed": 1.15 + 0.42 * level,
            "target_turn_chance": 0.002 + 0.002 * level,
        }


class RewardHunterEnv:
    """Side-view platform world with horizontal movement, jumping, and obstacles."""

    def __init__(self, width=800, height=600, max_steps=880, seed=None, difficulty=3):
        if difficulty not in (1, 2, 3):
            raise ValueError("difficulty deve essere 1, 2 o 3")
        self.width = width
        self.height = height
        self.max_steps = max_steps
        self.difficulty = difficulty
        self.rng = np.random.default_rng(seed)
        self.agent_radius = 13
        self.target_radius = 11
        self.spike_radius = 15
        self.treasure_radius = 14
        self.treasure_value = 25.0
        self.agent_max_speed = 4.8
        self.acceleration = 0.72
        self.drag = 0.82
        self.gravity = 0.58
        self.jump_speed = 20.2
        self.ground_y = height - 72
        self.capture_distance = 29
        self.max_health = MAX_HEALTH
        self.vision_range = 430.0
        self.vision_ray_angles = np.deg2rad(VISION_RAY_ANGLES_DEGREES)
        self.facing = 1
        self.action_vectors = np.array([
            [horizontal, vertical]
            for vertical in (-1.0, -0.6, 0.0, 1.0)
            for horizontal in (-1.0, 0.0, 1.0)
        ], dtype=np.float32)
        self.episode_step = 0
        self.level = 0
        self.reset()

    @property
    def observation_size(self):
        return BASE_OBSERVATION_SIZE + len(self.vision_ray_angles) + 1

    def reset(self, episode=0):
        self.episode_step = 0
        self.level = self.difficulty - 1
        if self.difficulty == 1:
            self.target_speed = 1.15
            self.target_turn_chance = 0.002
        else:
            self.target_speed = 1.15 + 0.42 * (self.difficulty - 1)
            self.target_turn_chance = 0.002 + 0.002 * (self.difficulty - 1)
        self.ground_y = self.height - 72
        self.agent_pos = np.array([self.width * 0.12, self.ground_y], dtype=np.float32)
        self.agent_vel = np.zeros(2, dtype=np.float32)
        self.grounded = True
        self.crouching = False
        self.health = self.max_health
        self.spike_invulnerability_timer = 0
        self.facing = 1
        self.obstacles = []
        if self.difficulty >= 2:
            obstacle_x = self.width * 0.34
            for _ in range(5):
                kind = int(self.rng.integers(1, 5))
                obstacle_width = float(self.rng.integers(34, 66))
                if kind == 4:
                    obstacle_width = float(self.rng.integers(58, 86))
                obstacle_height = 0.0
                if kind == 1:
                    obstacle_height = float(self.rng.integers(24, 38))
                elif kind == 2:
                    obstacle_height = float(self.rng.integers(55, 78))
                self.obstacles.append({
                    "x": obstacle_x,
                    "width": obstacle_width,
                    "height": obstacle_height,
                    "kind": kind,
                })
                obstacle_x += float(self.rng.integers(92, 145))
        self.target_pos = np.array([
            self.rng.uniform(self.width * 0.48, self.width * 0.85),
            self.rng.uniform(self.ground_y - 105, self.ground_y - 35)
        ], dtype=np.float32)
        self.spike_balls = (
            [
                np.array([self.width * x, self.ground_y - y], dtype=np.float32)
                for x, y in ((0.43, 48), (0.62, 118), (0.78, 72))
            ]
            if self.difficulty >= 3 else []
        )
        self.treasure_pos = np.array(
            [self.width * 0.89, self.ground_y - 165], dtype=np.float32)
        self.treasure_available = self.difficulty >= 2
        angle = self.rng.uniform(0, 2 * math.pi)
        self.target_vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * self.target_speed
        self.total_caught = 0
        return self._observation()

    def _observation(self):
        ahead = [obstacle for obstacle in self.obstacles
                 if obstacle["x"] + obstacle["width"] >= self.agent_pos[0] - 12]
        nearest = min(
            ahead,
            key=lambda obstacle: max(0.0, obstacle["x"] - self.agent_pos[0]),
            default={"x": self.width, "width": 0.0, "height": 0.0, "kind": 0},
        )
        obstacle_delta = np.clip((nearest["x"] - self.agent_pos[0]) / self.width, -1.0, 1.0)
        ray_distances = [distance / self.vision_range for _, _, distance, _ in self._vision_rays()]
        return np.array([
            self.agent_pos[0] / self.width,
            self.agent_pos[1] / self.height,
            self.agent_vel[0] / self.agent_max_speed,
            np.clip(self.agent_vel[1] / self.jump_speed, -1.0, 1.0),
            self.target_pos[0] / self.width,
            self.target_pos[1] / self.height,
            self.target_vel[0] / 5.0,
            self.target_vel[1] / 5.0,
            obstacle_delta,
            nearest["width"] / self.width,
            nearest["height"] / self.height,
            nearest["kind"] / 4.0,
            float(self.grounded),
            float(self.crouching),
            np.clip((self.treasure_pos[0] - self.agent_pos[0]) / self.width, -1.0, 1.0)
            if self.treasure_available else 0.0,
            np.clip((self.treasure_pos[1] - self.agent_pos[1]) / self.height, -1.0, 1.0)
            if self.treasure_available else 0.0,
            float(self.treasure_available),
            *ray_distances,
            self.health / self.max_health,
        ], dtype=np.float32)

    def _ray_box_distance(self, origin, direction, bounds):
        minimum = 0.0
        maximum = self.vision_range
        for position, velocity, lower, upper in zip(
            origin, direction, (bounds[0], bounds[1]),
            (bounds[0] + bounds[2], bounds[1] + bounds[3]),
        ):
            if abs(velocity) < 1e-8:
                if position < lower or position > upper:
                    return None
                continue
            entry = (lower - position) / velocity
            exit = (upper - position) / velocity
            if entry > exit:
                entry, exit = exit, entry
            minimum = max(minimum, entry)
            maximum = min(maximum, exit)
            if minimum > maximum:
                return None
        return minimum if 0 <= minimum <= self.vision_range else None

    def _vision_rays(self):
        player_height = 22 if self.crouching else 48
        origin = np.array([
            self.agent_pos[0],
            self.agent_pos[1] - player_height * 0.7,
        ], dtype=np.float32)
        boxes = []
        for obstacle in self.obstacles:
            if obstacle["kind"] == 4:
                bounds = (obstacle["x"], self.ground_y, obstacle["width"], self.height - self.ground_y)
            elif obstacle["kind"] == 3:
                bounds = (obstacle["x"], self.ground_y - 66, obstacle["width"], 32)
            else:
                bounds = (obstacle["x"], self.ground_y - obstacle["height"], obstacle["width"], obstacle["height"])
            boxes.append(bounds)
        for spike in self.spike_balls:
            bounds = (
                spike[0] - self.spike_radius,
                spike[1] - self.spike_radius,
                self.spike_radius * 2,
                self.spike_radius * 2,
            )
            boxes.append(bounds)

        readings = []
        for angle in self.vision_ray_angles:
            direction = np.array([
                self.facing * math.cos(float(angle)),
                math.sin(float(angle)),
            ], dtype=np.float32)
            hits = [self._ray_box_distance(origin, direction, box) for box in boxes]
            hit_distances = [distance for distance in hits if distance is not None]
            distance = min(hit_distances, default=self.vision_range)
            endpoint = origin + direction * distance
            readings.append((origin, endpoint, distance, bool(hit_distances)))
        return readings

    def _respawn_after_hit(self):
        self.agent_pos[:] = (self.width * 0.12, self.ground_y)
        self.agent_vel[:] = 0.0
        self.grounded = True
        self.crouching = False

    def _resolve_obstacle_collision(self, obstacle, previous_position,
                                    player_half_width, player_height):
        obstacle_left = obstacle["x"]
        obstacle_right = obstacle_left + obstacle["width"]
        if obstacle["kind"] == 3:
            obstacle_top = self.ground_y - 66
            obstacle_bottom = self.ground_y - 34
        else:
            obstacle_top = self.ground_y - obstacle["height"]
            obstacle_bottom = self.ground_y

        previous_left = previous_position[0] - player_half_width
        previous_right = previous_position[0] + player_half_width
        previous_top = previous_position[1] - player_height
        previous_bottom = previous_position[1]
        current_left = self.agent_pos[0] - player_half_width
        current_right = self.agent_pos[0] + player_half_width
        current_top = self.agent_pos[1] - player_height
        current_bottom = self.agent_pos[1]

        if previous_right <= obstacle_left and current_right > obstacle_left:
            self.agent_pos[0] = obstacle_left - player_half_width
            self.agent_vel[0] = 0.0
        elif previous_left >= obstacle_right and current_left < obstacle_right:
            self.agent_pos[0] = obstacle_right + player_half_width
            self.agent_vel[0] = 0.0
        elif previous_bottom <= obstacle_top and current_bottom > obstacle_top:
            self.agent_pos[1] = obstacle_top
            self.agent_vel[1] = 0.0
            self.grounded = True
        elif previous_top >= obstacle_bottom and current_top < obstacle_bottom:
            self.agent_pos[1] = obstacle_bottom + player_height
            self.agent_vel[1] = 0.0
        else:
            horizontal_overlap = min(current_right - obstacle_left, obstacle_right - current_left)
            vertical_overlap = min(current_bottom - obstacle_top, obstacle_bottom - current_top)
            if horizontal_overlap <= vertical_overlap:
                direction = -1 if self.agent_pos[0] < (obstacle_left + obstacle_right) / 2 else 1
                self.agent_pos[0] = (
                    obstacle_left - player_half_width if direction < 0
                    else obstacle_right + player_half_width)
                self.agent_vel[0] = 0.0
            elif self.agent_vel[1] >= 0:
                self.agent_pos[1] = obstacle_top
                self.agent_vel[1] = 0.0
                self.grounded = True
            else:
                self.agent_pos[1] = obstacle_bottom + player_height
                self.agent_vel[1] = 0.0

    def _recover_from_fall(self):
        gap = next((
            obstacle for obstacle in self.obstacles
            if obstacle["kind"] == 4
            and obstacle["x"] <= self.agent_pos[0] <= obstacle["x"] + obstacle["width"]
        ), None)
        if gap is not None:
            left_edge = max(self.agent_radius, gap["x"] - self.agent_radius)
            right_edge = min(
                self.width - self.agent_radius,
                gap["x"] + gap["width"] + self.agent_radius)
            self.agent_pos[0] = min(
                (left_edge, right_edge),
                key=lambda edge: abs(edge - self.agent_pos[0]))
        self.agent_pos[1] = self.ground_y
        self.agent_vel[:] = 0.0
        self.grounded = True
        self.crouching = False

    def step(self, action):
        self.episode_step += 1
        if self.spike_invulnerability_timer > 0:
            self.spike_invulnerability_timer -= 1
        old_distance = float(np.linalg.norm(self.target_pos - self.agent_pos))

        action = np.asarray(action, dtype=np.float32)
        action = np.clip(action, -1.0, 1.0)
        if action[0] > 0.15:
            self.facing = 1
        elif action[0] < -0.15:
            self.facing = -1
        self.agent_vel[0] = self.drag * self.agent_vel[0] + self.acceleration * action[0]
        self.agent_vel[0] = float(np.clip(self.agent_vel[0], -self.agent_max_speed, self.agent_max_speed))
        self.crouching = bool(action[1] > 0.35 and self.grounded)
        if action[1] < -0.35 and self.grounded:
            self.agent_vel[1] = -self.jump_speed * float(np.clip(-action[1], 0.0, 1.0))
            self.grounded = False
        if not self.grounded:
            self.agent_vel[1] += self.gravity
        previous_position = self.agent_pos.copy()
        self.agent_pos += self.agent_vel
        self.agent_pos[0] = float(np.clip(self.agent_pos[0], self.agent_radius, self.width - self.agent_radius))

        player_half_width = 12
        player_height = 22 if self.crouching else 48
        player_left = self.agent_pos[0] - player_half_width
        player_right = self.agent_pos[0] + player_half_width
        player_top = self.agent_pos[1] - player_height
        player_bottom = self.agent_pos[1]
        hit_obstacle = False
        colliding_obstacle = None
        hit_spike = False
        for obstacle in self.obstacles:
            if obstacle["kind"] == 4:
                continue
            obstacle_left = obstacle["x"]
            obstacle_right = obstacle_left + obstacle["width"]
            if player_right <= obstacle_left or player_left >= obstacle_right:
                continue
            if obstacle["kind"] == 3:
                overhead_top = self.ground_y - 66
                overhead_bottom = self.ground_y - 34
                if player_bottom > overhead_top and player_top < overhead_bottom:
                    hit_obstacle = True
                    colliding_obstacle = obstacle
                    break
            else:
                obstacle_top = self.ground_y - obstacle["height"]
                if player_bottom > obstacle_top and player_top < self.ground_y:
                    hit_obstacle = True
                    colliding_obstacle = obstacle
                    break

        colliding_spike = None
        if self.spike_invulnerability_timer == 0:
            for spike in self.spike_balls:
                closest_x = float(np.clip(spike[0], player_left, player_right))
                closest_y = float(np.clip(spike[1], player_top, player_bottom))
                distance_squared = (spike[0] - closest_x) ** 2 + (spike[1] - closest_y) ** 2
                if distance_squared <= self.spike_radius ** 2:
                    hit_spike = True
                    colliding_spike = spike
                    break

        if hit_spike:
            self.health = max(0, self.health - 1)
            self.spike_invulnerability_timer = 45
            if self.health <= 0:
                self._respawn_after_hit()
            else:
                direction = float(np.sign(self.agent_pos[0] - colliding_spike[0]))
                if direction == 0:
                    direction = -float(self.facing)
                self.agent_pos[0] = float(np.clip(
                    self.agent_pos[0] + direction * (self.spike_radius + self.agent_radius + 2),
                    self.agent_radius, self.width - self.agent_radius))
                self.agent_vel[0] = direction * 2.5
                self.agent_vel[1] = -self.jump_speed * 0.35
                self.grounded = False
                self.crouching = False
        elif hit_obstacle:
            self._resolve_obstacle_collision(
                colliding_obstacle, previous_position, player_half_width, player_height)

        fell = self.agent_pos[1] > self.height + 30
        if fell:
            self._recover_from_fall()
        elif self.agent_pos[1] >= self.ground_y:
            on_gap = any(
                obstacle["kind"] == 4
                and obstacle["x"] <= self.agent_pos[0] <= obstacle["x"] + obstacle["width"]
                for obstacle in self.obstacles
            )
            if not on_gap:
                self.agent_pos[1] = self.ground_y
                self.agent_vel[1] = 0.0
                self.grounded = True
            else:
                self.grounded = False

        # The target moves within the playable side-view area.
        if self.rng.random() < self.target_turn_chance:
            angle = self.rng.uniform(0, 2 * math.pi)
            self.target_vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * self.target_speed
        self.target_pos += self.target_vel
        if self.target_pos[0] < self.target_radius or self.target_pos[0] > self.width - self.target_radius:
            self.target_vel[0] *= -1
            self.target_pos[0] = np.clip(self.target_pos[0], self.target_radius, self.width - self.target_radius)
        if self.target_pos[1] < self.ground_y - 190 or self.target_pos[1] > self.ground_y - 30:
            self.target_vel[1] *= -1
            self.target_pos[1] = np.clip(self.target_pos[1], self.ground_y - 190, self.ground_y - 30)

        new_distance = float(np.linalg.norm(self.target_pos - self.agent_pos))
        reward = 0.08 * (old_distance - new_distance) - 0.015
        if hit_obstacle or hit_spike or fell:
            reward -= 3.0
        caught = new_distance <= self.capture_distance
        if caught:
            reward += 10.0
            self.total_caught += 1
            self.target_pos = np.array([
                self.rng.uniform(self.width * 0.35, self.width * 0.9),
                self.rng.uniform(self.ground_y - 105, self.ground_y - 35)
            ], dtype=np.float32)
            angle = self.rng.uniform(0, 2 * math.pi)
            self.target_vel = np.array([math.cos(angle), math.sin(angle)], dtype=np.float32) * self.target_speed

        treasure_caught = (
            self.treasure_available
            and np.linalg.norm(self.treasure_pos - self.agent_pos)
            <= self.agent_radius + self.treasure_radius
        )
        if treasure_caught:
            reward += self.treasure_value
            self.treasure_available = False

        terminated = self.health <= 0
        truncated = self.episode_step >= self.max_steps
        info = {"caught": caught, "distance": new_distance, "level": self.level,
            "hit_obstacle": hit_obstacle, "hit_spike": hit_spike,
            "fell": fell, "health": self.health, "treasure_caught": treasure_caught}
        return self._observation(), float(reward), terminated, truncated, info

    def step_discrete(self, action_index):
        return self.step(self.action_vectors[int(action_index)])

    def render(self, screen, font=None, episode=0, algorithm="", flip=True):
        import pygame
        screen.fill((127, 196, 224))
        pygame.draw.rect(screen, (166, 213, 216), (0, self.ground_y - 130, self.width, 130))
        pygame.draw.circle(screen, (242, 235, 197), (self.width - 92, 78), 34)
        for cloud_x, cloud_y in ((120, 115), (365, 72), (650, 140)):
            pygame.draw.ellipse(screen, (225, 241, 235), (cloud_x, cloud_y, 78, 20))
            pygame.draw.circle(screen, (225, 241, 235), (cloud_x + 24, cloud_y), 13)
            pygame.draw.circle(screen, (225, 241, 235), (cloud_x + 46, cloud_y + 1), 16)
        pygame.draw.rect(screen, (64, 112, 90), (0, self.ground_y, self.width, self.height - self.ground_y))
        pygame.draw.line(screen, (207, 220, 157), (0, self.ground_y), (self.width, self.ground_y), 4)
        for obstacle in self.obstacles:
            x = int(obstacle["x"])
            width = int(obstacle["width"])
            kind = obstacle["kind"]
            if kind == 4:
                pygame.draw.rect(screen, (40, 59, 66), (x, self.ground_y, width, self.height - self.ground_y))
                pygame.draw.line(screen, (232, 117, 78), (x, self.ground_y), (x + width, self.ground_y), 3)
            elif kind == 3:
                pygame.draw.rect(screen, (174, 91, 67), (x, self.ground_y - 66, width, 32), border_radius=4)
            else:
                height = int(obstacle["height"])
                color = (232, 117, 78) if kind == 1 else (104, 102, 153)
                pygame.draw.rect(screen, color, (x, self.ground_y - height, width, height), border_radius=4)
                pygame.draw.line(screen, (248, 206, 151), (x + 4, self.ground_y - height + 5), (x + width - 4, self.ground_y - height + 5), 3)
        ray_font = font if font is not None else pygame.font.Font(None, 16)
        ray_id_font = pygame.font.Font(None, 14)
        for ray_index, (origin, endpoint, distance, hit) in enumerate(self._vision_rays()):
            ray_color = (255, 92, 70) if hit else (28, 73, 110)
            pygame.draw.line(screen, ray_color, origin.astype(int), endpoint.astype(int), 3)
            pygame.draw.circle(screen, ray_color, endpoint.astype(int), 4 if hit else 3)
            ray_label = ray_id_font.render(str(ray_index + 1), True, (255, 255, 255))
            ray_label_position = origin + (endpoint - origin) * 0.28
            ray_label_rect = ray_label.get_rect(center=(
                int(ray_label_position[0]), int(ray_label_position[1]) - 10))
            pygame.draw.rect(screen, (18, 30, 43), ray_label_rect.inflate(5, 3), border_radius=2)
            screen.blit(ray_label, ray_label_rect)
            distance_label = ray_font.render(f"{distance:.0f}px", True, (255, 255, 255))
            label_rect = distance_label.get_rect()
            label_rect.center = (
                int(np.clip(endpoint[0], label_rect.width // 2 + 3,
                            self.width - label_rect.width // 2 - 3)),
                max(label_rect.height // 2 + 3, int(endpoint[1]) - 15),
            )
            label_background = pygame.Surface((label_rect.width + 6, label_rect.height + 4), pygame.SRCALPHA)
            label_background.fill((18, 30, 43, 210))
            screen.blit(label_background, (label_rect.x - 3, label_rect.y - 2))
            screen.blit(distance_label, label_rect)
        pygame.draw.circle(screen, (245, 180, 55), self.target_pos.astype(int), self.target_radius)
        pygame.draw.circle(screen, (255, 224, 150), self.target_pos.astype(int), 4)
        for spike in self.spike_balls:
            center = spike.astype(int)
            for angle in range(0, 360, 45):
                direction = np.array([math.cos(math.radians(angle)), math.sin(math.radians(angle))])
                tip = (center + direction * (self.spike_radius + 7)).astype(int)
                pygame.draw.line(screen, (54, 45, 54), center, tip, 4)
            pygame.draw.circle(screen, (91, 73, 82), center, self.spike_radius)
            pygame.draw.circle(screen, (220, 111, 104), center, 5)
        if self.treasure_available:
            treasure = self.treasure_pos.astype(int)
            pygame.draw.circle(screen, (255, 211, 64), treasure, self.treasure_radius)
            pygame.draw.circle(screen, (255, 244, 173), treasure, 7)
            pygame.draw.circle(screen, (139, 94, 31), treasure, self.treasure_radius, 2)
        player_height = 22 if self.crouching else 48
        player_x = int(self.agent_pos[0])
        player_y = int(self.agent_pos[1])
        pygame.draw.rect(screen, (42, 91, 150), (player_x - 12, player_y - player_height, 24, player_height), border_radius=6)
        pygame.draw.circle(screen, (244, 211, 170), (player_x, player_y - player_height - 7), 9)
        pygame.draw.circle(screen, (28, 43, 62), (player_x + 3, player_y - player_height - 8), 2)
        pygame.draw.line(screen, (30, 58, 82), (player_x - 8, player_y - 2), (player_x - 13, player_y), 3)
        pygame.draw.line(screen, (30, 58, 82), (player_x + 8, player_y - 2), (player_x + 13, player_y), 3)
        health_label = (font if font is not None else pygame.font.Font(None, 18)).render(
            "VITA", True, (255, 255, 255))
        screen.blit(health_label, (self.width - 166, 17))
        for index in range(self.max_health):
            segment = pygame.Rect(self.width - 112 + index * 31, 16, 25, 16)
            color = (226, 75, 74) if index < self.health else (55, 62, 70)
            pygame.draw.rect(screen, color, segment, border_radius=3)
            pygame.draw.rect(screen, (238, 241, 245), segment, 1, border_radius=3)
        if font:
            lines = [
                f"{algorithm} | episodio {episode} | curriculum livello {self.level}",
                f"Ricompense: {self.total_caught}   Distanza: {np.linalg.norm(self.target_pos-self.agent_pos):.0f}px",
                f"Raggi: {len(self.vision_ray_angles)} | portata max: {self.vision_range:.0f}px | rosso: impatto, blu: libero",
                f"Vita: {self.health}/{self.max_health} | solo le spine tolgono 1/3",
            ]
            for i, line in enumerate(lines):
                screen.blit(font.render(line, True, (225, 232, 245)), (14, 12 + i * 24))
        if flip:
            pygame.display.flip()
