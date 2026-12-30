"""Animated maze escape game with a BFS pathfinding enemy that chases the player."""

import argparse
import math
import random
from collections import deque

import pygame

CELL = 32
COLS, ROWS = 25, 19
HUD_HEIGHT = 56
FIELD_HEIGHT = ROWS * CELL
WIDTH, HEIGHT = COLS * CELL, FIELD_HEIGHT + HUD_HEIGHT

PLAYER_SPEED = 165.0
ENEMY_BASE_SPEED = 90.0
PLAYER_RADIUS = 10
ENEMY_RADIUS = 11
MAX_LIVES = 3
REWARD_VALUE = 50
EXIT_BONUS = 200
COINS_PER_LEVEL = 6

BG = (16, 20, 30)
FLOOR = (30, 38, 54)
WALL = (64, 82, 118)
WALL_EDGE = (92, 116, 160)
TEXT = (230, 238, 250)
PLAYER_COLOR = (70, 220, 235)
ENEMY_COLOR = (240, 75, 95)
COIN_COLOR = (250, 205, 70)
EXIT_COLOR = (85, 225, 135)

DIRECTIONS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def cell_center(cell):
    """Center pixel of a maze cell in playfield coordinates (below the HUD)."""
    return cell[0] * CELL + CELL / 2, cell[1] * CELL + CELL / 2


def to_cell(x, y):
    return int(x // CELL), int(y // CELL)


def bfs_path(grid, start, goal):
    """Shortest cell path from start to goal using breadth-first search."""
    if start == goal:
        return [start]
    queue = deque([start])
    parent = {start: None}
    while queue:
        current = queue.popleft()
        for dx, dy in DIRECTIONS:
            nxt = (current[0] + dx, current[1] + dy)
            if not (0 <= nxt[0] < COLS and 0 <= nxt[1] < ROWS):
                continue
            if grid[nxt[1]][nxt[0]] == 1 or nxt in parent:
                continue
            parent[nxt] = current
            if nxt == goal:
                path = [nxt]
                while parent[path[-1]] is not None:
                    path.append(parent[path[-1]])
                path.reverse()
                return path
            queue.append(nxt)
    return []


def reachable_cells(grid, start):
    """All open cells reachable from start (used to validate mazes)."""
    seen = {start}
    queue = deque([start])
    while queue:
        x, y = queue.popleft()
        for dx, dy in DIRECTIONS:
            nxt = (x + dx, y + dy)
            if 0 <= nxt[0] < COLS and 0 <= nxt[1] < ROWS and nxt not in seen and grid[nxt[1]][nxt[0]] == 0:
                seen.add(nxt)
                queue.append(nxt)
    return seen


def generate_maze(rng):
    """Build a solvable maze with corridors, extra loops and scattered rock obstacles."""
    start = (1, 1)
    exit_cell = (COLS - 2, ROWS - 2)
    enemy_spawn = (COLS - 2, 1)

    for _ in range(25):
        grid = [[1] * COLS for _ in range(ROWS)]

        # Recursive backtracker carves a perfect maze on odd coordinates.
        stack = [start]
        grid[start[1]][start[0]] = 0
        while stack:
            x, y = stack[-1]
            candidates = [
                (x + dx, y + dy) for dx, dy in DIRECTIONS
                if 1 <= x + dx < COLS - 1 and 1 <= y + dy < ROWS - 1
                and grid[y + dy][x + dx] == 1
            ]
            if candidates:
                nx, ny = rng.choice(candidates)
                grid[(y + ny) // 2][(x + nx) // 2] = 0
                grid[ny][nx] = 0
                stack.append((nx, ny))
            else:
                stack.pop()

        # Remove a few walls to create loops and alternative escape routes.
        for _ in range(24):
            x = rng.randrange(2, COLS - 2)
            y = rng.randrange(2, ROWS - 2)
            if grid[y][x] == 1 and (grid[y][x - 1] == 0 or grid[y][x + 1] == 0):
                grid[y][x] = 0

        # Add obstacle blocks inside open corridors without sealing the maze.
        protected = {start, exit_cell, enemy_spawn}
        for _ in range(14):
            x = rng.randrange(2, COLS - 2)
            y = rng.randrange(2, ROWS - 2)
            if (x, y) not in protected and grid[y][x] == 0:
                grid[y][x] = 1

        reachable = reachable_cells(grid, start)
        if exit_cell in reachable and enemy_spawn in reachable and len(reachable) > COINS_PER_LEVEL + 12:
            open_cells = [
                (x, y) for y in range(1, ROWS - 1) for x in range(1, COLS - 1)
                if (x, y) in reachable and (x, y) not in protected
            ]
            coins = rng.sample(open_cells, min(COINS_PER_LEVEL, len(open_cells)))
            return grid, start, exit_cell, enemy_spawn, coins

    raise RuntimeError("Could not generate a solvable maze")


def collides_with_walls(grid, x, y, radius):
    """Circle vs wall-cell collision check for smooth movement through corridors."""
    min_cx, max_cx = int((x - radius) // CELL), int((x + radius) // CELL)
    min_cy, max_cy = int((y - radius) // CELL), int((y + radius) // CELL)
    for cy in range(min_cy, max_cy + 1):
        for cx in range(min_cx, max_cx + 1):
            if 0 <= cx < COLS and 0 <= cy < ROWS and grid[cy][cx] == 1:
                closest_x = max(cx * CELL, min(x, (cx + 1) * CELL))
                closest_y = max(cy * CELL, min(y, (cy + 1) * CELL))
                if (x - closest_x) ** 2 + (y - closest_y) ** 2 < radius**2:
                    return True
    return False


class Game:
    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        pygame.display.set_caption("Smart Maze Escape")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 22)
        self.big_font = pygame.font.SysFont("consolas", 46, bold=True)
        self.score = 0
        self.lives = MAX_LIVES
        self.level = 1
        self.status = "playing"
        self.new_level()

    def new_level(self):
        self.grid, self.start, self.exit_cell, self.enemy_spawn, coin_cells = generate_maze(self.rng)
        self.player = cell_center(self.start)
        self.enemy = cell_center(self.enemy_spawn)
        self.coins = [[cell, False] for cell in coin_cells]
        self.enemy_path = []
        self.path_timer = 0.0
        self.invulnerable = 1.2
        self.notice = ""
        self.notice_timer = 0.0
        self.popups = []

    def enemy_speed(self):
        return ENEMY_BASE_SPEED + (self.level - 1) * 14

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                if event.key == pygame.K_r and self.status == "game_over":
                    self.score = 0
                    self.lives = MAX_LIVES
                    self.level = 1
                    self.status = "playing"
                    self.new_level()
        return True

    def update(self, dt, now):
        if self.status != "playing":
            return

        self.invulnerable = max(0.0, self.invulnerable - dt)
        self.notice_timer = max(0.0, self.notice_timer - dt)
        self.popups = [p for p in self.popups if p[2] > 0]
        for popup in self.popups:
            popup[1] -= 32 * dt
            popup[2] -= dt

        # Player input: arrow keys or WASD, with separate axis checks for wall sliding.
        keys = pygame.key.get_pressed()
        dx = int(keys[pygame.K_RIGHT] or keys[pygame.K_d]) - int(keys[pygame.K_LEFT] or keys[pygame.K_a])
        dy = int(keys[pygame.K_DOWN] or keys[pygame.K_s]) - int(keys[pygame.K_UP] or keys[pygame.K_w])
        if dx or dy:
            length = math.hypot(dx, dy)
            step_x = dx / length * PLAYER_SPEED * dt
            step_y = dy / length * PLAYER_SPEED * dt
            px, py = self.player
            if not collides_with_walls(self.grid, px + step_x, py, PLAYER_RADIUS):
                px += step_x
            if not collides_with_walls(self.grid, px, py + step_y, PLAYER_RADIUS):
                py += step_y
            self.player = (px, py)

        # Refresh the enemy's BFS path toward the player's current cell.
        self.path_timer -= dt
        if self.path_timer <= 0:
            self.path_timer = 0.18
            self.enemy_path = bfs_path(self.grid, to_cell(*self.enemy), to_cell(*self.player))

        if len(self.enemy_path) > 1:
            target = cell_center(self.enemy_path[1])
            ex, ey = self.enemy
            vx, vy = target[0] - ex, target[1] - ey
            dist = math.hypot(vx, vy)
            step = self.enemy_speed() * dt
            if dist <= step:
                self.enemy = target
            else:
                self.enemy = (ex + vx / dist * step, ey + vy / dist * step)

        # Enemy catch: lose a life, then respawn unless the game is over.
        if self.invulnerable <= 0 and math.dist(self.player, self.enemy) < PLAYER_RADIUS + ENEMY_RADIUS:
            self.lives -= 1
            self.invulnerable = 2.0
            if self.lives <= 0:
                self.status = "game_over"
            else:
                self.player = cell_center(self.start)
                self.enemy = cell_center(self.enemy_spawn)
                self.enemy_path = []
                self.notice = "Caught! Lost a life"
                self.notice_timer = 1.6

        # Collect reward coins.
        for index, (cell, collected) in enumerate(self.coins):
            if collected:
                continue
            cx, cy = cell_center(cell)
            if math.dist(self.player, (cx, cy)) < PLAYER_RADIUS + 11:
                self.coins[index][1] = True
                self.score += REWARD_VALUE
                self.popups.append([f"+{REWARD_VALUE}", (cx, cy), 0.9])

        # Reaching the exit with every coin collected clears the level.
        if math.dist(self.player, cell_center(self.exit_cell)) < PLAYER_RADIUS + 12:
            if all(collected for _, collected in self.coins):
                self.score += EXIT_BONUS + self.level * 25
                self.level += 1
                self.new_level()
                self.notice = f"Level {self.level} - enemy is faster!"
                self.notice_timer = 2.0
            else:
                self.notice = "Collect all coins to unlock the exit"
                self.notice_timer = 1.2

    def draw(self, now):
        self.screen.fill(BG)
        self.draw_hud()
        self.draw_maze(now)
        self.draw_coins(now)
        self.draw_exit(now)
        self.draw_entities(now)
        self.draw_popups()

        if self.notice and self.notice_timer > 0:
            label = self.font.render(self.notice, True, (255, 225, 130))
            rect = label.get_rect(center=(WIDTH // 2, HUD_HEIGHT + 22))
            self.screen.blit(label, rect)

        if self.status == "game_over":
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((8, 10, 18, 210))
            self.screen.blit(overlay, (0, 0))
            title = self.big_font.render("GAME OVER", True, ENEMY_COLOR)
            score = self.font.render(f"Score: {self.score}   |   Level: {self.level}", True, TEXT)
            hint = self.font.render("Press R to Restart   |   ESC to Quit", True, (180, 200, 230))
            self.screen.blit(title, title.get_rect(center=(WIDTH // 2, HEIGHT // 2 - 55)))
            self.screen.blit(score, score.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 10)))
            self.screen.blit(hint, hint.get_rect(center=(WIDTH // 2, HEIGHT // 2 + 60)))

        pygame.display.flip()

    def draw_hud(self):
        pygame.draw.rect(self.screen, (22, 28, 42), (0, 0, WIDTH, HUD_HEIGHT))
        pygame.draw.line(self.screen, WALL_EDGE, (0, HUD_HEIGHT - 1), (WIDTH, HUD_HEIGHT - 1))
        collected = sum(1 for _, done in self.coins if done)
        parts = [
            f"SCORE  {self.score}",
            f"LIVES  {'*' * self.lives}{'.' * (MAX_LIVES - self.lives)}",
            f"COINS  {collected}/{len(self.coins)}",
            f"LEVEL  {self.level}",
        ]
        for i, text in enumerate(parts):
            label = self.font.render(text, True, TEXT)
            self.screen.blit(label, (24 + i * 195, 17))

    def draw_maze(self, now):
        for y in range(ROWS):
            for x in range(COLS):
                rect = pygame.Rect(x * CELL, HUD_HEIGHT + y * CELL, CELL, CELL)
                if self.grid[y][x] == 1:
                    pygame.draw.rect(self.screen, WALL, rect)
                    pygame.draw.rect(self.screen, WALL_EDGE, rect, 1)
                else:
                    pygame.draw.rect(self.screen, FLOOR, rect)
        # Faintly outline the BFS path the enemy is currently following.
        if len(self.enemy_path) > 1:
            for cell in self.enemy_path[1:]:
                cx, cy = cell_center(cell)
                pygame.draw.circle(self.screen, (120, 45, 60), (int(cx), int(cy + HUD_HEIGHT)), 3)

    def draw_exit(self, now):
        cx, cy = cell_center(self.exit_cell)
        pulse = 4 + int(2 * math.sin(now / 250))
        unlocked = all(done for _, done in self.coins)
        color = EXIT_COLOR if unlocked else (110, 130, 120)
        pygame.draw.rect(self.screen, color, (cx - 12, cy + HUD_HEIGHT - 12, 24, 24), 2)
        if unlocked:
            pygame.draw.circle(self.screen, (180, 255, 205), (int(cx), int(cy + HUD_HEIGHT)), pulse)

    def draw_coins(self, now):
        for cell, collected in self.coins:
            if collected:
                continue
            cx, cy = cell_center(cell)
            bob = 2 * math.sin(now / 220 + cx)
            radius = 7 + int(1.5 * math.sin(now / 180 + cy))
            pygame.draw.circle(self.screen, COIN_COLOR, (int(cx), int(cy + HUD_HEIGHT + bob)), radius)
            pygame.draw.circle(self.screen, (255, 240, 175), (int(cx - 2), int(cy + HUD_HEIGHT + bob - 2)), 2)

    def draw_entities(self, now):
        ex, ey = self.enemy
        glow = 14 + int(2 * math.sin(now / 140))
        pygame.draw.circle(self.screen, (110, 30, 45), (int(ex), int(ey + HUD_HEIGHT)), glow)
        pygame.draw.circle(self.screen, ENEMY_COLOR, (int(ex), int(ey + HUD_HEIGHT)), ENEMY_RADIUS)
        pygame.draw.circle(self.screen, (255, 235, 235), (int(ex - 3), int(ey + HUD_HEIGHT - 3)), 2)
        pygame.draw.circle(self.screen, (255, 235, 235), (int(ex + 3), int(ey + HUD_HEIGHT - 3)), 2)

        # Blink during post-catch invulnerability.
        if self.invulnerable > 0 and int(now / 90) % 2 == 0:
            return
        px, py = self.player
        pygame.draw.circle(self.screen, PLAYER_COLOR, (int(px), int(py + HUD_HEIGHT)), PLAYER_RADIUS)
        pygame.draw.circle(self.screen, (220, 255, 255), (int(px), int(py + HUD_HEIGHT)), 3)

    def draw_popups(self):
        for text, (x, y), _ in self.popups:
            label = self.font.render(text, True, COIN_COLOR)
            self.screen.blit(label, (int(x) - 14, int(y + HUD_HEIGHT)))

    def run(self):
        running = True
        while running:
            dt = min(self.clock.tick(60) / 1000.0, 0.05)
            now = pygame.time.get_ticks()
            running = self.handle_events()
            self.update(dt, now)
            self.draw(now)
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Smart Maze Escape")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for a repeatable maze")
    args = parser.parse_args()
    pygame.init()
    Game(seed=args.seed).run()


if __name__ == "__main__":
    main()
