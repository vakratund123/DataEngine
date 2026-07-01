"""
Warehouse Simulation — 2D grid physics for pick-and-place robotics.

State captured per tick (rich training signal):
  robot positions, item positions, shelf layout, robot state,
  action taken, reward, collision flags, fault injection metadata.
"""
from __future__ import annotations
import random
import numpy as np
from dataclasses import dataclass, field, asdict
from typing import Any

# ── Data structures ─────────────────────────────────────────────────────────

@dataclass
class Item:
    id: str
    position: list[int]          # [row, col]
    target_shelf: list[int]      # where it should be placed
    weight: float                # kg, affects grasp difficulty
    fragile: bool = False
    mislabeled: bool = False     # edge case: wrong destination label
    picked_up: bool = False
    delivered: bool = False

@dataclass
class Robot:
    id: str
    position: list[int]
    carrying: Item | None = None
    battery: float = 100.0       # %
    last_action: str = "idle"
    collision_count: int = 0
    steps_taken: int = 0

@dataclass
class WarehouseState:
    tick: int
    grid_size: list[int]         # [rows, cols]
    robots: list[dict]
    items: list[dict]
    shelves: list[list[int]]
    obstacles: list[list[int]]
    completed_deliveries: int
    total_items: int
    active_faults: list[str]
    conveyor_jammed: bool
    reward: float
    done: bool
    metadata: dict


class WarehouseSim:
    """
    2D grid warehouse simulation.

    Grid cells:
      '.' = empty floor
      'S' = shelf (destination)
      'O' = obstacle
      'R' = robot
      'I' = item on floor
      'C' = conveyor belt cell
    """

    ACTIONS = ["move_up", "move_down", "move_left", "move_right",
               "pick", "place", "wait", "charge"]

    def __init__(self, spec: dict):
        self.rows: int          = spec.get("rows", 10)
        self.cols: int          = spec.get("cols", 12)
        self.n_robots: int      = spec.get("n_robots", 2)
        self.n_items: int       = spec.get("n_items", 8)
        self.n_shelves: int     = spec.get("n_shelves", 6)
        self.fault_rate: float  = spec.get("fault_rate", 0.10)
        self.tick: int          = 0
        self.episode_len: int   = spec.get("episode_len", 200)
        self.rng                = random.Random(spec.get("seed", None))
        self.np_rng             = np.random.default_rng(spec.get("seed", None))

        self._build_grid()
        self._place_shelves()
        self._place_obstacles()
        self._spawn_robots()
        self._spawn_items()
        self._fault_log: list[str] = []
        self.conveyor_jammed       = False
        self.completed_deliveries  = 0

    # ── Grid construction ───────────────────────────────────────────────────

    def _build_grid(self):
        self.grid = [['.' for _ in range(self.cols)] for _ in range(self.rows)]

    def _place_shelves(self):
        self.shelves: list[list[int]] = []
        attempts = 0
        while len(self.shelves) < self.n_shelves and attempts < 200:
            r = self.rng.randint(0, self.rows - 1)
            c = self.rng.randint(0, self.cols - 1)
            if self.grid[r][c] == '.':
                self.grid[r][c] = 'S'
                self.shelves.append([r, c])
            attempts += 1

    def _place_obstacles(self):
        self.obstacles: list[list[int]] = []
        for _ in range(self.rng.randint(2, 5)):
            r = self.rng.randint(0, self.rows - 1)
            c = self.rng.randint(0, self.cols - 1)
            if self.grid[r][c] == '.':
                self.grid[r][c] = 'O'
                self.obstacles.append([r, c])

    def _spawn_robots(self):
        self.robots: list[Robot] = []
        for i in range(self.n_robots):
            pos = self._free_cell()
            self.robots.append(Robot(id=f"robot_{i}", position=pos))

    def _spawn_items(self):
        self.items: list[Item] = []
        for i in range(self.n_items):
            pos = self._free_cell()
            target = self.rng.choice(self.shelves)
            self.items.append(Item(
                id=f"item_{i}",
                position=pos,
                target_shelf=target[:],
                weight=round(self.rng.uniform(0.5, 10.0), 2),
                fragile=self.rng.random() < 0.15,
                mislabeled=self.rng.random() < 0.05,
            ))
            self.grid[pos[0]][pos[1]] = 'I'

    def _free_cell(self) -> list[int]:
        for _ in range(500):
            r = self.rng.randint(0, self.rows - 1)
            c = self.rng.randint(0, self.cols - 1)
            if self.grid[r][c] == '.':
                return [r, c]
        return [0, 0]

    # ── Step ────────────────────────────────────────────────────────────────

    def step(self, actions: list[str]) -> WarehouseState:
        """Apply one action per robot, return new state."""
        self._fault_log = []
        reward = 0.0

        # Stochastic fault injection (done BEFORE actions so agents must handle it)
        reward += self._inject_faults()

        for robot, action in zip(self.robots, actions):
            reward += self._apply_action(robot, action)

        self.tick += 1
        done = (self.tick >= self.episode_len or
                self.completed_deliveries >= self.n_items)

        return self._snapshot(reward, done)

    def _apply_action(self, robot: Robot, action: str) -> float:
        robot.last_action = action
        robot.steps_taken += 1
        reward = -0.01  # small step penalty

        delta = {"move_up": (-1, 0), "move_down": (1, 0),
                 "move_left": (0, -1), "move_right": (0, 1)}

        if action in delta:
            dr, dc = delta[action]
            nr, nc = robot.position[0] + dr, robot.position[1] + dc
            if 0 <= nr < self.rows and 0 <= nc < self.cols:
                cell = self.grid[nr][nc]
                if cell in ('.', 'I', 'C'):
                    self.grid[robot.position[0]][robot.position[1]] = '.'
                    robot.position = [nr, nc]
                    if cell != 'I':
                        self.grid[nr][nc] = 'R'
                    # battery drain
                    robot.battery = max(0.0, robot.battery - 0.2)
                elif cell == 'O':
                    robot.collision_count += 1
                    reward -= 0.5
                    self._fault_log.append(f"{robot.id}_collision_obstacle")
            else:
                robot.collision_count += 1
                reward -= 0.3

        elif action == "pick":
            for item in self.items:
                if item.position == robot.position and not item.picked_up:
                    item.picked_up = True
                    robot.carrying = item
                    self.grid[robot.position[0]][robot.position[1]] = 'R'
                    reward += 0.5
                    # heavy item = more battery drain
                    robot.battery = max(0.0, robot.battery - item.weight * 0.05)
                    if item.fragile:
                        reward -= 0.1  # fragile handling penalty
                    break

        elif action == "place":
            if robot.carrying:
                item = robot.carrying
                if robot.position == item.target_shelf and not item.mislabeled:
                    item.delivered = True
                    item.position = robot.position[:]
                    robot.carrying = None
                    self.completed_deliveries += 1
                    reward += 10.0
                    self._fault_log.append(f"{robot.id}_delivery_success_{item.id}")
                else:
                    # Wrong shelf or mislabeled — wrong placement
                    item.picked_up = False
                    item.position = robot.position[:]
                    robot.carrying = None
                    reward -= 2.0
                    self._fault_log.append(f"{robot.id}_wrong_shelf_{item.id}")

        elif action == "charge":
            if robot.battery < 100.0:
                robot.battery = min(100.0, robot.battery + 5.0)

        elif action == "wait":
            pass

        return reward

    def _inject_faults(self) -> float:
        """StressAgent-driven fault injection — creates rare/edge-case data."""
        reward = 0.0
        if self.rng.random() < self.fault_rate:
            fault = self.rng.choice([
                "conveyor_jam", "item_drop", "sensor_noise",
                "obstacle_spawn", "battery_drain_spike", "item_misplace"
            ])
            self._fault_log.append(f"fault_{fault}")

            if fault == "conveyor_jam":
                self.conveyor_jammed = True
                reward -= 0.5
            elif fault == "item_drop":
                for robot in self.robots:
                    if robot.carrying and self.rng.random() < 0.3:
                        robot.carrying.picked_up = False
                        robot.carrying.position = robot.position[:]
                        self.grid[robot.position[0]][robot.position[1]] = 'I'
                        robot.carrying = None
                        reward -= 1.0
                        break
            elif fault == "battery_drain_spike":
                for robot in self.robots:
                    robot.battery = max(0.0, robot.battery - 10.0)
            elif fault == "obstacle_spawn":
                pos = self._free_cell()
                self.grid[pos[0]][pos[1]] = 'O'
                self.obstacles.append(pos)
            elif fault == "conveyor_jam":
                self.conveyor_jammed = False  # jam clears
        else:
            self.conveyor_jammed = False

        return reward

    # ── Observation ─────────────────────────────────────────────────────────

    def _snapshot(self, reward: float, done: bool) -> WarehouseState:
        completion_rate = self.completed_deliveries / max(1, self.n_items)
        avg_battery     = np.mean([r.battery for r in self.robots])

        return WarehouseState(
            tick=self.tick,
            grid_size=[self.rows, self.cols],
            robots=[{
                "id": r.id,
                "position": r.position[:],
                "battery": round(r.battery, 2),
                "carrying": r.carrying.id if r.carrying else None,
                "last_action": r.last_action,
                "collision_count": r.collision_count,
                "steps_taken": r.steps_taken,
            } for r in self.robots],
            items=[{
                "id": it.id,
                "position": it.position[:],
                "target_shelf": it.target_shelf[:],
                "weight": it.weight,
                "fragile": it.fragile,
                "mislabeled": it.mislabeled,
                "picked_up": it.picked_up,
                "delivered": it.delivered,
            } for it in self.items],
            shelves=self.shelves,
            obstacles=self.obstacles,
            completed_deliveries=self.completed_deliveries,
            total_items=self.n_items,
            active_faults=self._fault_log[:],
            conveyor_jammed=self.conveyor_jammed,
            reward=round(reward, 4),
            done=done,
            metadata={
                "completion_rate": round(completion_rate, 4),
                "avg_battery": round(float(avg_battery), 2),
                "tick": self.tick,
                "episode_len": self.episode_len,
            }
        )

    def render_ascii(self) -> str:
        """Return printable grid for dashboard / debugging."""
        lines = []
        robot_positions = {tuple(r.position): r.id[-1] for r in self.robots}
        item_positions  = {tuple(i.position): 'i' for i in self.items
                           if not i.picked_up and not i.delivered}

        for r in range(self.rows):
            row_str = ""
            for c in range(self.cols):
                cell = self.grid[r][c]
                if (r, c) in robot_positions:
                    row_str += f"R{robot_positions[(r,c)]}"
                elif (r, c) in item_positions:
                    row_str += " i"
                else:
                    row_str += f" {cell}"
            lines.append(row_str)
        return "\n".join(lines)

    def reset(self) -> WarehouseState:
        self.__init__({"rows": self.rows, "cols": self.cols,
                       "n_robots": self.n_robots, "n_items": self.n_items,
                       "n_shelves": self.n_shelves, "fault_rate": self.fault_rate,
                       "episode_len": self.episode_len})
        return self._snapshot(0.0, False)
