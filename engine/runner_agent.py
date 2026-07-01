"""
Runner Agent — operates an agent controller inside a simulation for one episode.
Captures every tick as a structured data row for the DatasetBuilder.
"""
from __future__ import annotations
import time
from dataclasses import dataclass, asdict
from typing import Any

from agents.control_agent import WarehouseControlAgent, ManipulationControlAgent
from agents.stress_agent import StressAgent


@dataclass
class EpisodeResult:
    episode_id: str
    sim_type: str
    stress_scenario: str
    total_ticks: int
    total_reward: float
    task_success: bool
    anomaly_count: int
    tick_rows: list[dict]   # full trajectory — every tick logged
    summary: dict


class RunnerAgent:
    """
    Runs a single episode inside a simulation.
    Returns an EpisodeResult with the full trajectory.
    """

    def __init__(self, sim_type: str, stress_agent: StressAgent):
        self.sim_type     = sim_type
        self.stress_agent = stress_agent

    def run_episode(self, sim: Any, episode_id: str) -> EpisodeResult:
        # Instantiate the right controller
        if self.sim_type == "warehouse":
            controller = WarehouseControlAgent(n_robots=len(sim.robots))
        else:
            controller = ManipulationControlAgent()

        tick_rows     = []
        total_reward  = 0.0
        anomaly_count = 0

        # Initial state
        state = sim._snapshot(0.0, False) if hasattr(sim, '_snapshot') else sim.reset()

        while not state.done:
            # Controller decides action(s)
            if self.sim_type == "warehouse":
                actions = controller.decide(state)
                new_state = sim.step(actions)
            else:
                action = controller.decide(state)
                new_state = sim.step(action)

            # Build tick row
            tick_row = self._build_tick_row(state, new_state, episode_id)

            # Stress agent labels anomalies
            tick_row = self.stress_agent.label_anomaly(tick_row)

            if tick_row.get("is_anomaly"):
                anomaly_count += 1

            tick_rows.append(tick_row)
            total_reward += new_state.reward
            state = new_state

        task_success = (
            state.completed_deliveries >= state.total_items
            if self.sim_type == "warehouse"
            else state.task_complete
        )

        return EpisodeResult(
            episode_id=episode_id,
            sim_type=self.sim_type,
            stress_scenario=self.stress_agent.scenario,
            total_ticks=len(tick_rows),
            total_reward=round(total_reward, 4),
            task_success=task_success,
            anomaly_count=anomaly_count,
            tick_rows=tick_rows,
            summary={
                "episode_id":       episode_id,
                "sim_type":         self.sim_type,
                "stress_scenario":  self.stress_agent.scenario,
                "total_ticks":      len(tick_rows),
                "total_reward":     round(total_reward, 4),
                "task_success":     task_success,
                "anomaly_count":    anomaly_count,
                "anomaly_rate_pct": round(anomaly_count / max(1, len(tick_rows)) * 100, 2),
            }
        )

    # ── Row builder ─────────────────────────────────────────────────────────

    def _build_tick_row(self, prev_state: Any, new_state: Any, episode_id: str) -> dict:
        """Flatten state → a single training-data row."""

        if self.sim_type == "warehouse":
            robots     = new_state.robots
            r0         = robots[0] if robots else {}
            row = {
                # Identifiers
                "episode_id":           episode_id,
                "tick":                 new_state.tick,
                "sim_type":             "warehouse",
                # Primary agent state
                "robot0_pos_row":       r0.get("position", [0, 0])[0],
                "robot0_pos_col":       r0.get("position", [0, 0])[1],
                "robot0_battery":       r0.get("battery", 100.0),
                "robot0_carrying":      r0.get("carrying"),
                "robot0_action":        r0.get("last_action", ""),
                "robot0_collisions":    r0.get("collision_count", 0),
                # Environment state
                "completed_deliveries": new_state.completed_deliveries,
                "total_items":          new_state.total_items,
                "completion_rate":      new_state.metadata.get("completion_rate", 0),
                "avg_battery":          new_state.metadata.get("avg_battery", 100),
                "conveyor_jammed":      new_state.conveyor_jammed,
                # Fault / reward signal
                "active_faults":        ",".join(new_state.active_faults) if new_state.active_faults else "",
                "reward":               new_state.reward,
                "done":                 new_state.done,
            }
            # Multi-robot: add robot 1 if present
            if len(robots) > 1:
                r1 = robots[1]
                row.update({
                    "robot1_pos_row":   r1.get("position", [0, 0])[0],
                    "robot1_pos_col":   r1.get("position", [0, 0])[1],
                    "robot1_battery":   r1.get("battery", 100.0),
                    "robot1_carrying":  r1.get("carrying"),
                    "robot1_action":    r1.get("last_action", ""),
                })

        else:  # manipulation
            row = {
                "episode_id":       episode_id,
                "tick":             new_state.tick,
                "sim_type":         "manipulation",
                "joint_shoulder":   new_state.joint_angles[0],
                "joint_elbow":      new_state.joint_angles[1],
                "joint_wrist":      new_state.joint_angles[2],
                "ee_x":             new_state.end_effector[0],
                "ee_y":             new_state.end_effector[1],
                "ee_z":             new_state.end_effector[2],
                "gripper_closed":   new_state.gripper_closed,
                "holding_object":   new_state.holding_object["id"] if new_state.holding_object else None,
                "reach_pct":        new_state.metadata.get("reach_pct", 0),
                "objects_remaining":new_state.metadata.get("objects_remaining", 0),
                "fault":            new_state.fault,
                "reward":           new_state.reward,
                "done":             new_state.done,
                "task_complete":    new_state.task_complete,
            }

        return row
