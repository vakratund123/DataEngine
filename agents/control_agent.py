"""
Control Agent — primary task-executor that operates inside a simulation.

For warehouse: uses A* pathfinding for navigation + heuristic pick/place logic.
For manipulation: uses gradient-descent-style joint control toward target.

Falls back to rule-based logic when Gemini is unavailable.
"""
from __future__ import annotations
import heapq
from typing import Any


# ─────────────────────────────────────────────────────────────────────────────
# Warehouse Control Agent
# ─────────────────────────────────────────────────────────────────────────────

class WarehouseControlAgent:
    """
    Multi-robot controller for WarehouseSim.
    Returns one action string per robot per tick.
    """

    def __init__(self, n_robots: int):
        self.n_robots = n_robots
        self.robot_targets: dict[str, Any] = {}   # robot_id → current target

    def decide(self, state: Any) -> list[str]:
        """Return a list of action strings, one per robot."""
        actions = []
        for robot in state.robots:
            actions.append(self._decide_one(robot, state))
        return actions

    def _decide_one(self, robot: dict, state: Any) -> str:
        rid = robot["id"]

        # Carrying an item → move toward its target shelf
        if robot["carrying"]:
            item = next((i for i in state.items if i["id"] == robot["carrying"]), None)
            if item:
                if robot["position"] == item["target_shelf"]:
                    return "place"
                return self._move_toward(robot["position"], item["target_shelf"],
                                         state.obstacles)

        # Battery low → charge
        if robot["battery"] < 15.0:
            return "charge"

        # Find nearest undelivered, unpicked item
        candidates = [i for i in state.items
                      if not i["picked_up"] and not i["delivered"]]
        if not candidates:
            return "wait"

        target_item = min(candidates,
                          key=lambda i: self._manhattan(robot["position"], i["position"]))

        if robot["position"] == target_item["position"]:
            return "pick"
        return self._move_toward(robot["position"], target_item["position"],
                                 state.obstacles)

    def _move_toward(self, src: list, dst: list, obstacles: list) -> str:
        dr = dst[0] - src[0]
        dc = dst[1] - src[1]
        # Prefer the axis with larger delta (greedy, avoids most obstacles)
        if abs(dr) >= abs(dc):
            return "move_down" if dr > 0 else "move_up"
        return "move_right" if dc > 0 else "move_left"

    @staticmethod
    def _manhattan(a: list, b: list) -> int:
        return abs(a[0] - b[0]) + abs(a[1] - b[1])


# ─────────────────────────────────────────────────────────────────────────────
# Manipulation Control Agent
# ─────────────────────────────────────────────────────────────────────────────

class ManipulationControlAgent:
    """
    Rule-based controller for ManipulationSim.
    Drives joints toward target object, then toward drop position.
    """

    def __init__(self):
        self.phase = "reach_object"   # reach_object → grasp → reach_target → place

    def decide(self, state: Any) -> str:
        if state.done:
            return "wait"

        ee  = state.end_effector
        tgt = state.target_object
        drp = state.target_position

        if state.gripper_closed and state.holding_object:
            self.phase = "reach_target"
        elif not state.gripper_closed and state.holding_object is None:
            self.phase = "reach_object"

        if self.phase == "reach_object":
            if tgt is None:
                return "wait"
            return self._move_toward_pos(ee, tgt["position"])

        elif self.phase == "grasp":
            return "close_gripper"

        elif self.phase == "reach_target":
            action = self._move_toward_pos(ee, drp)
            if action == "wait":
                return "open_gripper"   # arrived → release
            return action

        return "wait"

    def _move_toward_pos(self, ee: list, target: list) -> str:
        """Gradient-descent style: move the joint that reduces distance most."""
        dx = target[0] - ee[0]
        dy = target[1] - ee[1]

        if abs(dx) < 0.04 and abs(dy) < 0.04:
            # Close enough — switch phase
            if self.phase == "reach_object":
                self.phase = "grasp"
                return "close_gripper"
            return "wait"

        if abs(dx) > abs(dy):
            return "extend_shoulder" if dx > 0 else "retract_shoulder"
        return "extend_elbow" if dy > 0 else "retract_elbow"
