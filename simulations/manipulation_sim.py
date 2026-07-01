"""
Robot Arm Manipulation Simulation.

Models: reach, grasp, lift, rotate, place with physics-based constraints.
Edge cases: slip, overreach, fragile item damage, incorrect target.
"""
from __future__ import annotations
import random
import math
from dataclasses import dataclass
from typing import Optional

@dataclass
class ArmState:
    tick: int
    joint_angles: list[float]      # shoulder, elbow, wrist (degrees)
    end_effector: list[float]      # [x, y, z] world coordinates
    gripper_closed: bool
    holding_object: Optional[dict]
    target_object: Optional[dict]
    target_position: list[float]
    task_complete: bool
    fault: Optional[str]
    reward: float
    done: bool
    metadata: dict


class ManipulationSim:
    """
    3-DOF robot arm simulation for pick-and-place manipulation tasks.
    workspace: 1m x 1m x 0.5m above table surface
    """

    ACTIONS = [
        "extend_shoulder", "retract_shoulder",
        "extend_elbow",    "retract_elbow",
        "extend_wrist",    "retract_wrist",
        "close_gripper",   "open_gripper",
        "wait"
    ]
    JOINT_SPEED   = 5.0    # degrees per tick
    ARM_LENGTHS   = [0.35, 0.30, 0.15]  # segments in metres
    WORKSPACE_MAX = 0.70   # max reach in metres

    def __init__(self, spec: dict):
        self.episode_len  = spec.get("episode_len", 150)
        self.fault_rate   = spec.get("fault_rate", 0.08)
        self.rng          = random.Random(spec.get("seed", None))
        self.tick         = 0

        # Arm state
        self.joints       = [0.0, 45.0, -30.0]   # shoulder, elbow, wrist
        self.gripper_open = True
        self.holding: Optional[dict] = None

        # Spawn objects on the table
        self.objects = self._spawn_objects(spec.get("n_objects", 3))
        self.target_position = [
            round(self.rng.uniform(0.1, 0.8), 3),
            round(self.rng.uniform(0.1, 0.8), 3),
            0.0
        ]
        self.task_complete = False
        self.current_fault: Optional[str] = None

    # ── FK ──────────────────────────────────────────────────────────────────

    def _forward_kinematics(self) -> list[float]:
        """Compute end-effector position from joint angles."""
        a0 = math.radians(self.joints[0])
        a1 = math.radians(self.joints[1])
        a2 = math.radians(self.joints[2])
        l0, l1, l2 = self.ARM_LENGTHS
        x = (l0 * math.cos(a0) + l1 * math.cos(a0 + a1)
             + l2 * math.cos(a0 + a1 + a2))
        y = (l0 * math.sin(a0) + l1 * math.sin(a0 + a1)
             + l2 * math.sin(a0 + a1 + a2))
        z = max(0.0, 0.20 + 0.15 * math.sin(a2))
        return [round(x, 4), round(y, 4), round(z, 4)]

    # ── Objects ─────────────────────────────────────────────────────────────

    def _spawn_objects(self, n: int) -> list[dict]:
        objs = []
        for i in range(n):
            objs.append({
                "id": f"obj_{i}",
                "position": [
                    round(self.rng.uniform(0.1, 0.65), 3),
                    round(self.rng.uniform(0.1, 0.65), 3),
                    0.0
                ],
                "weight": round(self.rng.uniform(0.1, 2.0), 3),
                "fragile": self.rng.random() < 0.2,
                "irregular_shape": self.rng.random() < 0.15,
                "picked": False,
                "placed": False,
            })
        return objs

    # ── Step ────────────────────────────────────────────────────────────────

    def step(self, action: str) -> ArmState:
        self.current_fault = None
        reward = -0.01

        # Fault injection
        reward += self._stochastic_faults()

        # Apply action
        reward += self._apply(action)

        # Check success
        if self.holding and self._near(self._forward_kinematics(), self.target_position, tol=0.05):
            if not self.gripper_open:
                pass  # still carrying
            else:
                # placed!
                self.holding["placed"] = True
                self.holding = None
                self.task_complete = True
                reward += 20.0

        self.tick += 1
        done = self.tick >= self.episode_len or self.task_complete
        ee = self._forward_kinematics()

        return ArmState(
            tick=self.tick,
            joint_angles=self.joints[:],
            end_effector=ee,
            gripper_closed=not self.gripper_open,
            holding_object=dict(self.holding) if self.holding else None,
            target_object=next((o for o in self.objects if not o["picked"]), None),
            target_position=self.target_position[:],
            task_complete=self.task_complete,
            fault=self.current_fault,
            reward=round(reward, 4),
            done=done,
            metadata={
                "tick": self.tick,
                "episode_len": self.episode_len,
                "reach_pct": round(self._reach_fraction(), 4),
                "objects_remaining": sum(1 for o in self.objects if not o["placed"]),
            }
        )

    def _apply(self, action: str) -> float:
        speed = self.JOINT_SPEED
        map_ = {
            "extend_shoulder":  (0, +speed),
            "retract_shoulder": (0, -speed),
            "extend_elbow":     (1, +speed),
            "retract_elbow":    (1, -speed),
            "extend_wrist":     (2, +speed),
            "retract_wrist":    (2, -speed),
        }
        reward = 0.0
        if action in map_:
            idx, delta = map_[action]
            self.joints[idx] = max(-180.0, min(180.0, self.joints[idx] + delta))
            # Overreach check
            if self._reach_fraction() > 1.0:
                self.joints[idx] -= delta  # undo
                self.current_fault = "overreach"
                reward -= 0.5

        elif action == "close_gripper":
            self.gripper_open = False
            ee = self._forward_kinematics()
            for obj in self.objects:
                if not obj["picked"] and self._near(ee, obj["position"], tol=0.06):
                    slip = self.rng.random() < (0.1 + (0.2 if obj["irregular_shape"] else 0))
                    if not slip:
                        obj["picked"] = True
                        self.holding = obj
                        reward += 5.0
                    else:
                        self.current_fault = "grasp_slip"
                        reward -= 1.0
                    break

        elif action == "open_gripper":
            if self.holding:
                self.holding["picked"] = False
                self.holding = None
            self.gripper_open = True

        return reward

    def _stochastic_faults(self) -> float:
        if self.rng.random() > self.fault_rate:
            return 0.0
        fault = self.rng.choice(["vibration", "joint_slip", "sensor_noise", "payload_shift"])
        self.current_fault = fault
        if fault == "joint_slip":
            idx = self.rng.randint(0, 2)
            self.joints[idx] += self.rng.uniform(-8, 8)
        elif fault == "payload_shift":
            if self.holding:
                self.holding["weight"] *= self.rng.uniform(0.8, 1.2)
        return -0.3

    def _reach_fraction(self) -> float:
        ee = self._forward_kinematics()
        dist = math.sqrt(ee[0]**2 + ee[1]**2)
        return dist / self.WORKSPACE_MAX

    @staticmethod
    def _near(a: list[float], b: list[float], tol: float) -> bool:
        return math.sqrt(sum((x - y)**2 for x, y in zip(a, b))) < tol

    def reset(self) -> ArmState:
        self.__init__({"episode_len": self.episode_len, "fault_rate": self.fault_rate})
        ee = self._forward_kinematics()
        return ArmState(tick=0, joint_angles=self.joints[:], end_effector=ee,
                        gripper_closed=False, holding_object=None,
                        target_object=self.objects[0] if self.objects else None,
                        target_position=self.target_position[:],
                        task_complete=False, fault=None, reward=0.0, done=False,
                        metadata={"tick": 0, "episode_len": self.episode_len,
                                  "reach_pct": 0.0, "objects_remaining": len(self.objects)})
