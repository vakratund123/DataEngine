"""
Stress Agent — deliberately injects adversarial edge cases into simulations.

This is what makes AI7 data valuable:
  real systems almost NEVER fail. Real data has <1% anomaly rate.
  Stress agent can push anomaly rate to 40%+ — covering the full distribution.
  Models trained on this data are far more robust than those trained on real data.
"""
from __future__ import annotations
import random


class StressAgent:
    """
    Higher-level fault orchestrator. Complements the built-in stochastic faults
    in each simulation with deliberate, structured stress scenarios applied at
    the episode level (not just tick level).
    """

    SCENARIOS = [
        "normal",               # baseline — no extra stress
        "heavy_load",           # more items, heavier weights
        "low_battery",          # robots start at 20% battery
        "multi_fault_storm",    # high fault rate
        "partial_sensor_fail",  # 30% of state observations corrupted
        "adversarial_layout",   # obstacles block critical paths
        "fragile_only",         # all items are fragile
        "mislabeled_epidemic",  # 40% of items mislabeled
    ]

    def __init__(self, scenario: str = "normal", seed: int | None = None):
        self.scenario = scenario
        self.rng      = random.Random(seed)

    @classmethod
    def random_scenario(cls, seed: int | None = None) -> "StressAgent":
        rng = random.Random(seed)
        scenario = rng.choice(cls.SCENARIOS)
        return cls(scenario=scenario, seed=seed)

    def modify_spec(self, base_spec: dict) -> dict:
        """Return a modified simulation spec that implements the stress scenario."""
        spec = dict(base_spec)

        if self.scenario == "normal":
            pass

        elif self.scenario == "heavy_load":
            spec["n_items"]  = base_spec.get("n_items", 8) * 2
            spec["n_robots"] = max(1, base_spec.get("n_robots", 2))

        elif self.scenario == "low_battery":
            spec["_initial_battery"] = 20.0
            spec["fault_rate"]       = base_spec.get("fault_rate", 0.10) + 0.05

        elif self.scenario == "multi_fault_storm":
            spec["fault_rate"] = 0.45

        elif self.scenario == "partial_sensor_fail":
            spec["sensor_noise_pct"] = 0.30

        elif self.scenario == "adversarial_layout":
            spec["n_obstacles_extra"] = 6

        elif self.scenario == "fragile_only":
            spec["force_fragile"] = True

        elif self.scenario == "mislabeled_epidemic":
            spec["mislabel_rate"] = 0.40

        spec["stress_scenario"] = self.scenario
        return spec

    def corrupt_observation(self, state_dict: dict) -> dict:
        """
        Optionally corrupt an observation to simulate sensor failure.
        Only active when scenario == 'partial_sensor_fail'.
        """
        if self.scenario != "partial_sensor_fail":
            return state_dict

        corrupted = dict(state_dict)
        if "robots" in corrupted and self.rng.random() < 0.30:
            for r in corrupted["robots"]:
                if self.rng.random() < 0.30:
                    # Corrupt position with noise
                    r["position"] = [
                        r["position"][0] + self.rng.randint(-1, 1),
                        r["position"][1] + self.rng.randint(-1, 1),
                    ]
                    r["battery"] = max(0, r["battery"] + self.rng.uniform(-10, 10))
        return corrupted

    def label_anomaly(self, tick_data: dict) -> dict:
        """Append anomaly label to every tick row — the training signal."""
        tick_data["stress_scenario"]  = self.scenario
        tick_data["is_anomaly"]       = (
            bool(tick_data.get("active_faults")) or
            bool(tick_data.get("fault")) or
            self.scenario in ("multi_fault_storm", "partial_sensor_fail",
                               "adversarial_layout", "mislabeled_epidemic")
        )
        tick_data["anomaly_type"] = (
            ",".join(tick_data.get("active_faults", []) or
                     ([tick_data["fault"]] if tick_data.get("fault") else []))
            or "none"
        )
        return tick_data
