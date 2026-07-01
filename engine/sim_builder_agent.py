"""
SimBuilder Agent — interprets a plain-English simulation description
and returns a structured SimulationSpec used by the DataEngine.

Uses Gemini if available; falls back to keyword-based parsing.
"""
from __future__ import annotations
import json
import re
from dataclasses import dataclass


@dataclass
class SimulationSpec:
    sim_type: str       # "warehouse" | "manipulation"
    spec: dict          # kwargs passed to the simulation constructor
    description: str    # original human description
    builder_notes: str  # how the spec was derived


class SimBuilderAgent:
    """
    Expert simulation engineer agent.
    Given a description like:
      "A chaotic warehouse with 4 robots, narrow aisles, fragile parcels"
    it outputs: SimulationSpec(sim_type="warehouse", spec={...})
    """

    def __init__(self, api_key: str = ""):
        self.api_key = api_key
        self._gemini = None
        if api_key:
            try:
                import google.generativeai as genai
                genai.configure(api_key=api_key)
                self._gemini = genai.GenerativeModel("gemini-1.5-flash")
            except Exception:
                pass

    # ── Public ──────────────────────────────────────────────────────────────

    def build(self, description: str) -> SimulationSpec:
        """Parse description → SimulationSpec."""
        if self._gemini:
            return self._build_with_gemini(description)
        return self._build_rule_based(description)

    # ── Gemini path ─────────────────────────────────────────────────────────

    def _build_with_gemini(self, description: str) -> SimulationSpec:
        prompt = f"""
You are an expert physical simulation engineer.
Given a description of a physical environment, output a JSON simulation spec.

Available simulation types:
- "warehouse": 2D grid pick-and-place robotics
- "manipulation": 3-DOF robot arm manipulation

Description: {description}

Return ONLY valid JSON in this exact format:
{{
  "sim_type": "warehouse" or "manipulation",
  "spec": {{
    "rows": <int 8-20>,
    "cols": <int 8-20>,
    "n_robots": <int 1-5>,
    "n_items": <int 4-20>,
    "n_shelves": <int 3-10>,
    "episode_len": <int 100-300>,
    "fault_rate": <float 0.05-0.50>
  }},
  "builder_notes": "<brief explanation of design choices>"
}}

For manipulation sims, the spec should only include:
  episode_len, fault_rate, n_objects (int 2-8).

Be creative with the spec based on the description.
If description mentions chaos/stress/adversarial, increase fault_rate.
If it mentions small/tight space, decrease rows/cols.
If it mentions many robots or heavy load, increase n_robots and n_items.
"""
        try:
            resp   = self._gemini.generate_content(prompt)
            text   = resp.text.strip()
            # Strip markdown code fences if present
            text   = re.sub(r"```(?:json)?", "", text).strip().strip("`")
            parsed = json.loads(text)
            return SimulationSpec(
                sim_type=parsed["sim_type"],
                spec=parsed["spec"],
                description=description,
                builder_notes=parsed.get("builder_notes", "Gemini-designed"),
            )
        except Exception as e:
            # Fallback to rule-based if Gemini fails
            spec = self._build_rule_based(description)
            spec.builder_notes += f" [Gemini fallback: {e}]"
            return spec

    # ── Rule-based fallback ─────────────────────────────────────────────────

    def _build_rule_based(self, description: str) -> SimulationSpec:
        desc = description.lower()

        # Determine sim type
        arm_keywords  = ["arm", "manipul", "grasp", "joint", "reach", "pick place"]
        is_arm = any(kw in desc for kw in arm_keywords)
        sim_type = "manipulation" if is_arm else "warehouse"

        notes = f"Rule-based parse of: '{description[:80]}'"

        if sim_type == "manipulation":
            spec = {
                "episode_len": 200,
                "fault_rate":  0.10 if "stable" in desc else 0.15,
                "n_objects":   2 if "simple" in desc else 4,
            }
            if any(w in desc for w in ["chaos", "hard", "stress", "adversar"]):
                spec["fault_rate"] = 0.30
            notes += " → manipulation sim"

        else:
            # warehouse
            n_robots = 2
            n_items  = 8
            fault_rate = 0.10
            rows, cols = 10, 12

            if any(w in desc for w in ["large", "big", "massive", "huge"]):
                rows, cols = 15, 18; n_items = 16
            if any(w in desc for w in ["small", "tiny", "compact"]):
                rows, cols = 7, 8; n_items = 5
            if any(w in desc for w in ["many robot", "fleet", "swarm", "4 robot", "5 robot"]):
                n_robots = 4
            if any(w in desc for w in ["3 robot"]):
                n_robots = 3
            if any(w in desc for w in ["chaotic", "chaos", "storm", "adversar", "stress"]):
                fault_rate = 0.35
            if any(w in desc for w in ["fragile", "delicate"]):
                fault_rate += 0.05

            spec = {
                "rows": rows, "cols": cols,
                "n_robots": n_robots, "n_items": n_items,
                "n_shelves": max(3, n_items // 2),
                "episode_len": 200,
                "fault_rate": min(fault_rate, 0.50),
            }
            notes += f" → warehouse {rows}×{cols}, {n_robots} robots, {n_items} items"

        return SimulationSpec(
            sim_type=sim_type, spec=spec,
            description=description, builder_notes=notes
        )
