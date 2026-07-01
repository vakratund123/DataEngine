"""
DataEngine — Master Orchestrator

Flow:
  1. Accept a plain-English description + config
  2. SimBuilderAgent interprets description → SimulationSpec
  3. For each scenario: pick a StressAgent scenario, build sim, run RunnerAgent
  4. DatasetBuilder collects all episodes → writes Parquet + catalog

Usage (CLI):
  python -m engine.data_engine \
    --description "Large warehouse with 3 robots under heavy load" \
    --scenarios 20 \
    --output ./output/my_first_dataset
"""
from __future__ import annotations
import argparse
import uuid
import json
import sys
from pathlib import Path
from datetime import datetime, timezone

# Allow running as __main__ from any directory
sys.path.insert(0, str(Path(__file__).parent.parent))

from config import GEMINI_API_KEY, DEFAULT_SCENARIOS, OUTPUT_DIR
from engine.sim_builder_agent import SimBuilderAgent
from engine.runner_agent import RunnerAgent
from engine.dataset_builder import DatasetBuilder
from agents.stress_agent import StressAgent
from simulations.sim_registry import get_simulation


class DataEngine:
    """
    Master orchestrator for the Physical Synthetic Data Engine.
    """

    def __init__(self, api_key: str = GEMINI_API_KEY):
        self.sim_builder = SimBuilderAgent(api_key=api_key)
        self.jobs: dict[str, dict] = {}   # in-memory job store

    def run(
        self,
        description: str,
        n_scenarios: int = DEFAULT_SCENARIOS,
        output_dir: Path | None = None,
        job_id: str | None = None,
        on_progress=None,
    ) -> dict:
        """
        Full pipeline: description → simulations → dataset.
        Returns catalog dict.
        """
        job_id     = job_id or str(uuid.uuid4())[:8]
        output_dir = Path(output_dir) if output_dir else OUTPUT_DIR / job_id

        # Register job
        self.jobs[job_id] = {
            "job_id":      job_id,
            "status":      "building",
            "description": description,
            "started_at":  datetime.now(timezone.utc).isoformat(),
            "scenarios_done": 0,
            "n_scenarios":    n_scenarios,
            "output_dir": str(output_dir),
        }

        # ── Step 1: SimBuilder interprets description ──────────────────────
        print(f"\n[DataEngine] Job {job_id} — SimBuilder parsing description...")
        sim_spec = self.sim_builder.build(description)
        print(f"[DataEngine]   -> {sim_spec.sim_type} sim | {sim_spec.builder_notes}")

        self.jobs[job_id]["sim_type"]      = sim_spec.sim_type
        self.jobs[job_id]["builder_notes"] = sim_spec.builder_notes

        # ── Step 2: Run scenarios ──────────────────────────────────────────
        dataset_builder = DatasetBuilder(output_dir)
        stress_scenarios = StressAgent.SCENARIOS
        self.jobs[job_id]["status"] = "running"

        for i in range(n_scenarios):
            # Rotate through stress scenarios for diversity
            scenario_name = stress_scenarios[i % len(stress_scenarios)]
            stress_agent  = StressAgent(scenario=scenario_name, seed=i)
            modified_spec = stress_agent.modify_spec(sim_spec.spec)
            modified_spec["seed"] = i

            # Build simulation
            sim = get_simulation(sim_spec.sim_type, modified_spec)

            # Run episode
            runner     = RunnerAgent(sim_type=sim_spec.sim_type, stress_agent=stress_agent)
            episode_id = f"{job_id}_ep{i:04d}"
            result     = runner.run_episode(sim, episode_id)

            dataset_builder.add_episode(result)
            self.jobs[job_id]["scenarios_done"] = i + 1

            if on_progress:
                on_progress(i + 1, n_scenarios, result.summary)

            print(
                f"[DataEngine]   Episode {i+1:>3}/{n_scenarios} "
                f"scenario={scenario_name:<22} "
                f"ticks={result.total_ticks:<4} "
                f"reward={result.total_reward:>8.2f} "
                f"anomalies={result.anomaly_count}"
            )

        # ── Step 3: Build dataset ──────────────────────────────────────────
        self.jobs[job_id]["status"] = "packaging"
        catalog = dataset_builder.build(job_id=job_id, meta={
            "sim_type":      sim_spec.sim_type,
            "description":   description,
            "builder_notes": sim_spec.builder_notes,
        })

        self.jobs[job_id].update({
            "status":      "done",
            "catalog":     catalog,
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })

        print(f"\n[DataEngine] ✓ Job {job_id} complete!")
        print(f"             Rows: {catalog['n_rows']}")
        print(f"             Anomaly rate: {catalog['anomaly_rate_pct']}%")
        print(f"             Success rate: {catalog['success_rate_pct']}%")
        print(f"             Output: {output_dir}")

        return catalog

    def get_job(self, job_id: str) -> dict:
        return self.jobs.get(job_id, {"error": "job not found"})

    def list_datasets(self) -> list[dict]:
        catalogs = []
        for path in OUTPUT_DIR.glob("*/catalog.json"):
            try:
                with open(path) as f:
                    catalogs.append(json.load(f))
            except Exception:
                pass
        return catalogs


# ── CLI entrypoint ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Physical Synthetic Data Engine")
    parser.add_argument("--description", required=True,
                        help='Plain-English simulation description')
    parser.add_argument("--scenarios", type=int, default=20,
                        help="Number of scenarios/episodes to run")
    parser.add_argument("--output", default=None,
                        help="Output directory (default: ./output/<job_id>)")
    args = parser.parse_args()

    engine  = DataEngine()
    catalog = engine.run(
        description  = args.description,
        n_scenarios  = args.scenarios,
        output_dir   = args.output,
    )
    print("\nCatalog:")
    print(json.dumps(catalog, indent=2))


if __name__ == "__main__":
    main()
