"""
Dataset Builder — collects episode results and packages them as
labeled Parquet datasets with a JSON catalog sidecar.
"""
from __future__ import annotations
import json
import uuid
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from engine.runner_agent import EpisodeResult


class DatasetBuilder:
    """
    Accumulates episode results and writes organized output:
      output/<job_id>/
        dataset.parquet          ← full trajectory table (what buyers get)
        catalog.json             ← metadata sidecar
        episodes_summary.csv     ← per-episode summary
    """

    def __init__(self, output_dir: Path):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self._episodes: list[EpisodeResult] = []

    def add_episode(self, result: EpisodeResult):
        self._episodes.append(result)

    def build(self, job_id: str, meta: dict) -> dict:
        """Finalize and write the dataset. Returns catalog entry."""
        all_rows = []
        for ep in self._episodes:
            all_rows.extend(ep.tick_rows)

        if not all_rows:
            return {"error": "no data"}

        df = pd.DataFrame(all_rows)

        # Parquet — primary deliverable
        parquet_path = self.output_dir / "dataset.parquet"
        df.to_parquet(parquet_path, index=False, compression="snappy")

        # Episode summary CSV
        summaries = [ep.summary for ep in self._episodes]
        pd.DataFrame(summaries).to_csv(
            self.output_dir / "episodes_summary.csv", index=False
        )

        # Catalog sidecar
        anomaly_count = int(df.get("is_anomaly", pd.Series(dtype=bool)).sum()) \
                        if "is_anomaly" in df.columns else 0
        catalog = {
            "job_id":            job_id,
            "created_at":        datetime.now(timezone.utc).isoformat(),
            "sim_type":          meta.get("sim_type", "unknown"),
            "description":       meta.get("description", ""),
            "stress_scenarios":  list({ep.stress_scenario for ep in self._episodes}),
            "n_episodes":        len(self._episodes),
            "n_rows":            len(df),
            "n_columns":         len(df.columns),
            "columns":           list(df.columns),
            "anomaly_rows":      anomaly_count,
            "anomaly_rate_pct":  round(anomaly_count / max(1, len(df)) * 100, 2),
            "total_reward":      round(sum(ep.total_reward for ep in self._episodes), 2),
            "success_rate_pct":  round(
                sum(ep.task_success for ep in self._episodes) / max(1, len(self._episodes)) * 100, 2
            ),
            "parquet_path":      str(parquet_path),
            "output_dir":        str(self.output_dir),
            "builder_notes":     meta.get("builder_notes", ""),
        }

        with open(self.output_dir / "catalog.json", "w") as f:
            json.dump(catalog, f, indent=2)

        return catalog
