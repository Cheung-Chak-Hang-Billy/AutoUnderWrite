"""Persistent model registry."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

SCHEMA = """
CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    puzzle_id TEXT NOT NULL,
    created_at TEXT NOT NULL,
    config_json TEXT NOT NULL,
    data_hash TEXT DEFAULT '',
    git_commit TEXT DEFAULT ''
);
CREATE TABLE IF NOT EXISTS models (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    model_name TEXT NOT NULL,
    strategy TEXT NOT NULL,
    persona TEXT NOT NULL,
    generation INTEGER DEFAULT 0,
    run_index INTEGER DEFAULT -1,
    fit REAL DEFAULT 0,
    plausibility REAL DEFAULT 0,
    parsimony REAL DEFAULT 0,
    holdout_fit REAL DEFAULT 0,
    total REAL DEFAULT 0,
    referee_score REAL DEFAULT 0,
    stage TEXT NOT NULL,
    error TEXT DEFAULT '',
    record_json TEXT NOT NULL,
    code TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY(experiment_id) REFERENCES experiments(id)
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    experiment_id TEXT NOT NULL,
    model_id INTEGER,
    stage TEXT NOT NULL,
    status TEXT NOT NULL,
    detail TEXT DEFAULT '',
    created_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_models_experiment ON models(experiment_id);
CREATE INDEX IF NOT EXISTS idx_models_total ON models(experiment_id, total DESC);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class Registry:
    def __init__(self, path: str | Path = "runs/registry.sqlite") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._migrate()
            self._conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was first created."""
        columns = {
            str(row["name"]) for row in self._conn.execute("PRAGMA table_info(models)")
        }
        if "run_index" not in columns:
            self._conn.execute(
                "ALTER TABLE models ADD COLUMN run_index INTEGER DEFAULT -1"
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def create_experiment(
        self,
        puzzle_id: str,
        config: Dict[str, Any],
        experiment_id: Optional[str] = None,
        data_hash: str = "",
        git_commit: str = "",
    ) -> str:
        experiment_id = experiment_id or f"{puzzle_id}_{uuid.uuid4().hex[:8]}"
        with self._lock:
            self._conn.execute(
                "INSERT INTO experiments(id, puzzle_id, created_at, config_json, data_hash, git_commit) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (
                    experiment_id,
                    puzzle_id,
                    _now(),
                    json.dumps(config, default=str),
                    data_hash,
                    git_commit,
                ),
            )
            self._conn.commit()
        return experiment_id

    def save_model(self, experiment_id: str, record: Dict[str, Any]) -> int:
        proposal = record.get("proposal") or {}
        model_name = record.get("model_name") or proposal.get("model_name") or "unnamed"
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO models(experiment_id, model_name, strategy, persona, generation, "
                "run_index, fit, plausibility, parsimony, holdout_fit, total, referee_score, "
                "stage, error, record_json, code, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    experiment_id,
                    model_name,
                    record.get("strategy", "random"),
                    record.get("persona", "default"),
                    int(record.get("generation", 0)),
                    int(record.get("run_index", -1)),
                    float(record.get("fit", 0.0)),
                    float(record.get("plausibility", 0.0)),
                    float(record.get("parsimony", 0.0)),
                    float(record.get("holdout_fit", 0.0)),
                    float(record.get("total", 0.0)),
                    float((record.get("referee") or {}).get("score", 0.0)),
                    record.get("stage", "unknown"),
                    record.get("error", ""),
                    json.dumps(record, default=str),
                    record.get("code", ""),
                    _now(),
                ),
            )
            self._conn.commit()
            return int(cursor.lastrowid)

    def log_event(
        self,
        experiment_id: str,
        stage: str,
        status: str,
        model_id: Optional[int] = None,
        detail: str = "",
    ) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO events(experiment_id, model_id, stage, status, detail, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (experiment_id, model_id, stage, status, detail, _now()),
            )
            self._conn.commit()

    def get_models(
        self,
        experiment_id: str,
        successful_only: bool = False,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        query = "SELECT * FROM models WHERE experiment_id = ?"
        params: List[Any] = [experiment_id]
        if successful_only:
            query += " AND stage = 'scored'"
        if min_score is not None:
            query += " AND total >= ?"
            params.append(float(min_score))
        query += " ORDER BY referee_score DESC, total DESC, id ASC"
        with self._lock:
            rows = self._conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def get_top(
        self,
        experiment_id: str,
        k: int = 10,
        min_score: float = 0.0,
        successful_only: bool = True,
    ) -> List[Dict[str, Any]]:
        rows = self.get_models(experiment_id, successful_only=successful_only, min_score=min_score)
        return rows[:k]

    def get_record(self, model_id: int) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute("SELECT * FROM models WHERE id = ?", (model_id,)).fetchone()
        if row is None:
            raise KeyError(f"model not found: {model_id}")
        data = dict(row)
        data["record"] = json.loads(data["record_json"])
        return data

    def list_experiments(self) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM experiments ORDER BY created_at ASC"
            ).fetchall()
        return [dict(row) for row in rows]

    def get_experiment(self, experiment_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM experiments WHERE id = ?", (experiment_id,)
            ).fetchone()
        return dict(row) if row else None

    def count_models(self, experiment_id: str) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM models WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        return int(row["n"]) if row else 0

    def completed_indices(self, experiment_id: str) -> set[int]:
        """Run indices that already have a stored outcome (success or failure)."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT DISTINCT run_index FROM models WHERE experiment_id = ? "
                "AND run_index >= 0",
                (experiment_id,),
            ).fetchall()
        return {int(row["run_index"]) for row in rows}

    def clear_failures(self, experiment_id: str) -> int:
        """Delete non-scored rows so those run indices are attempted again."""
        with self._lock:
            cursor = self._conn.execute(
                "DELETE FROM models WHERE experiment_id = ? AND stage != 'scored'",
                (experiment_id,),
            )
            self._conn.commit()
            return int(cursor.rowcount)

    def latest_usage(self, experiment_id: str) -> Dict[str, Any]:
        with self._lock:
            row = self._conn.execute(
                "SELECT detail FROM events WHERE experiment_id = ? AND stage = 'usage' "
                "ORDER BY id DESC LIMIT 1",
                (experiment_id,),
            ).fetchone()
        if not row:
            return {}
        try:
            return json.loads(row["detail"])
        except (TypeError, ValueError):
            return {}

    def summary(self, experiment_id: str) -> Dict[str, Any]:
        models = self.get_models(experiment_id)
        scored = [m for m in models if m["stage"] == "scored"]
        totals = [float(m["total"]) for m in scored]
        by_strategy: Dict[str, Dict[str, Any]] = {}
        for m in scored:
            bucket = by_strategy.setdefault(m["strategy"], {"n": 0, "mean": 0.0, "max": 0.0})
            bucket["n"] += 1
            bucket["mean"] += float(m["total"])
            bucket["max"] = max(bucket["max"], float(m["total"]))
        for bucket in by_strategy.values():
            if bucket["n"]:
                bucket["mean"] = bucket["mean"] / bucket["n"]
        totals_sorted = sorted(totals)
        median = 0.0
        if totals_sorted:
            mid = len(totals_sorted) // 2
            median = (
                totals_sorted[mid]
                if len(totals_sorted) % 2
                else (totals_sorted[mid - 1] + totals_sorted[mid]) / 2
            )
        return {
            "experiment_id": experiment_id,
            "n_models": len(models),
            "n_scored": len(scored),
            "mean": sum(totals) / len(totals) if totals else 0.0,
            "median": median,
            "best": max(totals) if totals else 0.0,
            "best_referee": max((float(m.get("referee_score", 0.0)) for m in scored), default=0.0),
            "mean_referee": (
                sum(float(m.get("referee_score", 0.0)) for m in scored) / len(scored)
                if scored
                else 0.0
            ),
            "models_ge_60": sum(1 for t in totals if t >= 60),
            "models_ge_80": sum(1 for t in totals if t >= 80),
            "by_strategy": by_strategy,
            "llm_usage": self.latest_usage(experiment_id),
        }

    def export_jsonl(self, experiment_id: str, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as handle:
            for model in self.get_models(experiment_id):
                handle.write(json.dumps(model, default=str) + "\n")
        return path
