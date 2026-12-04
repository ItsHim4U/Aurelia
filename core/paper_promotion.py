"""Phase 4B (Paper-Sim, Seat #6C) XAU/USD strategy promotion gate."""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

from psycopg.types.json import Jsonb

from aurelia.shadow_tracker import build_candidate_evidence_bundle

__all__ = [
    "MAX_PAPER_DD_PCT",
    "MIN_PAPER_PROFIT_FACTOR",
    "MIN_PAPER_TRADES",
    "build_candidate_evidence_bundle",
    "evaluate_and_register_paper_candidate",
    "promote_paper_candidate",
]

logger = logging.getLogger(__name__)

MIN_PAPER_TRADES = 100
MIN_PAPER_PROFIT_FACTOR = 1.20
MAX_PAPER_DD_PCT = 30.0

_CANDIDATE_COLUMNS: tuple[str, ...] = (
    "candidate_id",
    "task_id",
    "execution_id",
    "qa_id",
    "strategy_name",
    "timeframe",
    "metrics_json",
    "red_team_notes",
    "status",
    "promoted_at",
    "created_at",
)


def _normalize_seat_id(raw_seat: Any) -> str:
    return str(raw_seat or "").strip().lstrip("#")


def _row_to_candidate(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    if isinstance(row, Mapping):
        data = dict(row)
    else:
        data = {
            col: (row[idx] if idx < len(row) else None)
            for idx, col in enumerate(_CANDIDATE_COLUMNS)
        }

    metrics = data.get("metrics_json")
    if isinstance(metrics, str):
        try:
            metrics = json.loads(metrics)
        except json.JSONDecodeError:
            metrics = {}
    if not isinstance(metrics, Mapping):
        metrics = {}

    return {
        "candidate_id": str(data.get("candidate_id") or "") or None,
        "task_id": str(data.get("task_id") or ""),
        "execution_id": str(data.get("execution_id") or "") or None,
        "qa_id": str(data.get("qa_id") or "") or None,
        "strategy_name": str(data.get("strategy_name") or ""),
        "timeframe": str(data.get("timeframe") or ""),
        "metrics_json": dict(metrics),
        "red_team_notes": data.get("red_team_notes"),
        "status": str(data.get("status") or "eligible"),
        "promoted_at": data.get("promoted_at"),
        "created_at": data.get("created_at"),
    }


def _extract_paper_metrics(artifact_json: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """Extract trade_count, profit_factor, and max_dd_pct from a Seat #4 artifact."""
    if not isinstance(artifact_json, Mapping):
        return None

    metrics_block: Mapping[str, Any] = {}
    for key in ("backtest_metrics", "metrics"):
        candidate = artifact_json.get(key)
        if isinstance(candidate, Mapping):
            metrics_block = candidate
            break

    raw_trades = metrics_block.get(
        "trade_count",
        metrics_block.get(
            "executed_trades",
            artifact_json.get("trade_count", artifact_json.get("executed_trades")),
        ),
    )
    raw_pf = metrics_block.get(
        "profit_factor",
        artifact_json.get("profit_factor"),
    )
    raw_dd = metrics_block.get(
        "max_dd_pct",
        metrics_block.get(
            "max_drawdown_pct",
            artifact_json.get("max_dd_pct", artifact_json.get("max_drawdown_pct")),
        ),
    )

    if raw_trades is None or raw_pf is None or raw_dd is None:
        return None

    try:
        trade_count = int(raw_trades)
        profit_factor = float(raw_pf)
        max_dd_pct = float(raw_dd)
    except (TypeError, ValueError):
        return None

    strategy_spec = artifact_json.get("strategy_spec")
    spec_map = strategy_spec if isinstance(strategy_spec, Mapping) else {}
    timeframe = str(
        metrics_block.get("timeframe")
        or artifact_json.get("timeframe")
        or spec_map.get("timeframe")
        or "15m"
    ).strip()

    extracted: dict[str, Any] = {
        "trade_count": trade_count,
        "profit_factor": round(profit_factor, 4),
        "max_dd_pct": round(max_dd_pct, 2),
        "timeframe": timeframe,
    }
    for opt_key in (
        "win_rate",
        "expectancy_usd",
        "net_pnl_usd",
        "max_drawdown_usd",
        "archetype",
        "session_window",
        "rr_ratio",
        "spec_hash",
        "git_head",
    ):
        val = metrics_block.get(opt_key)
        if val is None:
            val = artifact_json.get(opt_key, spec_map.get(opt_key))
        if val is not None:
            extracted[opt_key] = val

    for bound_key in ("session_start_utc", "session_end_utc"):
        if spec_map.get(bound_key) is not None:
            extracted[bound_key] = spec_map[bound_key]

    return extracted


def _resolve_strategy_name(
    task_row: Mapping[str, Any] | None,
    artifact_json: Mapping[str, Any] | None,
) -> str:
    if isinstance(artifact_json, Mapping):
        if artifact_json.get("strategy_name"):
            return str(artifact_json["strategy_name"]).strip()[:120]
        spec = artifact_json.get("strategy_spec")
        if isinstance(spec, Mapping) and spec.get("entry_rule"):
            return str(spec["entry_rule"]).strip()[:120]
    if isinstance(task_row, Mapping):
        prompt = str(task_row.get("counter_proposal") or task_row.get("user_prompt") or "").strip()
        if prompt:
            return " ".join(prompt.split())[:120]
    return "XAU/USD Strategy"


def evaluate_and_register_paper_candidate(
    task_row: Mapping[str, Any] | None,
    execution: Any,
    qa_verdict: Any,
    db_pool: Any,
) -> dict[str, Any] | None:
    """Register a Seat #4 XAU strategy in `paper_candidates` if all Phase 4B gates pass."""
    if execution is None or qa_verdict is None:
        return None
    if _normalize_seat_id(getattr(execution, "seat_id", None)) != "4":
        return None
    if getattr(qa_verdict, "passed", False) is not True:
        return None

    red_team_notes = str(getattr(qa_verdict, "red_team_notes", "") or "").strip()
    if not red_team_notes:
        return None

    artifact_json = getattr(execution, "artifact_json", None)
    from core.pod_dispatcher import validate_lineage_equality

    lineage_ok, lineage_err = validate_lineage_equality(
        artifact_json,
        task_row=task_row,
        qa_verdict=qa_verdict,
    )
    if not lineage_ok:
        logger.warning(
            "Paper promotion blocked for task %s due to lineage mismatch: %s",
            getattr(execution, "task_id", "?"),
            lineage_err,
        )
        return None

    metrics = _extract_paper_metrics(artifact_json)
    if metrics is None:
        return None

    if (
        metrics["trade_count"] < MIN_PAPER_TRADES
        or metrics["profit_factor"] < MIN_PAPER_PROFIT_FACTOR
        or metrics["max_dd_pct"] > MAX_PAPER_DD_PCT
    ):
        return None

    task_id = str(
        getattr(execution, "task_id", "") or (task_row or {}).get("task_id") or ""
    ).strip()
    if not task_id:
        return None

    execution_id = getattr(execution, "execution_id", None)
    qa_id = getattr(qa_verdict, "qa_id", None)
    strategy_name = _resolve_strategy_name(task_row, artifact_json)
    timeframe = str(metrics.get("timeframe") or "15m")

    if db_pool is None:
        return {
            "candidate_id": str(uuid4()),
            "task_id": task_id,
            "execution_id": execution_id,
            "qa_id": qa_id,
            "strategy_name": strategy_name,
            "timeframe": timeframe,
            "metrics_json": metrics,
            "red_team_notes": red_team_notes,
            "status": "eligible",
            "promoted_at": None,
            "created_at": None,
        }

    upsert_sql = """
        INSERT INTO paper_candidates (
            task_id, execution_id, qa_id, strategy_name, timeframe,
            metrics_json, red_team_notes, status
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, 'eligible')
        ON CONFLICT (task_id) DO UPDATE SET
            execution_id = EXCLUDED.execution_id,
            qa_id = EXCLUDED.qa_id,
            strategy_name = EXCLUDED.strategy_name,
            timeframe = EXCLUDED.timeframe,
            metrics_json = EXCLUDED.metrics_json,
            red_team_notes = EXCLUDED.red_team_notes,
            status = CASE
                WHEN paper_candidates.status = 'promoted' THEN 'promoted'
                ELSE 'eligible'
            END
        RETURNING candidate_id, task_id, execution_id, qa_id, strategy_name,
                  timeframe, metrics_json, red_team_notes, status, promoted_at, created_at
    """
    with db_pool.connection() as conn:
        row = conn.execute(
            upsert_sql,
            (
                task_id,
                execution_id,
                qa_id,
                strategy_name,
                timeframe,
                Jsonb(metrics),
                red_team_notes,
            ),
        ).fetchone()
    return _row_to_candidate(row)


def promote_paper_candidate(task_id_prefix: str, db_pool: Any) -> dict[str, Any] | None:
    """Promote an eligible (or already promoted) paper candidate by full UUID or hex prefix."""
    prefix = (task_id_prefix or "").strip().lower()
    if not prefix or db_pool is None:
        return None

    promote_sql = """
        UPDATE paper_candidates
        SET status = 'promoted',
            promoted_at = COALESCE(promoted_at, NOW())
        WHERE (task_id::text = %s OR task_id::text LIKE %s)
          AND status IN ('eligible', 'promoted')
        RETURNING candidate_id, task_id, execution_id, qa_id, strategy_name,
                  timeframe, metrics_json, red_team_notes, status, promoted_at, created_at
    """
    with db_pool.connection() as conn:
        row = conn.execute(promote_sql, (prefix, f"{prefix}%")).fetchone()
    return _row_to_candidate(row)


def list_paper_candidates(db_pool: Any, limit: int = 10) -> list[dict[str, Any]]:
    """Return recent eligible and promoted Paper-Sim candidates ordered by created_at DESC."""
    if db_pool is None:
        return []

    list_sql = """
        SELECT candidate_id, task_id, execution_id, qa_id, strategy_name,
               timeframe, metrics_json, red_team_notes, status, promoted_at, created_at
        FROM paper_candidates
        WHERE status IN ('eligible', 'promoted')
        ORDER BY created_at DESC
        LIMIT %s
    """
    with db_pool.connection() as conn:
        rows = conn.execute(list_sql, (max(1, int(limit)),)).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        cand = _row_to_candidate(row)
        if cand is not None:
            results.append(cand)
    return results
