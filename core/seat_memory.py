"""Scoped institutional memory (`seat_memory`) for Department Heads (#1, #4, #6) & #1-#3."""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from typing import Any

logger = logging.getLogger(__name__)


def _normalize_seat_key(seat_id: str) -> str:
    """Lazily import `normalize_roster_seat_key` to avoid circular imports with `aurelia`."""
    from aurelia.config import normalize_roster_seat_key

    return normalize_roster_seat_key(seat_id)

VALID_DEPARTMENTS: frozenset[str] = frozenset({"xau", "engineering", "assurance"})
VALID_MEMORY_CATEGORIES: frozenset[str] = frozenset({"mistake", "ruling", "invariant"})
SCOPED_MEMORY_SEATS: frozenset[str] = frozenset({"#1", "#2", "#3", "#4", "#6"})

DEPARTMENT_HEADS: dict[str, str] = {
    "xau": "#4",
    "engineering": "#1",
    "assurance": "#6",
}

DEPARTMENT_SEAT_MAP: dict[str, str] = {
    "#2": "xau",
    "#4": "xau",
    "#5": "xau",
    "#6C": "xau",
    "6C": "xau",
    "#1": "engineering",
    "#3": "engineering",
    "#3B": "engineering",
    "3B": "engineering",
    "#8": "engineering",
    "pool_fast": "engineering",
    "pool_deep": "engineering",
    "#6": "assurance",
    "#6B": "assurance",
    "6B": "assurance",
    "#7": "assurance",
    "+1": "assurance",
    "#0": "assurance",
}

_CATEGORY_ORDER: dict[str, int] = {
    "invariant": 0,
    "ruling": 1,
    "mistake": 2,
}


def _first_col(row: Any) -> Any:
    if row is None:
        return None
    if isinstance(row, Mapping):
        return next(iter(row.values()), None)
    return row[0] if len(row) > 0 else None


def normalize_department(department: str | None) -> str | None:
    """Validate and normalize department name ('xau', 'engineering', 'assurance')."""
    if department is None:
        return None
    dept = str(department).strip().lower()
    if not dept:
        return None
    if dept not in VALID_DEPARTMENTS:
        raise ValueError(
            f"Unsupported department {department!r}; expected one of {sorted(VALID_DEPARTMENTS)}."
        )
    return dept


def resolve_seat_department(seat_id: str, *, explicit_department: str | None = None) -> str:
    """Resolve department ('xau', 'engineering', 'assurance') from explicit value or seat_id."""
    norm_explicit = normalize_department(explicit_department)
    if norm_explicit is not None:
        return norm_explicit
    norm_seat = _normalize_seat_key(seat_id)
    if norm_seat in DEPARTMENT_SEAT_MAP:
        return DEPARTMENT_SEAT_MAP[norm_seat]
    bare = norm_seat.lstrip("#")
    if bare in DEPARTMENT_SEAT_MAP:
        return DEPARTMENT_SEAT_MAP[bare]
    return "engineering"


def resolve_memory_target_seat(seat_id: str, department: str | None = None) -> str:
    """Map any seat_id to a scoped seat in {#1, #2, #3, #4, #6}."""
    norm_seat = _normalize_seat_key(seat_id)
    if norm_seat in SCOPED_MEMORY_SEATS:
        return norm_seat
    dept = resolve_seat_department(norm_seat, explicit_department=department)
    return DEPARTMENT_HEADS[dept]


def _parse_memory_row(row: Any) -> dict[str, Any] | None:
    if row is None:
        return None
    if isinstance(row, Mapping):
        return {
            "memory_id": str(row.get("memory_id") or ""),
            "seat_id": str(row.get("seat_id") or ""),
            "department": str(row.get("department") or ""),
            "category": str(row.get("category") or ""),
            "lesson": str(row.get("lesson") or ""),
            "source_ref": str(row["source_ref"]) if row.get("source_ref") is not None else None,
            "hit_count": int(row.get("hit_count") or 0),
            "is_active": bool(row.get("is_active", True)),
            "created_at": row.get("created_at"),
        }
    return {
        "memory_id": str(row[0] or ""),
        "seat_id": str(row[1] or ""),
        "department": str(row[2] or ""),
        "category": str(row[3] or ""),
        "lesson": str(row[4] or ""),
        "source_ref": str(row[5]) if len(row) > 5 and row[5] is not None else None,
        "hit_count": int(row[6] or 0) if len(row) > 6 else 0,
        "is_active": bool(row[7]) if len(row) > 7 else True,
        "created_at": row[8] if len(row) > 8 else None,
    }


def record_seat_memory(
    db_pool: Any | None,
    *,
    seat_id: str,
    department: str | None = None,
    category: str,
    lesson: str,
    source_ref: str | None = None,
) -> str | None:
    """Persist or reinforce an active institutional memory lesson for scoped seats."""
    cat = str(category or "").strip().lower()
    if cat not in VALID_MEMORY_CATEGORIES:
        raise ValueError(
            f"Invalid seat_memory category {category!r}; "
            f"expected one of {sorted(VALID_MEMORY_CATEGORIES)}."
        )
    cleaned_lesson = " ".join(str(lesson or "").split()).strip()
    if not cleaned_lesson or db_pool is None:
        return None
    cleaned_lesson = cleaned_lesson[:500]

    target_seat = resolve_memory_target_seat(seat_id, department)
    resolved_dept = resolve_seat_department(target_seat, explicit_department=department)

    select_dup_sql = """
        SELECT memory_id
        FROM seat_memory
        WHERE seat_id = %s
          AND department = %s
          AND category = %s
          AND lesson = %s
          AND is_active = TRUE
        LIMIT 1
    """
    bump_sql = """
        UPDATE seat_memory
        SET hit_count = hit_count + 1
        WHERE memory_id = %s
    """
    insert_sql = """
        INSERT INTO seat_memory (
            seat_id, department, category, lesson, source_ref, hit_count, is_active
        )
        VALUES (%s, %s, %s, %s, %s, 0, TRUE)
        RETURNING memory_id
    """
    try:
        with db_pool.connection() as conn:
            dup = conn.execute(
                select_dup_sql,
                (target_seat, resolved_dept, cat, cleaned_lesson),
            ).fetchone()
            existing_id = _first_col(dup)
            if existing_id:
                conn.execute(bump_sql, (str(existing_id),))
                return str(existing_id)
            row = conn.execute(
                insert_sql,
                (target_seat, resolved_dept, cat, cleaned_lesson, source_ref),
            ).fetchone()
        mid = _first_col(row)
        return str(mid) if mid else None
    except Exception:
        logger.debug(
            "Skipping seat_memory write for %s (%s)", target_seat, cat, exc_info=True
        )
        return None


def load_active_seat_memories(
    db_pool: Any | None,
    *,
    seat_id: str,
    department: str | None = None,
    limit: int = 8,
) -> list[dict[str, Any]]:
    """Load top 5-8 active matching `seat_memory` lessons; forward #1/#4 invariants to #8."""
    if db_pool is None:
        return []

    norm_seat = _normalize_seat_key(seat_id)
    if norm_seat not in SCOPED_MEMORY_SEATS and norm_seat != "#8":
        return []

    clamped_limit = max(5, min(8, int(limit)))
    resolved_dept = resolve_seat_department(norm_seat, explicit_department=department)

    if norm_seat == "#8":
        sql = """
            SELECT memory_id, seat_id, department, category, lesson,
                   source_ref, hit_count, is_active, created_at
            FROM seat_memory
            WHERE is_active = TRUE
              AND (
                (seat_id IN ('#1', '#4') AND category = 'invariant')
                OR (seat_id = %s AND department = %s)
              )
            ORDER BY
                CASE WHEN category = 'invariant' THEN 0
                     WHEN category = 'ruling' THEN 1
                     ELSE 2 END,
                hit_count DESC,
                created_at DESC
            LIMIT %s
        """
        params: tuple[Any, ...] = (norm_seat, resolved_dept, clamped_limit)
    else:
        sql = """
            SELECT memory_id, seat_id, department, category, lesson,
                   source_ref, hit_count, is_active, created_at
            FROM seat_memory
            WHERE is_active = TRUE
              AND seat_id = %s
              AND department = %s
            ORDER BY
                CASE WHEN category = 'invariant' THEN 0
                     WHEN category = 'ruling' THEN 1
                     ELSE 2 END,
                hit_count DESC,
                created_at DESC
            LIMIT %s
        """
        params = (norm_seat, resolved_dept, clamped_limit)

    try:
        with db_pool.connection() as conn:
            rows = conn.execute(sql, params).fetchall()
            parsed = [
                item
                for item in (_parse_memory_row(r) for r in (rows or []))
                if item is not None and item["lesson"]
            ]
            parsed.sort(
                key=lambda m: (
                    _CATEGORY_ORDER.get(m["category"], 9),
                    -int(m.get("hit_count") or 0),
                )
            )
            parsed = parsed[:clamped_limit]
            for item in parsed:
                if item.get("memory_id"):
                    try:
                        conn.execute(
                            "UPDATE seat_memory SET hit_count = hit_count + 1 WHERE memory_id = %s",
                            (item["memory_id"],),
                        )
                    except Exception:
                        pass
            return parsed
    except Exception:
        logger.debug("Skipping seat_memory load for %s", norm_seat, exc_info=True)
        return []


def format_seat_memory_block(memories: Sequence[Mapping[str, Any]]) -> str:
    """Format active institutional memories into a concise system prompt block."""
    if not memories:
        return ""
    lines = ["INSTITUTIONAL MEMORY (Active Lessons & Invariants — obey strictly):"]
    for mem in memories[:8]:
        cat = str(mem.get("category") or "lesson").upper()
        sid = str(mem.get("seat_id") or "")
        dept = str(mem.get("department") or "")
        lesson = str(mem.get("lesson") or "").strip()
        if lesson:
            lines.append(f"- [{cat} | {sid} | {dept}] {lesson}")
    return "\n".join(lines) if len(lines) > 1 else ""
