"""Mobile-first Telegram HTML card formatting for Seat +1 (Luna & Pixie standby)."""

from __future__ import annotations

import html
import re
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from core.seat_router import SeatResponse

if TYPE_CHECKING:
    from core.blind_qa import QaVerdict
    from core.nova_gate import NovaVerdict
    from core.pod_dispatcher import PodExecutionResult

type InlineKeyboardMarkup = dict[str, Any]

_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"^[-*]\s+")


def sanitize_html_body(text: str, *, max_lines: int | None = 4) -> str:
    """Convert raw text/Markdown into Telegram-safe HTML.

    When `max_lines` is an integer, caps output to compact card bullets (default 4).
    When `max_lines` is None, preserves full multi-paragraph conversational formatting.
    """
    if max_lines is None:
        raw_lines = [line.rstrip() for line in (text or "").splitlines()]
        # Collapse leading/trailing blank lines while preserving internal paragraph breaks.
        while raw_lines and not raw_lines[0].strip():
            raw_lines.pop(0)
        while raw_lines and not raw_lines[-1].strip():
            raw_lines.pop()
        if not raw_lines:
            return "Ready."

        cleaned_lines: list[str] = []
        prev_blank = False
        for line in raw_lines:
            stripped = line.strip()
            if not stripped:
                if not prev_blank:
                    cleaned_lines.append("")
                prev_blank = True
                continue
            prev_blank = False
            is_heading = bool(_MD_HEADING_RE.match(stripped))
            if is_heading:
                stripped = _MD_HEADING_RE.sub("", stripped)
            is_bullet = bool(_MD_BULLET_RE.match(stripped) or stripped.startswith("• "))
            if _MD_BULLET_RE.match(stripped):
                stripped = _MD_BULLET_RE.sub("", stripped, count=1)
            elif stripped.startswith("• "):
                stripped = stripped[2:].strip()

            escaped = html.escape(stripped, quote=False)
            escaped = _MD_BOLD_RE.sub(r"<b>\1</b>", escaped)
            escaped = _MD_ITALIC_RE.sub(r"<i>\1</i>", escaped)
            escaped = _MD_CODE_RE.sub(r"<code>\1</code>", escaped)

            if is_heading:
                cleaned_lines.append(f"<b>{escaped}</b>")
            elif is_bullet:
                cleaned_lines.append(f"• {escaped}")
            else:
                cleaned_lines.append(escaped)

        return "\n".join(cleaned_lines)

    raw_lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not raw_lines:
        return "• Ready."

    cleaned_lines = []
    for line in raw_lines[: max(1, max_lines)]:
        stripped = _MD_HEADING_RE.sub("", line)
        is_bullet = bool(_MD_BULLET_RE.match(stripped) or stripped.startswith("• "))
        if _MD_BULLET_RE.match(stripped):
            stripped = _MD_BULLET_RE.sub("", stripped, count=1)
        elif stripped.startswith("• "):
            stripped = stripped[2:].strip()

        escaped = html.escape(stripped, quote=False)
        escaped = _MD_BOLD_RE.sub(r"<b>\1</b>", escaped)
        escaped = _MD_ITALIC_RE.sub(r"<i>\1</i>", escaped)
        escaped = _MD_CODE_RE.sub(r"<code>\1</code>", escaped)

        if is_bullet or len(raw_lines) > 1:
            cleaned_lines.append(f"• {escaped}")
        else:
            cleaned_lines.append(escaped)

    return "\n".join(cleaned_lines)


def format_luna_card(
    response: SeatResponse,
    body: str,
    footer_meta: str,
    *,
    max_lines: int | None = 4,
) -> str:
    """Format a Telegram HTML card (compact when `max_lines` is set, full when None)."""
    if response.is_standby:
        standby_label = (
            response.badge.strip()
            if response.badge
            else f"[Standby: {response.persona_name or 'Pixie'}]"
        )
        header = f"<b>✨ {html.escape(standby_label, quote=False)}</b>"
    else:
        persona = response.persona_name.strip() if response.persona_name else "Luna"
        header = f"<b>🌙 {html.escape(persona, quote=False)}</b>"
    safe_body = sanitize_html_body(body, max_lines=max_lines)
    safe_meta = html.escape(footer_meta.strip(), quote=False)
    footer = f"<code>{int(response.latency_ms)}ms | ${response.cost_usd:.4f} | {safe_meta}</code>"
    return f"{header}\n{safe_body}\n{footer}"


def build_luna_card_keyboard(active_run_id: str | None = None) -> dict[str, Any]:
    """Build compact inline keyboard buttons for Luna fast-lane cards."""
    if active_run_id:
        return {
            "inline_keyboard": [
                [
                    {"text": "✅ Approve", "callback_data": f"verdict:approve:{active_run_id}"},
                    {"text": "❌ Reject", "callback_data": f"verdict:reject:{active_run_id}"},
                ],
                [
                    {"text": "📋 Inspect", "callback_data": f"inspect:{active_run_id}"},
                    {"text": "📊 Status", "callback_data": "fastlane:status"},
                ],
            ]
        }
    return {
        "inline_keyboard": [
            [
                {"text": "📊 Status", "callback_data": "fastlane:status"},
                {"text": "📥 Queue", "callback_data": "fastlane:queue"},
            ]
        ]
    }


def _single_line(text: str | None, *, max_len: int = 180) -> str:
    collapsed = " ".join((text or "").split()).strip()
    if len(collapsed) > max_len:
        return collapsed[: max_len - 3] + "..."
    return collapsed


def format_nova_verdict_card(verdict: NovaVerdict) -> tuple[str, InlineKeyboardMarkup]:
    """Format a compact 4-6 line HTML Nova verdict card with inline action buttons."""
    if verdict.is_standby:
        standby_label = (
            verdict.badge.strip()
            if verdict.badge
            else f"[Standby: {verdict.persona_used or 'Atlas'}]"
        )
        header = f"<b>🌙 Luna → 🛠️ {html.escape(standby_label, quote=False)} Audit</b>"
    else:
        persona = verdict.persona_used.strip() if verdict.persona_used else "Nova"
        header = f"<b>🌙 Luna → 🛠️ {html.escape(persona, quote=False)} Audit</b>"

    audit_ref = str(verdict.audit_id or verdict.task_id or "unknown").strip()
    body_lines: list[str] = []

    if verdict.verdict == "greenlit":
        steps = [s.strip() for s in (verdict.action_plan or []) if s and s.strip()][:4]
        if not steps:
            steps = [verdict.blunt_reason or "Ready to dispatch."]
        for step in steps:
            body_lines.append(f"• {html.escape(_single_line(step), quote=False)}")
        keyboard: InlineKeyboardMarkup = {
            "inline_keyboard": [
                [
                    {"text": "✅ Dispatch", "callback_data": f"nova:approve:{audit_ref}"},
                    {"text": "⏭️ Cancel", "callback_data": f"nova:kill:{audit_ref}"},
                ]
            ]
        }
    else:
        body_lines.append(f"🛑 <b>Verdict:</b> {html.escape(verdict.verdict.upper(), quote=False)}")
        trap_text = _single_line(verdict.blunt_reason or "Flagged by Nova.")
        body_lines.append(f"• <b>Trap:</b> {html.escape(trap_text, quote=False)}")
        if verdict.counter_proposal:
            counter_text = _single_line(verdict.counter_proposal)
            body_lines.append(f"• <b>Counter:</b> {html.escape(counter_text, quote=False)}")

        row_one: list[dict[str, str]] = [
            {"text": "✅ Fair Point, Kill It", "callback_data": f"nova:kill:{audit_ref}"}
        ]
        if verdict.counter_proposal:
            row_one.append(
                {"text": "🔧 Run Lean Counter", "callback_data": f"nova:counter:{audit_ref}"}
            )
        keyboard = {
            "inline_keyboard": [
                row_one,
                [{"text": "⚡ Override Nova", "callback_data": f"nova:override:{audit_ref}"}],
            ]
        }

    persona_meta = (verdict.persona_used or ("Atlas" if verdict.is_standby else "Nova")).lower()
    model_meta = html.escape((verdict.model_used or "unknown").strip(), quote=False)
    footer = (
        f"<code>{int(verdict.latency_ms)}ms | ${verdict.cost_usd:.4f} | "
        f"{html.escape(persona_meta, quote=False)} | {model_meta}</code>"
    )
    return "\n".join([header, *body_lines, footer]), keyboard


def _split_arrow_items(raw: str | None) -> list[str]:
    if not raw:
        return []
    normalized = raw.replace("→", "->")
    return [part.strip() for part in normalized.split("->") if part.strip()]


def format_pod_delivery_card(
    task_row: dict[str, Any],
    execution: PodExecutionResult,
    qa_verdict: QaVerdict,
) -> str:
    """Format a compact 5-7 line HTML Pod Delivery card with True Identity attribution."""
    del task_row  # Reserved for future task metadata; attribution comes from execution & QA.
    seats = _split_arrow_items(execution.persona_used) or ["Pod"]
    qa_persona = (qa_verdict.qa_persona or "Veritas").strip()
    seats.append(qa_persona)
    has_red_team = bool((qa_verdict.red_team_notes or "").strip())
    if has_red_team:
        seats.append("Red-Team")
    seat_chain = " → ".join(seats)
    header = f"<b>🌙 Luna → 📦 Pod Delivery ({html.escape(seat_chain, quote=False)})</b>"

    qa_icon = "✅" if qa_verdict.passed else "⚠️"
    qa_label = "PASSED" if qa_verdict.passed else "FLAGGED"
    lines: list[str] = [
        header,
        f"{qa_icon} <b>QA:</b> {qa_label} ({html.escape(qa_persona, quote=False)})",
    ]

    has_defects = not qa_verdict.passed and bool(qa_verdict.defects)
    max_summary_lines = 2 if (has_red_team or has_defects) else 3
    summary_block = sanitize_html_body(
        execution.summary_text,
        max_lines=max_summary_lines,
    )
    lines.extend(summary_block.splitlines()[:max_summary_lines])

    if has_defects:
        for defect in qa_verdict.defects[:2]:
            detail = _single_line(
                str(defect.get("detail") or defect.get("code") or "QA defect flagged."),
                max_len=140,
            )
            lines.append(f"⚠️ <b>QA Defect:</b> {html.escape(detail, quote=False)}")

    if has_red_team:
        rt_text = _single_line(qa_verdict.red_team_notes, max_len=200)
        lines.append(
            f"🛡️ <b>Red-Team (Grok 4.5):</b> {html.escape(rt_text, quote=False)}"
        )

    total_ms = int(execution.latency_ms or 0) + int(qa_verdict.latency_ms or 0)
    total_cost = float(execution.cost_usd or 0.0) + float(qa_verdict.cost_usd or 0.0)
    models = _split_arrow_items(execution.model_used)
    if qa_verdict.qa_model:
        models.append(qa_verdict.qa_model.strip())
    if has_red_team:
        models.append("xai/grok-4.5")
    models_used = " → ".join(models) if models else "unknown"
    footer = (
        f"<code>{total_ms}ms | ${total_cost:.4f} | "
        f"{html.escape(models_used, quote=False)}</code>"
    )
    lines.append(footer)
    return "\n".join(lines)


def format_daily_governance_card(metrics: dict[str, Any]) -> str:
    """Format a compact 6-line HTML Ledger-7 Daily Scorecard for Telegram."""
    ist_date = html.escape(str(metrics.get("ist_date") or "unknown"), quote=False)
    total_spend = float(metrics.get("total_spend_usd") or 0.0)
    budget_pct = (
        float(metrics["budget_pct"])
        if metrics.get("budget_pct") is not None
        else (total_spend / 4.0) * 100.0
    )
    tasks_completed = int(metrics.get("tasks_completed") or 0)
    tasks_blocked = int(metrics.get("tasks_blocked") or 0)
    nova_vetoes = int(metrics.get("nova_vetoes") or 0)
    nova_counters = int(metrics.get("nova_counters") or 0)
    qa_passed = int(metrics.get("qa_passed") or 0)
    qa_flagged = int(metrics.get("qa_flagged") or 0)
    overrides_validated = int(metrics.get("overrides_validated") or 0)
    overrides_regressed = int(metrics.get("overrides_regressed") or 0)

    lines = [
        f"<b>🌙 Luna → 📊 Ledger-7 Daily Scorecard ({ist_date} IST)</b>",
        f"💰 <b>Spend:</b> ${total_spend:.4f} / $4.00 ({budget_pct:.1f}%)",
        f"📦 <b>Tasks:</b> {tasks_completed} done | {tasks_blocked} blocked",
        f"🛠️ <b>Nova Gate:</b> {nova_vetoes} vetoes | {nova_counters} counters",
        f"🔍 <b>Blind QA:</b> {qa_passed} passed | {qa_flagged} flagged",
        f"⚡ <b>Overrides:</b> {overrides_validated} validated | {overrides_regressed} regressed",
    ]
    return "\n".join(lines)


def build_pod_delivery_keyboard(
    task_id: str,
    paper_candidate: dict[str, Any] | None = None,
) -> InlineKeyboardMarkup | None:
    """Attach Paper-Sim (#6C) promotion button when a candidate is eligible."""
    if not paper_candidate or paper_candidate.get("status") != "eligible":
        return None
    resolved_task_id = str(paper_candidate.get("task_id") or task_id or "").strip()
    short_task_id = resolved_task_id[:8]
    if not short_task_id:
        return None
    return {
        "inline_keyboard": [
            [
                {
                    "text": "📈 Promote to Paper-Sim (#6C)",
                    "callback_data": f"promote:{short_task_id}",
                }
            ]
        ]
    }


def format_paper_promotion_card(candidate: dict[str, Any]) -> str:
    """Format a compact HTML Paper-Sim (#6C) promotion confirmation card."""
    short_id = html.escape(str(candidate.get("task_id") or "")[:8] or "unknown", quote=False)
    strategy = html.escape(
        _single_line(str(candidate.get("strategy_name") or "XAU/USD Strategy"), max_len=100),
        quote=False,
    )
    timeframe = html.escape(str(candidate.get("timeframe") or "15m"), quote=False)
    metrics = candidate.get("metrics_json") or {}
    trades = int(metrics.get("trade_count") or 0)
    pf = float(metrics.get("profit_factor") or 0.0)
    dd_pct = float(metrics.get("max_dd_pct") or 0.0)
    status = html.escape(str(candidate.get("status") or "promoted").upper(), quote=False)
    return "\n".join(
        [
            "<b>🌙 Luna → 📈 Paper-Sim (#6C)</b>",
            f"✅ <b>Promoted:</b> <code>{short_id}</code> ({timeframe}) — <b>{status}</b>",
            f"• <b>Strategy:</b> {strategy}",
            f"• <b>Metrics:</b> {trades} trades | PF {pf:.2f} | MaxDD {dd_pct:.2f}%",
        ]
    )


def format_paper_candidates_card(candidates: list[dict[str, Any]]) -> str:
    """Format a compact HTML list of Paper-Sim (#6C) eligible/promoted candidates."""
    if not candidates:
        return (
            "<b>🌙 Luna → 📈 Paper-Sim (#6C)</b>\n"
            "• No eligible or promoted Paper-Sim candidates yet."
        )

    lines = ["<b>🌙 Luna → 📈 Paper-Sim (#6C) Candidates</b>"]
    for cand in candidates[:10]:
        short_id = html.escape(str(cand.get("task_id") or "")[:8] or "unknown", quote=False)
        tf = html.escape(str(cand.get("timeframe") or "15m"), quote=False)
        status = str(cand.get("status") or "eligible").lower()
        icon = "🚀" if status == "promoted" else "🟡"
        metrics = cand.get("metrics_json") or {}
        trades = int(metrics.get("trade_count") or 0)
        pf = float(metrics.get("profit_factor") or 0.0)
        dd_pct = float(metrics.get("max_dd_pct") or 0.0)
        lines.append(
            f"{icon} <code>{short_id}</code> ({tf}) | {trades}t | PF {pf:.2f} | "
            f"DD {dd_pct:.2f}% | <b>{html.escape(status.upper(), quote=False)}</b>"
        )
    return "\n".join(lines)


def format_shadow_trade_alert(trade: dict[str, Any], *, event: str = "OPENED") -> str:
    """Format a concise HTML Telegram alert when a shadow paper trade opens or closes."""
    short_cid = html.escape(str(trade.get("candidate_id") or "")[:8] or "unknown", quote=False)
    archetype = html.escape(str(trade.get("archetype") or "xau"), quote=False)
    direction = html.escape(str(trade.get("direction") or "LONG").upper(), quote=False)
    entry_price = float(trade.get("entry_price") or 0.0)
    sl = float(trade.get("stop_loss") or 0.0)
    tp = float(trade.get("take_profit") or 0.0)
    stop_pips = float(trade.get("stop_pips") or 0.0)
    rr_target = float(trade.get("rr_target") or 0.0)

    if event.upper() == "OPENED":
        return "\n".join(
            [
                f"<b>📈 Shadow #6C OPENED ({direction})</b>",
                (
                    f"• <b>Cand:</b> <code>{short_cid}</code> | "
                    f"<code>{archetype}</code> (1:{rr_target:.1f})"
                ),
                (
                    f"• <b>Fill:</b> ${entry_price:.2f} | "
                    f"SL ${sl:.2f} ({stop_pips:.1f}p) | TP ${tp:.2f}"
                ),
            ]
        )

    reason = html.escape(str(trade.get("exit_reason") or "CLOSED").upper(), quote=False)
    exit_price = float(trade.get("exit_price") or 0.0)
    pnl_pips = float(trade.get("pnl_pips") or 0.0)
    pnl_usd = float(trade.get("pnl_usd") or 0.0)
    icon = "✅" if pnl_usd > 0 else "🛑"
    return "\n".join(
        [
            f"<b>{icon} Shadow #6C CLOSED [{reason}] ({direction})</b>",
            f"• <b>Cand:</b> <code>{short_cid}</code> | <code>{archetype}</code>",
            f"• <b>Exit:</b> ${exit_price:.2f} (from ${entry_price:.2f})",
            f"• <b>PnL:</b> {pnl_pips:+.1f} pips | <b>${pnl_usd:+.2f}</b>",
        ]
    )


def format_shadow_status_card(status_data: dict[str, Any]) -> str:
    """Format /shadow status card: active #6C bench, open positions, and closed stats."""
    candidates = status_data.get("active_candidates") or []
    open_trades = status_data.get("open_trades") or []
    stats = status_data.get("stats") or {}

    lines = ["<b>🌙 Luna → 📈 Shadow #6C Live Bench</b>"]
    if not candidates:
        lines.append("• <b>Bench:</b> No active promoted candidates.")
    else:
        lines.append(f"• <b>Active Bench ({len(candidates)}):</b>")
        for cand in candidates[:6]:
            short_id = html.escape(str(cand.get("task_id") or cand.get("candidate_id") or "")[:8])
            name = html.escape(
                _single_line(str(cand.get("strategy_name") or "XAU Strategy"), max_len=45),
                quote=False,
            )
            tf = html.escape(str(cand.get("timeframe") or "15m"), quote=False)
            lines.append(f"  🚀 <code>{short_id}</code> ({tf}) — {name}")

    if not open_trades:
        lines.append("• <b>Open Positions:</b> None")
    else:
        lines.append(f"• <b>Open Positions ({len(open_trades)}):</b>")
        for trade in open_trades[:6]:
            short_cid = html.escape(str(trade.get("candidate_id") or "")[:8])
            direction = html.escape(str(trade.get("direction") or ""), quote=False)
            entry = float(trade.get("entry_price") or 0.0)
            sl = float(trade.get("stop_loss") or 0.0)
            tp = float(trade.get("take_profit") or 0.0)
            lines.append(
                f"  🟢 <code>{short_cid}</code> {direction} @ ${entry:.2f} "
                f"(SL ${sl:.2f} | TP ${tp:.2f})"
            )

    closed_count = int(stats.get("closed_count") or 0)
    win_rate = float(stats.get("win_rate_pct") or 0.0)
    pf = float(stats.get("profit_factor") or 0.0)
    net_pips = float(stats.get("net_pnl_pips") or 0.0)
    net_usd = float(stats.get("net_pnl_usd") or 0.0)
    lines.append(
        f"• <b>Closed Stats:</b> {closed_count}t | WR {win_rate:.1f}% | PF {pf:.2f} | "
        f"{net_pips:+.1f}p (<b>${net_usd:+.2f}</b>)"
    )
    return "\n".join(lines)


def format_shadow_daily_summary_card(status_data: dict[str, Any], *, utc_date: str) -> str:
    """Format 20:50 UTC daily summary card comparing live shadow vs backtest metrics."""
    candidates = status_data.get("active_candidates") or []
    closed_trades = status_data.get("closed_trades") or []
    stats = status_data.get("stats") or {}

    closed_count = int(stats.get("closed_count") or 0)
    win_rate = float(stats.get("win_rate_pct") or 0.0)
    pf = float(stats.get("profit_factor") or 0.0)
    net_usd = float(stats.get("net_pnl_usd") or 0.0)

    lines = [
        f"<b>🌙 Luna → 📊 Shadow #6C Daily Summary ({html.escape(utc_date, quote=False)} UTC)</b>",
        f"• <b>Live Aggregate:</b> {closed_count}t | WR {win_rate:.1f}% | "
        f"PF {pf:.2f} | <b>${net_usd:+.2f}</b>",
    ]
    for cand in candidates[:5]:
        cid = str(cand.get("candidate_id") or "")
        short_id = html.escape(str(cand.get("task_id") or cid)[:8], quote=False)
        metrics = cand.get("metrics_json") or {}
        bt_wr = float(metrics.get("win_rate") or 0.0)
        if bt_wr <= 1.0 and bt_wr > 0.0:
            bt_wr *= 100.0
        bt_pf = float(metrics.get("profit_factor") or 0.0)
        bt_pnl = float(metrics.get("net_pnl_usd") or 0.0)

        c_trades = [t for t in closed_trades if str(t.get("candidate_id") or "") == cid]
        c_wins = sum(1 for t in c_trades if (t.get("pnl_usd") or 0.0) > 0)
        c_wr = (c_wins / len(c_trades) * 100.0) if c_trades else 0.0
        c_gp = sum(float(t["pnl_usd"]) for t in c_trades if (t.get("pnl_usd") or 0.0) > 0)
        c_gl = abs(sum(float(t["pnl_usd"]) for t in c_trades if (t.get("pnl_usd") or 0.0) < 0))
        c_pf = (c_gp / c_gl) if c_gl > 0 else (99.99 if c_gp > 0 else 0.0)
        c_pnl = sum(float(t.get("pnl_usd") or 0.0) for t in c_trades)
        lines.append(
            f"• <code>{short_id}</code> Live: {len(c_trades)}t WR {c_wr:.1f}% PF {c_pf:.2f} "
            f"${c_pnl:+.2f} | BT: WR {bt_wr:.1f}% PF {bt_pf:.2f} ${bt_pnl:+.2f}"
        )
    return "\n".join(lines)


def format_shadow_winner_dossier_card(
    candidate: Mapping[str, Any],
    health: Mapping[str, Any],
) -> str:
    """Format a single +1 Luna Telegram dossier when a #6C candidate hits WINNER_CANDIDATE."""
    short_id = html.escape(
        str(candidate.get("task_id") or candidate.get("candidate_id") or "")[:8] or "unknown",
        quote=False,
    )
    strategy = html.escape(
        _single_line(str(candidate.get("strategy_name") or "XAU/USD Strategy"), max_len=90),
        quote=False,
    )
    tf = html.escape(str(candidate.get("timeframe") or "15m"), quote=False)
    closed_trades = int(health.get("closed_trades") or 0)
    pf = float(health.get("profit_factor") or 0.0)
    cum_pips = float(health.get("cumulative_pnl_pips") or 0.0)
    max_dd_pips = float(health.get("max_dd_pips") or 0.0)
    win_rate = float(health.get("win_rate_pct") or 0.0)
    return "\n".join(
        [
            "<b>🌙 Luna → 🏆 Shadow #6C WINNER_CANDIDATE Dossier</b>",
            f"• <b>Candidate:</b> <code>{short_id}</code> ({tf}) — {strategy}",
            (
                f"• <b>Live Edge:</b> {closed_trades} trades | WR {win_rate:.1f}% | "
                f"PF {pf:.2f}"
            ),
            (
                f"• <b>Risk & PnL:</b> {cum_pips:+.1f} pips net | "
                f"MaxDD {max_dd_pips:.1f} pips (&lt;100p bar)"
            ),
            "• <b>Action:</b> Ready for #0 Demon live capital promotion review.",
        ]
    )


def format_forge_merge_packet_card(packet: Mapping[str, Any]) -> tuple[str, InlineKeyboardMarkup]:
    """Format a 3/4 quorum merge packet card ([Approve & Merge] / [Reject]) for #0 Demon."""
    merge_id = str(packet.get("merge_id") or "").strip()
    archetype = html.escape(str(packet.get("archetype") or "unknown"), quote=False)
    timeframe = html.escape(str(packet.get("timeframe") or "15m"), quote=False)
    branch = html.escape(str(packet.get("branch_name") or "exp/sandbox"), quote=False)
    spec_hash = html.escape(str(packet.get("spec_hash") or "")[:12], quote=False)
    sylvie_ok = "✅" if packet.get("sylvie_approved") else "❌"
    nova_ok = "✅" if packet.get("nova_approved") else "❌"
    diff_summary = html.escape(
        _single_line(
            str(packet.get("diff_summary") or "Tests & ruff green in au-playground."),
            max_len=180,
        ),
        quote=False,
    )
    votes_so_far = (1 if packet.get("nova_approved") else 0) + (
        1 if packet.get("sylvie_approved") else 0
    )
    lines = [
        f"<b>🌙 Luna → 🔨 Track B Merge Packet ({votes_so_far}/4 Quorum Staged)</b>",
        f"• <b>Archetype:</b> <code>{archetype}</code> ({timeframe}) | <code>{spec_hash}</code>",
        f"• <b>Branch:</b> <code>{branch}</code> → <code>main</code>",
        f"• <b>Votes:</b> #1 Nova {nova_ok} (1) | #3 Sylvie {sylvie_ok} (1) | #0 Demon (2 pending)",
        f"• <b>Diff Review:</b> {diff_summary}",
    ]
    keyboard: InlineKeyboardMarkup = {
        "inline_keyboard": [
            [
                {"text": "✅ Approve & Merge", "callback_data": f"merge:approve:{merge_id}"},
                {"text": "❌ Reject", "callback_data": f"merge:reject:{merge_id}"},
            ]
        ]
    }
    return "\n".join(lines), keyboard


def build_alpha_confirm_keyboard(*, force: bool = False) -> InlineKeyboardMarkup:
    """Build inline Telegram confirmation buttons for #2 Alpha ideation cycle."""
    flag = "1" if force else "0"
    return {
        "inline_keyboard": [
            [
                {"text": "Confirm & Run #2 Alpha", "callback_data": f"alpha:confirm:{flag}"},
                {"text": "Cancel", "callback_data": "alpha:cancel"},
            ]
        ]
    }


def build_orphan_close_confirm_keyboard() -> InlineKeyboardMarkup:
    """Build inline Telegram confirmation buttons for closing orphan #6C shadow trades."""
    return {
        "inline_keyboard": [
            [
                {"text": "Confirm Close Orphan Trades", "callback_data": "shadow_close:confirm"},
                {"text": "Cancel", "callback_data": "shadow_close:cancel"},
            ]
        ]
    }
