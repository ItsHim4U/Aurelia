"""Mobile-first Telegram HTML card formatting for Seat +1 (Luna & Pixie standby)."""

from __future__ import annotations

import html
import re
from typing import Any

from core.seat_router import SeatResponse

_MD_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_MD_ITALIC_RE = re.compile(r"(?<!\*)\*(?!\*)(.+?)(?<!\*)\*(?!\*)")
_MD_CODE_RE = re.compile(r"`([^`]+)`")
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+")
_MD_BULLET_RE = re.compile(r"^[-*]\s+")


def sanitize_html_body(text: str, *, max_lines: int = 4) -> str:
    """Convert raw text/Markdown into concise, Telegram-safe HTML bullets (max 4 lines)."""
    raw_lines = [line.strip() for line in (text or "").splitlines() if line.strip()]
    if not raw_lines:
        return "• Ready."

    cleaned_lines: list[str] = []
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


def format_luna_card(response: SeatResponse, body: str, footer_meta: str) -> str:
    """Format a compact mobile-first HTML card (max 4-6 scannable lines)."""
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
    safe_body = sanitize_html_body(body, max_lines=4)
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
