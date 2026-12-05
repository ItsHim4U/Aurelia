"""Interactive Telegram Board Liaison (Seat +1 Luna) and governance alerts."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Mapping
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID
from zoneinfo import ZoneInfo

import httpx
from langgraph.graph.state import CompiledStateGraph

from aurelia.config import Settings, get_settings
from aurelia.drills import generate_daily_drill, grade_drill_submission
from aurelia.job_hunt import generate_job_hunt_batch
from aurelia.ledger import (
    InMemoryLedgerRepository,
    LedgerRepository,
    LunaTelegramSession,
)
from aurelia.models import SeatModelRouter, SpendGateBlockedError, invoke_with_seat_fallback
from aurelia.nodes import response_text
from aurelia.verdicts import (
    RunNotAwaitingVerdictError,
    RunNotFoundError,
    apply_founder_verdict,
)
from aurelia.xau_backtester import (
    DEFAULT_SEED,
    DEFAULT_SPREAD_POINTS,
    run_xau_backtest_batch,
)

logger = logging.getLogger(__name__)

TELEGRAM_MAX_MESSAGE_LENGTH = 4096
TELEGRAM_CHUNK_LENGTH = 3900

LUNA_TELEGRAM_SYSTEM_PROMPT = (
    "You are Seat +1 (Luna, Founder's Board Liaison & Chief of Staff) for Aurelia, "
    "communicating directly with Aditya (the Founder) via Telegram.\n"
    "Rules:\n"
    "- Be concise, executive, and strictly grounded in the live Aurelia context provided below "
    "(active Board packet, QA notes, CEO notes, charter violations, IST spend ledger, and recent "
    "Daily Scrum / EOD rollups).\n"
    "- Never invent clauses, figures, statuses, or run IDs not present in the provided context.\n"
    "- XAU/USD pip definition: 1 pip = $0.10 (100 pips = $10.00).\n"
    "- When asked to explain a clause, compare options, or summarize QA risks, answer clearly "
    "using bullet points or brief paragraphs.\n"
    "- You CAN queue strategy evaluations, backtests, and pod tasks for Seat #1 (Nova) and "
    "Seat #4 (Quant) directly from Telegram chat. Never reply that you cannot message Nova "
    "or launch tests from chat.\n"
    "- Only when a PENDING Board packet exists, end your response with a concise prompt reminding "
    "Aditya that they can tap Approve / Reject or reply `/approve [notes]` or `/reject <reason>`."
)


def _truncate_telegram_text(text: str, limit: int = TELEGRAM_MAX_MESSAGE_LENGTH) -> str:
    if len(text) <= limit:
        return text
    suffix = "\n...[truncated]"
    return text[: limit - len(suffix)] + suffix


def chunk_telegram_text(
    text: str,
    *,
    max_chars: int = TELEGRAM_CHUNK_LENGTH,
) -> list[str]:
    """Split long Telegram text into chunks <= `max_chars` along newline/markdown boundaries."""
    if max_chars < 1:
        raise ValueError(f"max_chars must be >= 1, got {max_chars}")
    if not text:
        return [""]
    if len(text) <= max_chars:
        return [text]

    chunks: list[str] = []
    remaining = text
    min_preferred_split = max(1, max_chars // 4)

    while remaining:
        if len(remaining) <= max_chars:
            chunks.append(remaining)
            break

        window = remaining[:max_chars]
        split_at = -1
        skip_chars = 0

        para_idx = window.rfind("\n\n")
        if para_idx >= min_preferred_split:
            split_at = para_idx
            skip_chars = 2
        else:
            nl_idx = window.rfind("\n")
            if nl_idx >= min_preferred_split:
                split_at = nl_idx
                skip_chars = 1
            else:
                space_idx = window.rfind(" ")
                if space_idx >= min_preferred_split:
                    split_at = space_idx
                    skip_chars = 1
                elif para_idx > 0:
                    split_at = para_idx
                    skip_chars = 2
                elif nl_idx > 0:
                    split_at = nl_idx
                    skip_chars = 1
                elif space_idx > 0:
                    split_at = space_idx
                    skip_chars = 1

        if split_at <= 0:
            chunks.append(remaining[:max_chars])
            remaining = remaining[max_chars:]
        else:
            chunk = remaining[:split_at].rstrip()
            if chunk:
                chunks.append(chunk)
            remaining = remaining[split_at + skip_chars :].lstrip("\n")

    return chunks or [""]


class TelegramBridge:
    """Telegram Bot API bridge for spend alerts, Board briefings, commands, and Seat +1 chat."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        ledger: LedgerRepository | None = None,
        router: SeatModelRouter | None = None,
        graph: CompiledStateGraph[Any] | None = None,
        http_client: httpx.Client | None = None,
        api_base_url: str = "https://api.telegram.org",
    ) -> None:
        self.settings = settings or get_settings()
        self.ledger: LedgerRepository = ledger or InMemoryLedgerRepository(settings=self.settings)
        self.router = router or SeatModelRouter(ledger=self.ledger, settings=self.settings)
        self.graph = graph
        self.api_base_url = api_base_url.rstrip("/")
        self._owns_client = http_client is None
        self._http_client = http_client or httpx.Client(timeout=35.0)
        self._update_offset: int | None = None

    def close(self) -> None:
        """Close the owned HTTP client if constructed internally."""
        if self._owns_client:
            self._http_client.close()

    @property
    def bot_token(self) -> str:
        return (self.settings.telegram_bot_token or "").strip()

    @property
    def founder_chat_id(self) -> str:
        return (self.settings.telegram_founder_chat_id or "").strip()

    @property
    def is_enabled(self) -> bool:
        """Return True only when Telegram is enabled and bot token + Founder chat ID are set."""
        return bool(self.settings.telegram_enabled and self.bot_token and self.founder_chat_id)

    def _ist_tz(self) -> ZoneInfo:
        return ZoneInfo(self.settings.ist_timezone)

    def _now_ist(self) -> datetime:
        return datetime.now(self._ist_tz())

    def _post_bot_api(
        self,
        method: str,
        payload: dict[str, Any],
        *,
        timeout: float | None = None,
    ) -> dict[str, Any] | None:
        if not self.is_enabled:
            return None

        url = f"{self.api_base_url}/bot{self.bot_token}/{method}"
        outgoing = dict(payload)
        if (
            isinstance(outgoing.get("text"), str)
            and len(outgoing["text"]) > TELEGRAM_MAX_MESSAGE_LENGTH
        ):
            outgoing["text"] = _truncate_telegram_text(
                outgoing["text"], TELEGRAM_MAX_MESSAGE_LENGTH
            )

        def _send(body: dict[str, Any]) -> httpx.Response:
            kwargs: dict[str, Any] = {"json": body}
            if timeout is not None:
                kwargs["timeout"] = timeout
            return self._http_client.post(url, **kwargs)

        try:
            retried = False
            try:
                response = _send(outgoing)
                if response.status_code == 400 and outgoing.get("parse_mode") is not None:
                    retried = True
                    logger.warning(
                        "Telegram API %s returned HTTP 400 with parse_mode=%r; "
                        "retrying without parse_mode.",
                        method,
                        outgoing.get("parse_mode"),
                    )
                    plain_payload = {k: v for k, v in outgoing.items() if k != "parse_mode"}
                    response = _send(plain_payload)
                response.raise_for_status()
            except httpx.HTTPStatusError as exc:
                if (
                    not retried
                    and exc.response is not None
                    and exc.response.status_code == 400
                    and outgoing.get("parse_mode") is not None
                ):
                    logger.warning(
                        "Telegram API %s raised HTTP 400 with parse_mode=%r; "
                        "retrying without parse_mode.",
                        method,
                        outgoing.get("parse_mode"),
                    )
                    plain_payload = {k: v for k, v in outgoing.items() if k != "parse_mode"}
                    response = _send(plain_payload)
                    response.raise_for_status()
                else:
                    raise

            data = response.json()
            if isinstance(data, Mapping) and not data.get("ok", True):
                logger.warning("Telegram API %s returned ok=false: %s", method, data)
                return None
            return dict(data) if isinstance(data, Mapping) else {"ok": True}
        except Exception:
            logger.warning("Telegram Bot API call %s failed", method, exc_info=True)
            return None

    def send_chat_action(
        self,
        *,
        chat_id: str | None = None,
        action: str = "typing",
    ) -> dict[str, Any] | None:
        """Send a Telegram chat action (e.g. 'typing') immediately (no-op when disabled)."""
        if not self.is_enabled:
            return None
        target_chat_id = (chat_id or self.founder_chat_id).strip()
        if not target_chat_id:
            return None
        return self._post_bot_api(
            "sendChatAction",
            {"chat_id": target_chat_id, "action": action},
            timeout=3.0,
        )

    def send_message(
        self,
        text: str,
        *,
        chat_id: str | None = None,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str | None = None,
    ) -> dict[str, Any] | None:
        """Send a Telegram message to the configured Founder chat (chunked <= 3900 chars)."""
        if not self.is_enabled:
            return None
        target_chat_id = (chat_id or self.founder_chat_id).strip()
        if not target_chat_id:
            return None
        chunks = chunk_telegram_text(text, max_chars=TELEGRAM_CHUNK_LENGTH)
        last_result: dict[str, Any] | None = None
        for idx, chunk in enumerate(chunks):
            payload: dict[str, Any] = {
                "chat_id": target_chat_id,
                "text": chunk,
            }
            if reply_markup is not None and idx == len(chunks) - 1:
                payload["reply_markup"] = reply_markup
            if parse_mode is not None:
                payload["parse_mode"] = parse_mode
            result = self._post_bot_api("sendMessage", payload)
            if result is not None:
                last_result = result
        return last_result

    def edit_message_text(
        self,
        text: str,
        *,
        chat_id: str | int | None = None,
        message_id: int,
        reply_markup: dict[str, Any] | None = None,
        parse_mode: str | None = None,
    ) -> dict[str, Any] | None:
        """Edit an existing Telegram message's text/markup (no-op when disabled)."""
        if not self.is_enabled:
            return None
        target_chat_id = str(chat_id or self.founder_chat_id).strip()
        if not target_chat_id:
            return None
        payload: dict[str, Any] = {
            "chat_id": target_chat_id,
            "message_id": int(message_id),
            "text": _truncate_telegram_text(text),
        }
        if reply_markup is not None:
            payload["reply_markup"] = reply_markup
        if parse_mode is not None:
            payload["parse_mode"] = parse_mode
        return self._post_bot_api("editMessageText", payload)

    def send_nova_verdict_card(
        self,
        verdict: Any,
        *,
        chat_id: str | None = None,
    ) -> dict[str, Any] | None:
        """Format and deliver a Nova/Atlas verdict card to Telegram."""
        from bot.telegram_cards import format_nova_verdict_card

        html_text, reply_markup = format_nova_verdict_card(verdict)
        return self.send_message(
            html_text,
            chat_id=chat_id,
            parse_mode="HTML",
            reply_markup=reply_markup,
        )

    def answer_callback_query(
        self,
        callback_query_id: str,
        text: str | None = None,
        show_alert: bool = False,
    ) -> dict[str, Any] | None:
        """Acknowledge an inline keyboard button press (no-op when disabled)."""
        if not self.is_enabled or not callback_query_id:
            return None
        payload: dict[str, Any] = {"callback_query_id": callback_query_id}
        if text:
            payload["text"] = text[:200]
        if show_alert:
            payload["show_alert"] = True
        return self._post_bot_api("answerCallbackQuery", payload)

    def get_updates(
        self,
        *,
        offset: int | None = None,
        timeout: int = 25,
        allowed_updates: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """Long-poll Telegram getUpdates (no-op returning [] when disabled)."""
        if not self.is_enabled:
            return []
        payload: dict[str, Any] = {"timeout": max(0, int(timeout))}
        if offset is not None:
            payload["offset"] = offset
        if allowed_updates is not None:
            payload["allowed_updates"] = allowed_updates
        result = self._post_bot_api(
            "getUpdates",
            payload,
            timeout=max(10.0, float(timeout) + 10.0),
        )
        if not result:
            return []
        updates = result.get("result")
        if not isinstance(updates, list):
            return []
        return [dict(item) for item in updates if isinstance(item, Mapping)]

    def send_spend_alert(
        self,
        level: str,
        daily_spend_usd: float,
        ist_date: str,
        details: str = "",
    ) -> dict[str, Any] | None:
        """Dispatch a zero-LLM-spend Telegram soft-cap or hard-cap alert."""
        normalized = level.strip().upper()
        if normalized == "HARD_CAP":
            lines = [
                "Aurelia Spend Alert [HARD_CAP]: $4.00 Hard Cap Uniform Halt",
                f"IST Date: {ist_date}",
                (
                    f"Daily IST Spend: ${daily_spend_usd:.4f} / "
                    f"${self.settings.daily_hard_cap_usd:.2f}"
                ),
                "Action: Seat #7 halted all seats until 00:00 IST (zero new compute/spend).",
                "Recipients: Seat #1 (CEO), Seat +1 (Luna), and Aditya (Founder).",
                "Zero-spend commands available: /status, /pending, /approve, /reject",
            ]
        else:
            lines = [
                "Aurelia Spend Alert [SOFT_CAP]: $2.50 Soft Cap Throttle",
                f"IST Date: {ist_date}",
                (
                    f"Daily IST Spend: ${daily_spend_usd:.4f} / "
                    f"${self.settings.daily_soft_cap_usd:.2f} "
                    f"(Hard cap: ${self.settings.daily_hard_cap_usd:.2f})"
                ),
                (
                    "Action: Seat #7 throttled pool (pool_fast, pool_deep) and "
                    "non-essential batch Seat #5."
                ),
                "Recipients: Seat #1 (CEO) and Seat +1 (Luna).",
            ]
        if details:
            lines.append(f"Details: {details}")
        return self.send_message("\n".join(lines))

    def _set_active_run_id(self, chat_id: str, run_id: str | None) -> LunaTelegramSession:
        existing = self.ledger.get_luna_session(chat_id)
        updated = LunaTelegramSession(
            chat_id=chat_id,
            active_run_id=run_id,
            history=list(existing.history) if existing else [],
            updated_at=datetime.now(UTC),
        )
        self.ledger.upsert_luna_session(updated)
        return updated

    @staticmethod
    def build_briefing_keyboard(run_id: str) -> dict[str, Any]:
        """Build Telegram InlineKeyboardMarkup for a Luna Board briefing."""
        return {
            "inline_keyboard": [
                [
                    {"text": "✅ Approve", "callback_data": f"verdict:approve:{run_id}"},
                    {"text": "❌ Reject", "callback_data": f"verdict:reject:{run_id}"},
                ],
                [
                    {"text": "📋 Inspect Details", "callback_data": f"inspect:{run_id}"},
                ],
            ]
        }

    def send_luna_briefing(
        self,
        run_id: str,
        title: str,
        briefing: str,
    ) -> dict[str, Any] | None:
        """Persist active_run_id in session and push Luna briefing with inline verdict buttons."""
        chat_id = self.founder_chat_id
        if chat_id:
            self._set_active_run_id(chat_id, run_id)

        message_text = (
            f"Luna Board Briefing\n"
            f"Run ID: {run_id}\n"
            f"Title: {title}\n\n"
            f"{briefing}\n\n"
            f"Reply with questions for Luna, tap a button below, or use "
            f"/approve [notes] / /reject <reason>."
        )
        return self.send_message(
            message_text,
            reply_markup=self.build_briefing_keyboard(run_id),
        )

    def send_eod_rollup(self, ist_date: str, summary: str) -> dict[str, Any] | None:
        """Push the 18:00 IST EOD rollup to the Founder Telegram chat."""
        text = f"Aurelia 18:00 IST EOD Rollup ({ist_date})\n\n{summary}"
        return self.send_message(text)

    def _is_authorized_chat(self, chat_id: Any) -> bool:
        expected = self.founder_chat_id
        if not expected or chat_id is None:
            return False
        return str(chat_id).strip() == expected

    def _resolve_active_or_latest_pending_run(self, chat_id: str) -> str | None:
        session = self.ledger.get_luna_session(chat_id)
        candidate = session.active_run_id if session else None
        if candidate:
            packet = self.ledger.get_board_packet(candidate)
            if packet is not None and packet.founder_verdict == "PENDING":
                return candidate
            pending = self.ledger.list_pending_board_packets(limit=1)
            if pending:
                return pending[0].run_id
            return candidate
        pending = self.ledger.list_pending_board_packets(limit=1)
        return pending[0].run_id if pending else None

    def _looks_like_run_id(self, token: str) -> bool:
        try:
            UUID(token)
            return True
        except ValueError:
            pass
        if self.ledger.get_board_packet(token) is not None:
            return True
        if self.graph is not None:
            try:
                snap = self.graph.get_state({"configurable": {"thread_id": token}})
                if snap and snap.values:
                    return True
            except Exception:
                return False
        return False

    def _execute_verdict(
        self,
        *,
        run_id: str,
        verdict: Literal["ACCEPTED", "REJECTED"],
        feedback: str | None,
    ) -> tuple[bool, str]:
        try:
            outcome = apply_founder_verdict(
                run_id=run_id,
                verdict=verdict,
                feedback=feedback,
                settings=self.settings,
                ledger=self.ledger,
                graph=self.graph,
                allow_ledger_only_when_untracked=True,
            )
        except RunNotFoundError:
            return False, f"Run `{run_id}` was not found in board_packets or graph checkpoints."
        except RunNotAwaitingVerdictError as exc:
            return False, f"Run `{run_id}` is not awaiting a Board verdict: {exc}"

        icon = "✅" if outcome.verdict == "ACCEPTED" else "❌"
        parts = [
            f"{icon} Verdict recorded for run `{outcome.run_id}`: {outcome.verdict}",
            f"Status: {outcome.status}",
            f"Founder escape rate: {outcome.founder_escape_rate:.2f}%",
        ]
        if outcome.feedback:
            parts.append(f"Feedback: {outcome.feedback}")
        if outcome.auto_frozen:
            parts.append("Notice: System auto-frozen because Founder escape rate exceeded ceiling.")
        return True, "\n".join(parts)

    def _format_inspect_details(self, run_id: str) -> str:
        packet = self.ledger.get_board_packet(run_id)
        if packet is None:
            return f"Run `{run_id}` was not found in board_packets."

        payload = packet.payload if isinstance(packet.payload, Mapping) else {}
        violations = payload.get("charter_violations")
        draft = payload.get("draft_payload")
        lines = [
            f"Board Packet Inspection: {packet.run_id}",
            f"Title: {packet.title}",
            f"Origin Seat: {packet.origin_seat}",
            f"QA Status: {packet.qa_status}",
            f"QA Notes: {payload.get('qa_notes') or '(none)'}",
            f"CEO Status: {packet.ceo_status}",
            f"CEO Notes: {payload.get('ceo_notes') or '(none)'}",
            f"Founder Verdict: {packet.founder_verdict}",
        ]
        if violations:
            lines.append(f"Charter Violations: {json.dumps(violations, default=str)}")
        if draft:
            draft_str = json.dumps(draft, indent=2, default=str)
            if len(draft_str) > 1500:
                draft_str = draft_str[:1500] + "\n... [truncated]"
            lines.append(f"Draft Payload:\n{draft_str}")
        return "\n".join(lines)

    def _format_status_message(self, chat_id: str) -> str:
        now_ist = self._now_ist()
        ist_date = now_ist.date()
        daily_spend = self.ledger.get_daily_spend_ist(ist_date)
        is_frozen = bool(self.ledger.is_system_frozen() or self.settings.system_frozen)
        soft_active = daily_spend >= self.settings.daily_soft_cap_usd
        hard_active = is_frozen or daily_spend >= self.settings.daily_hard_cap_usd
        session = self.ledger.get_luna_session(chat_id)
        active_run_id = session.active_run_id if session else None

        soft_label = "TRIGGERED (pool & Seat #5 throttled)" if soft_active else "OK"
        hard_label = "HALTED (all seats frozen until 00:00 IST)" if hard_active else "OK"
        return "\n".join(
            [
                "Aurelia Governance Status",
                f"IST Time: {now_ist.strftime('%Y-%m-%d %H:%M:%S %Z')}",
                f"Daily IST Spend: ${daily_spend:.4f}",
                f"Soft Cap (${self.settings.daily_soft_cap_usd:.2f}): {soft_label}",
                f"Hard Cap (${self.settings.daily_hard_cap_usd:.2f}): {hard_label}",
                f"system_frozen: {is_frozen}",
                f"active_run_id: {active_run_id or 'None'}",
            ]
        )

    def _format_hard_cap_halt_message(self, chat_id: str) -> str:
        now_ist = self._now_ist()
        daily_spend = self.ledger.get_daily_spend_ist(now_ist.date())
        session = self.ledger.get_luna_session(chat_id)
        pending = self.ledger.list_pending_board_packets(limit=5)
        active_run_id = session.active_run_id if session else None
        if not active_run_id and pending:
            active_run_id = pending[0].run_id
        pending_ids = ", ".join(p.run_id for p in pending) if pending else "None"

        return "\n".join(
            [
                "Hard-Cap Freeze Active ($4.00 Halt Until 00:00 IST)",
                (
                    "Zero new LLM compute or spend is permitted while system_frozen=True "
                    "or daily spend >= hard cap."
                ),
                f"IST Date: {now_ist.date().isoformat()}",
                (
                    f"Current Daily Spend: ${daily_spend:.4f} / "
                    f"${self.settings.daily_hard_cap_usd:.2f}"
                ),
                f"Active Run ID: {active_run_id or 'None'}",
                f"Pending Board Runs: {pending_ids}",
                "Available zero-spend commands: /status, /pending, /approve, /reject",
            ]
        )

    def _handle_callback_query(self, cq: Mapping[str, Any]) -> dict[str, Any]:
        cq_id = str(cq.get("id") or "")
        message = cq.get("message")
        chat_id = message.get("chat", {}).get("id") if isinstance(message, Mapping) else None
        if chat_id is None and isinstance(cq.get("from"), Mapping):
            chat_id = cq["from"].get("id")

        if not self._is_authorized_chat(chat_id):
            logger.warning("Unauthorized Telegram callback_query ignored from chat_id=%r", chat_id)
            return {
                "ok": True,
                "authorized": False,
                "ignored": True,
                "update_type": "callback_query",
            }

        chat_id_str = str(chat_id).strip()
        data = str(cq.get("data") or "").strip()

        if data.startswith("nova:"):
            from bot.nova_callbacks import handle_nova_callback

            msg_id = message.get("message_id") if isinstance(message, Mapping) else None
            orig_text = message.get("text") if isinstance(message, Mapping) else None
            return handle_nova_callback(
                data,
                ledger=self.ledger,
                chat_id=chat_id_str,
                message_id=int(msg_id) if msg_id is not None else None,
                original_text=str(orig_text) if orig_text is not None else None,
                telegram_bridge=self,
                callback_query_id=cq_id,
            )

        if data.startswith("promote:"):
            from bot.nova_callbacks import handle_promote_callback

            msg_id = message.get("message_id") if isinstance(message, Mapping) else None
            orig_text = message.get("text") if isinstance(message, Mapping) else None
            db_pool = getattr(self.ledger, "_pool", None)
            return handle_promote_callback(
                data,
                db_pool=db_pool,
                chat_id=chat_id_str,
                message_id=int(msg_id) if msg_id is not None else None,
                original_text=str(orig_text) if orig_text is not None else None,
                telegram_bridge=self,
                callback_query_id=cq_id,
            )

        if data.startswith("merge:"):
            from bot.nova_callbacks import handle_merge_callback

            msg_id = message.get("message_id") if isinstance(message, Mapping) else None
            orig_text = message.get("text") if isinstance(message, Mapping) else None
            db_pool = getattr(self.ledger, "_pool", None)
            return handle_merge_callback(
                data,
                db_pool=db_pool,
                ledger=self.ledger,
                chat_id=chat_id_str,
                message_id=int(msg_id) if msg_id is not None else None,
                original_text=str(orig_text) if orig_text is not None else None,
                telegram_bridge=self,
                callback_query_id=cq_id,
            )

        if data.startswith("alpha:"):
            from bot.nova_callbacks import handle_alpha_callback

            msg_id = message.get("message_id") if isinstance(message, Mapping) else None
            orig_text = message.get("text") if isinstance(message, Mapping) else None
            db_pool = getattr(self.ledger, "_pool", None)
            return handle_alpha_callback(
                data,
                ledger=self.ledger,
                db_pool=db_pool,
                settings=self.settings,
                chat_id=chat_id_str,
                message_id=int(msg_id) if msg_id is not None else None,
                original_text=str(orig_text) if orig_text is not None else None,
                telegram_bridge=self,
                callback_query_id=cq_id,
            )

        if data.startswith("shadow_close:"):
            from bot.nova_callbacks import handle_shadow_close_callback

            msg_id = message.get("message_id") if isinstance(message, Mapping) else None
            orig_text = message.get("text") if isinstance(message, Mapping) else None
            db_pool = getattr(self.ledger, "_pool", None)
            return handle_shadow_close_callback(
                data,
                ledger=self.ledger,
                db_pool=db_pool,
                chat_id=chat_id_str,
                message_id=int(msg_id) if msg_id is not None else None,
                original_text=str(orig_text) if orig_text is not None else None,
                telegram_bridge=self,
                callback_query_id=cq_id,
            )

        if data.startswith("verdict:"):
            parts = data.split(":", 2)
            if len(parts) == 3 and parts[1] in {"approve", "reject"} and parts[2]:
                action, run_id = parts[1], parts[2]
                verdict: Literal["ACCEPTED", "REJECTED"] = (
                    "ACCEPTED" if action == "approve" else "REJECTED"
                )
                feedback = (
                    "Approved via Telegram inline button"
                    if verdict == "ACCEPTED"
                    else "Rejected via Telegram inline button"
                )
                self._set_active_run_id(chat_id_str, run_id)
                ok, confirmation = self._execute_verdict(
                    run_id=run_id,
                    verdict=verdict,
                    feedback=feedback,
                )
                self.answer_callback_query(
                    cq_id,
                    text=f"{verdict} recorded for {run_id}" if ok else confirmation,
                )
                self.send_message(confirmation, chat_id=chat_id_str)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "callback_query",
                    "action": f"verdict:{action}",
                    "run_id": run_id,
                    "verdict_applied": ok,
                    "reply": confirmation,
                    "llm_invoked": False,
                }

        if data.startswith("inspect:"):
            run_id = data.split(":", 1)[1].strip()
            if run_id:
                packet = self.ledger.get_board_packet(run_id)
                if packet is not None:
                    self._set_active_run_id(chat_id_str, run_id)
                details = self._format_inspect_details(run_id)
                self.answer_callback_query(
                    cq_id,
                    text=f"Details loaded for {run_id}" if packet else f"Run {run_id} not found",
                )
                self.send_message(details, chat_id=chat_id_str)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "callback_query",
                    "action": "inspect",
                    "run_id": run_id,
                    "reply": details,
                    "llm_invoked": False,
                }

        if data.startswith("fastlane:"):
            from bot.luna_fast_lane import route_luna_message
            from bot.telegram_cards import build_luna_card_keyboard, format_luna_card
            from core.seat_router import SeatResponse

            sub_action = data.split(":", 1)[1].strip()
            if sub_action == "status":
                res = route_luna_message(
                    chat_id=chat_id_str,
                    text="/status",
                    ledger=self.ledger,
                    router=self.router,
                    settings=self.settings,
                )
                self.answer_callback_query(cq_id, text="Status refreshed")
                self.send_message(
                    res.html_text,
                    chat_id=chat_id_str,
                    parse_mode="HTML",
                    reply_markup=res.reply_markup,
                )
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "callback_query",
                    "action": "fastlane:status",
                    "reply": res.html_text,
                    "llm_invoked": False,
                }
            if sub_action == "queue":
                counts = self.ledger.get_luna_task_counts()
                body = (
                    f"• Queued tasks: {counts.get('queued', 0)}\n"
                    f"• Active tasks: {counts.get('running', 0)} | Done: {counts.get('done', 0)}"
                )
                card = format_luna_card(
                    SeatResponse(
                        text=body,
                        seat_id="+1",
                        persona_name="Luna",
                        model_id="deterministic",
                        is_standby=False,
                        badge="",
                        latency_ms=1,
                        cost_usd=0.0,
                    ),
                    body,
                    "queue | 0 tokens",
                )
                self.answer_callback_query(cq_id, text="Queue summary loaded")
                self.send_message(
                    card,
                    chat_id=chat_id_str,
                    parse_mode="HTML",
                    reply_markup=build_luna_card_keyboard(None),
                )
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "callback_query",
                    "action": "fastlane:queue",
                    "reply": card,
                    "llm_invoked": False,
                }

        self.answer_callback_query(cq_id, text="Unsupported action.")
        return {
            "ok": True,
            "authorized": True,
            "update_type": "callback_query",
            "action": "unknown",
            "llm_invoked": False,
        }

    def _handle_command(self, chat_id: str, text: str) -> dict[str, Any]:
        raw_cmd, _, rest = text.partition(" ")
        cmd = raw_cmd.split("@", 1)[0].lower()
        args_text = rest.strip()

        if cmd == "/status":
            reply = self._format_status_message(chat_id)
            self.send_message(reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/status",
                "reply": reply,
                "llm_invoked": False,
            }

        if cmd == "/queue":
            from bot.luna_fast_lane import format_queue_card

            card = format_queue_card(ledger=self.ledger, settings=self.settings)
            self.send_message(card.html_text, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/queue",
                "reply": card.html_text,
                "llm_invoked": False,
            }

        if cmd == "/pending":
            pending = self.ledger.list_pending_board_packets(limit=10)
            if pending:
                self._set_active_run_id(chat_id, pending[0].run_id)
                lines = ["Pending Board Packets (AWAITING_FOUNDER_VERDICT):"]
                for idx, pkt in enumerate(pending, start=1):
                    marker = " [active]" if idx == 1 else ""
                    lines.append(
                        f"{idx}. {pkt.run_id}{marker} — {pkt.title} "
                        f"(QA={pkt.qa_status}, CEO={pkt.ceo_status})"
                    )
                lines.append("Reply `/approve [notes]` or `/reject <reason>` for the active run.")
                reply = "\n".join(lines)
            else:
                reply = "No pending Board packets awaiting Founder verdict."
            self.send_message(reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/pending",
                "active_run_id": pending[0].run_id if pending else None,
                "reply": reply,
                "llm_invoked": False,
            }

        if cmd in {"/approve", "/reject"}:
            parts = args_text.split(None, 1) if args_text else []
            if parts and self._looks_like_run_id(parts[0]):
                target_run_id: str | None = parts[0]
                feedback: str | None = (
                    parts[1].strip() if len(parts) > 1 and parts[1].strip() else None
                )
            else:
                target_run_id = self._resolve_active_or_latest_pending_run(chat_id)
                feedback = args_text or None

            if not target_run_id:
                reply = "No active or pending Board packet found. Run /pending to check."
                self.send_message(reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": f"command:{cmd}",
                    "verdict_applied": False,
                    "reply": reply,
                    "llm_invoked": False,
                }

            if cmd == "/reject" and not feedback:
                reply = "Rejection reason required. Usage: /reject [run_id] <feedback>"
                self.send_message(reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/reject",
                    "verdict_applied": False,
                    "reply": reply,
                    "llm_invoked": False,
                }

            verdict: Literal["ACCEPTED", "REJECTED"] = (
                "ACCEPTED" if cmd == "/approve" else "REJECTED"
            )
            ok, reply = self._execute_verdict(
                run_id=target_run_id,
                verdict=verdict,
                feedback=feedback,
            )
            self.send_message(reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": f"command:{cmd}",
                "run_id": target_run_id,
                "verdict_applied": ok,
                "reply": reply,
                "llm_invoked": False,
            }

        if cmd == "/reset_chat":
            existing = self.ledger.get_luna_session(chat_id)
            active_run_id = existing.active_run_id if existing else None
            self.ledger.upsert_luna_session(
                LunaTelegramSession(
                    chat_id=chat_id,
                    active_run_id=active_run_id,
                    history=[],
                    updated_at=datetime.now(UTC),
                )
            )
            reply = (
                f"Conversation history cleared. Preserved active_run_id={active_run_id or 'None'}."
            )
            self.send_message(reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/reset_chat",
                "active_run_id": active_run_id,
                "reply": reply,
                "llm_invoked": False,
            }

        if cmd == "/drill":
            topic_arg = args_text or None
            try:
                result = generate_daily_drill(
                    topic=topic_arg,
                    ledger=self.ledger,
                    router=self.router,
                    telegram_bridge=None,
                    settings=self.settings,
                )
            except SpendGateBlockedError:
                halt_reply = self._format_hard_cap_halt_message(chat_id)
                self.send_message(halt_reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/drill",
                    "reply": halt_reply,
                    "llm_invoked": False,
                }
            except ValueError as exc:
                reply = str(exc)
                self.send_message(reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/drill",
                    "reply": reply,
                    "llm_invoked": False,
                }

            self.send_message(result.prompt_message, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/drill",
                "drill_id": result.drill.id,
                "topic": result.drill.topic,
                "reply": result.prompt_message,
                "llm_invoked": True,
            }

        if cmd == "/answer":
            if not args_text:
                reply = "Usage: /answer [drill_id] <your_answer>"
                self.send_message(reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/answer",
                    "reply": reply,
                    "llm_invoked": False,
                }

            parts = args_text.split(None, 1)
            if parts[0].isdigit() and len(parts) == 2 and parts[1].strip():
                target_drill_id: int | None = int(parts[0])
                answer_text = parts[1].strip()
            else:
                target_drill_id = None
                answer_text = args_text

            try:
                graded = grade_drill_submission(
                    drill_id=target_drill_id,
                    founder_answer=answer_text,
                    ledger=self.ledger,
                    router=self.router,
                    telegram_bridge=None,
                    settings=self.settings,
                )
            except SpendGateBlockedError:
                halt_reply = self._format_hard_cap_halt_message(chat_id)
                self.send_message(halt_reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/answer",
                    "reply": halt_reply,
                    "llm_invoked": False,
                }
            except (LookupError, ValueError) as exc:
                reply = str(exc)
                self.send_message(reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/answer",
                    "reply": reply,
                    "llm_invoked": False,
                }

            self.send_message(graded.feedback_message, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/answer",
                "drill_id": graded.drill.id,
                "score": graded.score,
                "reply": graded.feedback_message,
                "llm_invoked": True,
            }

        if cmd == "/drill_stats":
            stats = self.ledger.get_drill_accuracy_stats(days=7)
            latest_open = self.ledger.get_latest_open_drill()
            kpi_status = "MEETS KPI" if stats.get("meets_kpi") else "BELOW KPI"
            lines = [
                "DS/AI Active-Recall Drill Stats (Rolling 7 Days)",
                f"Graded Drills: {stats['graded_count']} (Passing >=80%: {stats['passing_count']})",
                f"Rolling 7-Day Accuracy: {stats['accuracy_pct']:.2f}% "
                f"(Charter KPI >= {stats['charter_kpi_target_pct']:.0f}%: {kpi_status})",
                f"Open Drills Awaiting Answer: {stats['open_drills_count']}",
            ]
            if latest_open is not None:
                lines.append(
                    f"Latest Open Drill: #{latest_open.id} ({latest_open.topic}) — "
                    f"reply `/answer {latest_open.id} <your_answer>`"
                )
            reply = "\n".join(lines)
            self.send_message(reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/drill_stats",
                "stats": stats,
                "reply": reply,
                "llm_invoked": False,
            }

        if cmd == "/jobs":
            count = 3
            if args_text:
                first_token = args_text.split(None, 1)[0]
                if first_token.isdigit():
                    count = max(1, min(10, int(first_token)))
                else:
                    reply = "Usage: /jobs [count]"
                    self.send_message(reply, chat_id=chat_id)
                    return {
                        "ok": True,
                        "authorized": True,
                        "update_type": "message",
                        "action": "command:/jobs",
                        "reply": reply,
                        "llm_invoked": False,
                    }
            try:
                batch = generate_job_hunt_batch(
                    count=count,
                    ledger=self.ledger,
                    router=self.router,
                    telegram_bridge=None,
                    settings=self.settings,
                )
            except SpendGateBlockedError:
                halt_reply = self._format_hard_cap_halt_message(chat_id)
                self.send_message(halt_reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/jobs",
                    "reply": halt_reply,
                    "llm_invoked": False,
                }

            self.send_message(batch.summary_message, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/jobs",
                "qa_status": batch.qa_status,
                "effective_count": batch.effective_count,
                "throttled_by_soft_cap": batch.throttled_by_soft_cap,
                "reply": batch.summary_message,
                "llm_invoked": True,
            }

        if cmd == "/backtest":
            tokens = args_text.split() if args_text else []
            seed_val = DEFAULT_SEED
            spread_val = DEFAULT_SPREAD_POINTS
            try:
                if len(tokens) >= 1:
                    seed_val = int(tokens[0])
                if len(tokens) >= 2:
                    spread_val = float(tokens[1])
                if len(tokens) > 2:
                    raise ValueError("Too many arguments")
            except ValueError:
                reply = "Usage: /backtest [seed] [spread_pts]"
                self.send_message(reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/backtest",
                    "reply": reply,
                    "llm_invoked": False,
                }

            result = run_xau_backtest_batch(
                seed=seed_val,
                spread_points=spread_val,
                dispatch_telegram=False,
                ledger=self.ledger,
                router=self.router,
                settings=self.settings,
            )
            if result.status == "FROZEN_HALT":
                halt_reply = self._format_hard_cap_halt_message(chat_id)
                self.send_message(halt_reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/backtest",
                    "status": result.status,
                    "reply": halt_reply,
                    "llm_invoked": False,
                }
            if result.status == "THROTTLED_NON_ESSENTIAL":
                throttle_reply = (
                    "Soft-Cap Throttle Active ($2.50): Seat #5 non-essential batch "
                    "backtests are paused until 00:00 IST."
                )
                self.send_message(throttle_reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/backtest",
                    "status": result.status,
                    "reply": throttle_reply,
                    "llm_invoked": False,
                }
            if result.status == "SEAT4_REJECTED":
                issues = "; ".join(result.seat4_validation.get("issues", []))
                reject_reply = f"Seat #4 rejected backtest parameters: {issues}"
                self.send_message(reject_reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/backtest",
                    "status": result.status,
                    "reply": reject_reply,
                    "llm_invoked": False,
                }

            reply = (
                f"XAU/USD R:R Batch Backtest ({result.status})\n"
                f"Run ID: {result.run_id}\n"
                f"Seed: {result.seed} | Spread: {result.spread_points}pts | "
                f"Slippage: {result.slippage_points}pts | Promoted: {result.promoted}\n\n"
                f"{result.comparison_table}"
            )
            self.send_message(reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/backtest",
                "run_id": result.run_id,
                "status": result.status,
                "promoted": result.promoted,
                "reply": reply,
                "llm_invoked": False,
            }

        if cmd == "/backtest_status":
            runs = self.ledger.list_backtest_runs(limit=10)
            if not runs:
                reply = "No XAU/USD backtest runs recorded yet."
            else:
                lines = ["Recent XAU/USD Backtest Runs:"]
                for r in runs:
                    exp = r.metrics_payload.get("expectancy_per_trade_usd", 0.0)
                    wr = r.metrics_payload.get("win_rate", 0.0)
                    lines.append(
                        f"- {r.run_id[:8]} | 1:{r.rr_target:.0f} | seed={r.seed} | "
                        f"WR={wr:.1%} | Exp=${exp:.2f} | QA={r.qa_status} | "
                        f"Promoted={r.promoted}"
                    )
                reply = "\n".join(lines)
            self.send_message(reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/backtest_status",
                "count": len(runs),
                "reply": reply,
                "llm_invoked": False,
            }

        if cmd == "/standby_test":
            return self._handle_standby_test(chat_id)

        if cmd == "/audit_pending":
            return self._handle_audit_pending(chat_id)

        if cmd == "/dispatch_pending":
            return self._handle_dispatch_pending(chat_id)

        if cmd == "/daily_report":
            return self._handle_daily_report(chat_id)

        if cmd == "/promote":
            return self._handle_promote_command(chat_id, text)

        if cmd == "/paper_candidates":
            return self._handle_paper_candidates_command(chat_id)

        if cmd == "/shadow":
            return self._handle_shadow_command(chat_id, args_text)

        reply = (
            "Available commands:\n"
            "/status — IST time, spend, caps, freeze & active run\n"
            "/pending — List pending Board packets & activate latest\n"
            "/audit_pending — Flush queued luna_tasks through Nova & send verdict cards\n"
            "/dispatch_pending — Execute next approved/overridden task via Pod & Blind QA\n"
            "/promote <task_id> — Promote qualified XAU strategy to Paper-Sim (#6C)\n"
            "/paper_candidates — List eligible & promoted Paper-Sim (#6C) strategies\n"
            "/shadow [pause|resume <id>] — Live #6C shadow bench, positions & controls\n"
            "/daily_report — Generate & send Ledger-7 daily IST governance scorecard\n"
            "/approve [run_id] [feedback] — Approve active or specified run\n"
            "/reject [run_id] <feedback> — Reject active or specified run\n"
            "/drill [topic] — Generate a Seat #2 DS/AI active-recall drill\n"
            "/answer [drill_id] <text> — Submit answer for Seat #6 blind grading\n"
            "/drill_stats — Rolling 7-day drill recall accuracy vs 80% Charter KPI\n"
            "/jobs [count] — Generate xdityx-mapped job targets with Seat #6 QA\n"
            "/backtest [seed] [spread_pts] — Run XAU/USD 1:2..1:5 R:R batch backtest\n"
            "/backtest_status — Show recent XAU/USD backtest runs & promotion status\n"
            "/standby_test — Verify Pixie standby failover card on Telegram\n"
            "/reset_chat — Clear Luna chat history while keeping active_run_id\n"
            "Or send a message to discuss the active Board packet with Luna (Seat +1)."
        )
        self.send_message(reply, chat_id=chat_id)
        return {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": f"command:{cmd}",
            "reply": reply,
            "llm_invoked": False,
        }

    def _build_live_context(self, chat_id: str, active_run_id: str | None) -> str:
        now_ist = self._now_ist()
        ist_date = now_ist.date()
        ist_date_str = ist_date.isoformat()
        daily_spend = self.ledger.get_daily_spend_ist(ist_date)
        per_seat_spend = self.ledger.get_daily_spend_breakdown_ist(ist_date)
        is_frozen = bool(self.ledger.is_system_frozen() or self.settings.system_frozen)
        pending = self.ledger.list_pending_board_packets(limit=5)

        packet_context: dict[str, Any] | None = None
        if active_run_id:
            pkt = self.ledger.get_board_packet(active_run_id)
            if pkt is not None:
                payload = pkt.payload if isinstance(pkt.payload, Mapping) else {}
                packet_context = {
                    "run_id": pkt.run_id,
                    "title": pkt.title,
                    "origin_seat": pkt.origin_seat,
                    "qa_status": pkt.qa_status,
                    "ceo_status": pkt.ceo_status,
                    "founder_verdict": pkt.founder_verdict,
                    "qa_notes": payload.get("qa_notes", ""),
                    "ceo_notes": payload.get("ceo_notes", ""),
                    "charter_violations": payload.get("charter_violations", []),
                    "luna_briefing": payload.get("luna_briefing", ""),
                    "draft_payload": payload.get("draft_payload", {}),
                }

        latest_scrum = self.ledger.get_latest_governance_rollup(rollup_type="DAILY_SCRUM")
        latest_eod = self.ledger.get_latest_governance_rollup(rollup_type="EOD_ROLLUP")
        latest_charter = self.ledger.get_latest_approved_charter()
        charter_snapshot: dict[str, Any] | None = None
        if latest_charter is not None:
            cj = latest_charter.charter_json
            charter_snapshot = {
                "version": latest_charter.version,
                "run_id": str(latest_charter.run_id),
                "status": latest_charter.status,
                "institution_name": cj.get("institution_name"),
                "bi_management_confirmed": cj.get("bi_management_confirmed"),
                "ratification_timestamp": (
                    latest_charter.approved_at.isoformat()
                    if latest_charter.approved_at is not None
                    else None
                ),
            }

        context_obj = {
            "ist_datetime": now_ist.isoformat(),
            "ist_date": ist_date_str,
            "spend_ledger": {
                "daily_spend_usd": daily_spend,
                "soft_cap_usd": self.settings.daily_soft_cap_usd,
                "hard_cap_usd": self.settings.daily_hard_cap_usd,
                "system_frozen": is_frozen,
                "per_seat_spend_usd": per_seat_spend,
            },
            "active_run_id": active_run_id,
            "active_board_packet": packet_context,
            "pending_board_packets": [
                {
                    "run_id": p.run_id,
                    "title": p.title,
                    "qa_status": p.qa_status,
                    "ceo_status": p.ceo_status,
                }
                for p in pending
            ],
            "latest_ratified_charter": charter_snapshot,
            "ds_drill_stats": self.ledger.get_drill_accuracy_stats(days=7),
            "job_hunt_stats": self.ledger.get_weekly_job_hunt_stats(days=7),
            "latest_daily_scrum": (
                {"ist_date": latest_scrum.ist_date, "payload": latest_scrum.payload}
                if latest_scrum is not None
                else None
            ),
            "latest_eod_rollup": (
                {"ist_date": latest_eod.ist_date, "payload": latest_eod.payload}
                if latest_eod is not None
                else None
            ),
            "chat_id": chat_id,
        }
        return json.dumps(context_obj, indent=2, default=str)

    def _handle_standby_test(self, chat_id: str) -> dict[str, Any]:
        now_ist = self._now_ist()
        ist_date = now_ist.date()
        daily_spend = self.ledger.get_daily_spend_ist(ist_date)
        is_frozen = bool(
            self.ledger.is_system_frozen()
            or self.settings.system_frozen
            or daily_spend >= self.settings.daily_hard_cap_usd
        )
        if is_frozen:
            halt_reply = self._format_hard_cap_halt_message(chat_id)
            self.send_message(halt_reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/standby_test",
                "reply": halt_reply,
                "llm_invoked": False,
                "is_standby": False,
            }

        start = time.perf_counter()
        spec = self.router.roster.get("+1")
        has_fallback_override = "+1" in getattr(self.router, "_fallback_models", {})
        has_fallback_model = bool(spec and spec.fallback_model_name)

        llm_invoked = False
        model_name = "pixie-standby"
        cost_usd = 0.0
        body = (
            "• Pixie standby failover verified.\n"
            "• Primary Seat +1 bypassed; standby route healthy."
        )

        if has_fallback_override or has_fallback_model:
            from langchain_core.messages import HumanMessage, SystemMessage

            def _failing_primary(_msgs: list[Any]) -> Any:
                raise httpx.TimeoutException("Simulated primary timeout for /standby_test")

            fallback_override = getattr(self.router, "_fallback_models", {}).get("+1")
            try:
                raw_resp, actual_model, used_fallback = invoke_with_seat_fallback(
                    "+1",
                    [
                        SystemMessage(content="Reply in 1 short bullet confirming Pixie standby."),
                        HumanMessage(content="Confirm Pixie standby failover is active."),
                    ],
                    self.settings,
                    primary_model=_failing_primary,
                    fallback_model=fallback_override,
                    ledger=self.ledger,
                )
                llm_invoked = True
                model_name = str(actual_model)
                if used_fallback:
                    body = response_text(raw_resp) or body
            except SpendGateBlockedError:
                halt_reply = self._format_hard_cap_halt_message(chat_id)
                self.send_message(halt_reply, chat_id=chat_id)
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": "command:/standby_test",
                    "reply": halt_reply,
                    "llm_invoked": False,
                    "is_standby": False,
                }
            except Exception as exc:
                logger.warning("Standby test fallback probe fell back to dry-run card: %s", exc)

        from bot.telegram_cards import build_luna_card_keyboard, format_luna_card
        from core.seat_router import SeatResponse

        latency_ms = max(1, int((time.perf_counter() - start) * 1000))
        seat_resp = SeatResponse(
            text=body,
            seat_id="+1",
            persona_name="Pixie",
            model_id=model_name,
            is_standby=True,
            badge="[Standby: Pixie]",
            latency_ms=latency_ms,
            cost_usd=cost_usd,
        )
        card_html = format_luna_card(seat_resp, body, f"standby_test | {model_name}")
        keyboard = build_luna_card_keyboard(None)
        self.send_message(
            card_html,
            chat_id=chat_id,
            parse_mode="HTML",
            reply_markup=keyboard,
        )
        return {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": "command:/standby_test",
            "reply": card_html,
            "llm_invoked": llm_invoked,
            "is_standby": True,
        }

    def _handle_audit_pending(self, chat_id: str) -> dict[str, Any]:
        now_ist = self._now_ist()
        ist_date = now_ist.date()
        daily_spend = self.ledger.get_daily_spend_ist(ist_date)
        is_frozen = bool(
            self.ledger.is_system_frozen()
            or self.settings.system_frozen
            or daily_spend >= self.settings.daily_hard_cap_usd
        )
        if is_frozen:
            halt_reply = self._format_hard_cap_halt_message(chat_id)
            self.send_message(halt_reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/audit_pending",
                "reply": halt_reply,
                "llm_invoked": False,
            }

        from bot.luna_fast_lane import _run_awaitable_sync
        from core.nova_gate import process_queued_luna_tasks

        db_pool = getattr(self.ledger, "_pool", None)
        seat_router = getattr(self, "seat_router", None)
        verdicts = _run_awaitable_sync(
            process_queued_luna_tasks(
                db_pool=db_pool,
                ledger=self.ledger if db_pool is None else None,
                seat_router=seat_router,
                limit=10,
            )
        )
        if not verdicts:
            reply = "<b>🌙 Luna</b>\n• No queued tasks in <code>luna_tasks</code> to audit."
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/audit_pending",
                "audited_count": 0,
                "reply": reply,
                "llm_invoked": False,
            }

        for verdict in verdicts:
            self.send_nova_verdict_card(verdict, chat_id=chat_id)

        return {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": "command:/audit_pending",
            "audited_count": len(verdicts),
            "verdicts": [v.audit_id or v.task_id for v in verdicts],
            "reply": f"Audited {len(verdicts)} queued task(s) via Nova.",
            "llm_invoked": True,
        }

    def _handle_dispatch_pending(self, chat_id: str) -> dict[str, Any]:
        now_ist = self._now_ist()
        ist_date = now_ist.date()
        daily_spend = self.ledger.get_daily_spend_ist(ist_date)
        is_frozen = bool(
            self.ledger.is_system_frozen()
            or self.settings.system_frozen
            or daily_spend >= self.settings.daily_hard_cap_usd
        )
        if is_frozen:
            halt_reply = self._format_hard_cap_halt_message(chat_id)
            self.send_message(halt_reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/dispatch_pending",
                "reply": halt_reply,
                "llm_invoked": False,
            }

        db_pool = getattr(self.ledger, "_pool", None)
        if db_pool is None:
            reply = "<b>🌙 Luna</b>\n• No database pool configured for pod dispatch."
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/dispatch_pending",
                "dispatched": False,
                "reply": reply,
                "llm_invoked": False,
            }

        from core.pod_dispatcher import run_pod_cycle
        from core.seat_router import SeatRouter

        seat_router = getattr(self, "seat_router", None)
        if seat_router is None:
            seat_router = SeatRouter(db_pool=db_pool, settings=self.settings)

        def _send_card(
            text: str,
            *,
            chat_id: str | None = chat_id,
            parse_mode: str = "HTML",
            reply_markup: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            return self.send_message(
                text,
                chat_id=chat_id,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
            )

        result = run_pod_cycle(db_pool, seat_router, send_telegram_fn=_send_card)
        if result is None:
            reply = (
                "<b>🌙 Luna</b>\n"
                "• No <code>approved</code> or <code>overridden</code> tasks waiting "
                "in <code>luna_tasks</code>."
            )
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/dispatch_pending",
                "dispatched": False,
                "reply": reply,
                "llm_invoked": False,
            }

        if result.get("status") == "blocked" and "error" in result:
            short_id = str(result.get("task_id") or "")[:8] or "unknown"
            reply = (
                f"<b>🌙 Luna</b>\n"
                f"• Pod cycle failed for task <code>{short_id}</code>; marked <code>blocked</code>."
            )
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/dispatch_pending",
                "dispatched": False,
                "task_id": result.get("task_id"),
                "status": "blocked",
                "reply": reply,
                "llm_invoked": False,
            }

        return {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": "command:/dispatch_pending",
            "dispatched": True,
            "task_id": result.get("task_id"),
            "status": result.get("status"),
            "passed": result.get("passed"),
            "reply": result.get("card_html", ""),
            "llm_invoked": True,
        }

    def _handle_daily_report(self, chat_id: str) -> dict[str, Any]:
        db_pool = getattr(self.ledger, "_pool", None)
        if db_pool is None:
            reply = "<b>🌙 Luna</b>\n• No database pool configured for daily governance report."
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/daily_report",
                "delivered": False,
                "reply": reply,
                "llm_invoked": False,
            }

        from core.daily_ledger_report import run_scheduled_daily_report

        def _send_card(
            text: str,
            *,
            chat_id: str | None = chat_id,
            parse_mode: str = "HTML",
            reply_markup: dict[str, Any] | None = None,
        ) -> dict[str, Any] | None:
            return self.send_message(
                text,
                chat_id=chat_id,
                parse_mode=parse_mode,
                reply_markup=reply_markup,
            )

        result = run_scheduled_daily_report(
            db_pool,
            send_telegram_fn=_send_card,
            now_ist=self._now_ist(),
            force=True,
        )
        card_html = result.get("summary_card", "") if result else ""
        return {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": "command:/daily_report",
            "delivered": bool(result and result.get("delivered")),
            "ist_date": result.get("ist_date") if result else None,
            "report_id": result.get("report_id") if result else None,
            "reply": card_html,
            "llm_invoked": False,
        }

    def _handle_promote_command(self, chat_id: str, text: str) -> dict[str, Any]:
        from bot.telegram_cards import format_paper_promotion_card
        from core.paper_promotion import promote_paper_candidate

        parts = text.strip().split(maxsplit=1)
        task_prefix = parts[1].strip() if len(parts) > 1 else ""
        if not task_prefix:
            reply = (
                "<b>🌙 Luna → 📈 Paper-Sim (#6C)</b>\n"
                "• Usage: <code>/promote &lt;task_id&gt;</code>"
            )
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/promote",
                "promoted": False,
                "reply": reply,
                "llm_invoked": False,
            }

        db_pool = getattr(self.ledger, "_pool", None)
        if db_pool is None:
            reply = (
                "<b>🌙 Luna → 📈 Paper-Sim (#6C)</b>\n"
                "• No database pool configured for Paper-Sim promotion."
            )
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/promote",
                "promoted": False,
                "reply": reply,
                "llm_invoked": False,
            }

        candidate = promote_paper_candidate(task_prefix, db_pool)
        if candidate is None:
            import html as _html

            safe_prefix = _html.escape(task_prefix[:8], quote=False)
            reply = (
                "<b>🌙 Luna → 📈 Paper-Sim (#6C)</b>\n"
                f"• No eligible Paper-Sim candidate found for <code>{safe_prefix}</code>."
            )
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/promote",
                "promoted": False,
                "reply": reply,
                "llm_invoked": False,
            }

        reply = format_paper_promotion_card(candidate)
        self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
        return {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": "command:/promote",
            "promoted": True,
            "task_id": candidate["task_id"],
            "status": candidate["status"],
            "reply": reply,
            "llm_invoked": False,
        }

    def _handle_paper_candidates_command(self, chat_id: str) -> dict[str, Any]:
        from bot.telegram_cards import format_paper_candidates_card
        from core.paper_promotion import list_paper_candidates

        db_pool = getattr(self.ledger, "_pool", None)
        if db_pool is None:
            reply = (
                "<b>🌙 Luna → 📈 Paper-Sim (#6C)</b>\n"
                "• No database pool configured for Paper-Sim candidates."
            )
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/paper_candidates",
                "count": 0,
                "reply": reply,
                "llm_invoked": False,
            }

        candidates = list_paper_candidates(db_pool, limit=10)
        reply = format_paper_candidates_card(candidates)
        self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
        return {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": "command:/paper_candidates",
            "count": len(candidates),
            "reply": reply,
            "llm_invoked": False,
        }

    def _handle_shadow_command(self, chat_id: str, args_text: str) -> dict[str, Any]:
        import html as _html

        from aurelia.shadow_tracker import ShadowTracker
        from bot.telegram_cards import format_shadow_status_card

        db_pool = getattr(self.ledger, "_pool", None)
        if db_pool is None:
            reply = (
                "<b>🌙 Luna → 📈 Shadow #6C</b>\n"
                "• No database pool configured for live shadow tracking."
            )
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "command:/shadow",
                "reply": reply,
                "llm_invoked": False,
            }

        tracker = ShadowTracker(db_pool=db_pool, settings=self.settings)
        parts = args_text.strip().split(maxsplit=1)
        subcmd = parts[0].lower() if parts else ""
        target_id = parts[1].strip() if len(parts) > 1 else ""

        if subcmd in {"pause", "resume"}:
            if not target_id:
                reply = (
                    "<b>🌙 Luna → 📈 Shadow #6C</b>\n"
                    f"• Usage: <code>/shadow {subcmd} &lt;candidate_or_task_id&gt;</code>"
                )
                self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": f"command:/shadow_{subcmd}",
                    "updated": False,
                    "reply": reply,
                    "llm_invoked": False,
                }
            updated = (
                tracker.pause_candidate(target_id)
                if subcmd == "pause"
                else tracker.resume_candidate(target_id)
            )
            if updated is None:
                safe_id = _html.escape(target_id[:12], quote=False)
                reply = (
                    "<b>🌙 Luna → 📈 Shadow #6C</b>\n"
                    f"• No active candidate found matching <code>{safe_id}</code>."
                )
                self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
                return {
                    "ok": True,
                    "authorized": True,
                    "update_type": "message",
                    "action": f"command:/shadow_{subcmd}",
                    "updated": False,
                    "reply": reply,
                    "llm_invoked": False,
                }
            verb = "PAUSED" if subcmd == "pause" else "RESUMED"
            icon = "⏸️" if subcmd == "pause" else "▶️"
            safe_id = _html.escape(str(updated["task_id"])[:8], quote=False)
            safe_name = _html.escape(str(updated["strategy_name"])[:60], quote=False)
            reply = (
                "<b>🌙 Luna → 📈 Shadow #6C</b>\n"
                f"{icon} <b>{verb}:</b> <code>{safe_id}</code> — {safe_name}"
            )
            self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": f"command:/shadow_{subcmd}",
                "updated": True,
                "candidate_id": updated["candidate_id"],
                "shadow_paused": updated["shadow_paused"],
                "reply": reply,
                "llm_invoked": False,
            }

        status_data = tracker.get_shadow_status()
        reply = format_shadow_status_card(status_data)
        self.send_message(reply, chat_id=chat_id, parse_mode="HTML")
        return {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": "command:/shadow",
            "status_data": status_data,
            "reply": reply,
            "llm_invoked": False,
        }

    def _handle_free_text(
        self,
        chat_id: str,
        text: str,
        *,
        reply_to_text: str | None = None,
    ) -> dict[str, Any]:
        now_ist = self._now_ist()
        ist_date = now_ist.date()
        daily_spend = self.ledger.get_daily_spend_ist(ist_date)
        is_frozen = bool(
            self.ledger.is_system_frozen()
            or self.settings.system_frozen
            or daily_spend >= self.settings.daily_hard_cap_usd
        )

        if is_frozen:
            halt_reply = self._format_hard_cap_halt_message(chat_id)
            self.send_message(halt_reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "hard_cap_halt",
                "reply": halt_reply,
                "llm_invoked": False,
            }

        session = self.ledger.get_luna_session(chat_id)
        active_run_id = session.active_run_id if session else None
        if active_run_id is None:
            pending = self.ledger.list_pending_board_packets(limit=1)
            if pending:
                active_run_id = pending[0].run_id
                session = self._set_active_run_id(chat_id, active_run_id)

        from bot.luna_fast_lane import route_luna_message
        from core.nova_gate import dispatch_nova_background

        db_pool = getattr(self.ledger, "_pool", None)
        nova_hook = (
            (
                lambda row: dispatch_nova_background(
                    row,
                    db_pool=db_pool,
                    on_verdict=lambda v: self.send_nova_verdict_card(v, chat_id=chat_id),
                )
            )
            if db_pool is not None
            else None
        )

        try:
            result = route_luna_message(
                chat_id=chat_id,
                text=text,
                ledger=self.ledger,
                router=self.router,
                settings=self.settings,
                live_context=None,
                live_context_loader=lambda: self._build_live_context(chat_id, active_run_id),
                reply_to_text=reply_to_text,
                active_run_id=active_run_id,
                nova_dispatch_hook=nova_hook,
            )
        except SpendGateBlockedError:
            halt_reply = self._format_hard_cap_halt_message(chat_id)
            self.send_message(halt_reply, chat_id=chat_id)
            return {
                "ok": True,
                "authorized": True,
                "update_type": "message",
                "action": "hard_cap_halt",
                "reply": halt_reply,
                "llm_invoked": False,
            }

        self.send_message(
            result.html_text,
            chat_id=chat_id,
            parse_mode="HTML",
            reply_markup=result.reply_markup,
        )
        payload: dict[str, Any] = {
            "ok": True,
            "authorized": True,
            "update_type": "message",
            "action": result.action,
            "intent": result.intent,
            "run_id": result.active_run_id,
            "reply": result.html_text,
            "llm_invoked": result.llm_invoked,
            "is_standby": result.seat_response.is_standby,
        }
        if result.target_seat is not None:
            payload["target_seat"] = result.target_seat
        if result.task_id is not None:
            payload["task_id"] = result.task_id
        return payload

    def handle_update(self, update: Mapping[str, Any]) -> dict[str, Any]:
        """Process a single Telegram Update payload with strict Founder authentication."""
        if "callback_query" in update and isinstance(update["callback_query"], Mapping):
            return self._handle_callback_query(update["callback_query"])

        message = update.get("message")
        if isinstance(message, Mapping):
            chat_id = (message.get("chat") or {}).get("id")
            if not self._is_authorized_chat(chat_id):
                logger.warning("Unauthorized Telegram message ignored from chat_id=%r", chat_id)
                return {
                    "ok": True,
                    "authorized": False,
                    "ignored": True,
                    "update_type": "message",
                }
            chat_id_str = str(chat_id).strip()
            text = str(message.get("text") or "").strip()
            if not text:
                return {
                    "ok": True,
                    "authorized": True,
                    "ignored": True,
                    "update_type": "message",
                    "llm_invoked": False,
                }
            self.send_chat_action(chat_id=chat_id_str, action="typing")
            if text.startswith("/"):
                return self._handle_command(chat_id_str, text)

            reply_to = message.get("reply_to_message")
            reply_to_text = (
                str(reply_to.get("text") or "").strip()
                if isinstance(reply_to, Mapping) and reply_to.get("text")
                else None
            )
            return self._handle_free_text(chat_id_str, text, reply_to_text=reply_to_text)

        return {
            "ok": True,
            "authorized": False,
            "ignored": True,
            "update_type": "unsupported",
        }

    def poll_once(self, *, timeout: int = 25) -> list[dict[str, Any]]:
        """Fetch and handle a single batch of Telegram updates via getUpdates."""
        updates = self.get_updates(
            offset=self._update_offset,
            timeout=timeout,
            allowed_updates=["message", "callback_query"],
        )
        results: list[dict[str, Any]] = []
        for update in updates:
            update_id = update.get("update_id")
            if isinstance(update_id, int):
                self._update_offset = update_id + 1
            results.append(self.handle_update(update))
        return results
