"""Parse and fetch human directives sent via email replies."""

from __future__ import annotations

import email
import imaplib
import re
from dataclasses import dataclass
from email.header import decode_header
from email.utils import parseaddr
from typing import Sequence

from emergent_body_ai.controller import (
    MAX_NUTRIENTS_CAP,
    MAX_POPULATION_CAP,
    MIN_POPULATION_CAP,
    EnvironmentParameters,
    apply_macro_event,
)


@dataclass(frozen=True)
class EvolutionDirective:
    """Structured environmental/evolutionary directive from user."""

    source: str = "none"
    raw_text: str = ""
    message_id: str | None = None
    event: str | None = None
    strategy: str | None = None
    nutrients_delta: int = 0
    desiccation_delta: float = 0.0
    friction_delta: float = 0.0
    base_temp_delta: float = 0.0
    steps_override: int | None = None
    reset_to_ocean: bool = False
    max_pop_delta: int = 0
    intensify_event: bool = False
    auto_events_enabled: bool | None = None

    def is_empty(self) -> bool:
        return (
            self.event is None
            and self.strategy is None
            and self.nutrients_delta == 0
            and self.desiccation_delta == 0.0
            and self.friction_delta == 0.0
            and self.base_temp_delta == 0.0
            and self.steps_override is None
            and not self.reset_to_ocean
            and self.max_pop_delta == 0
            and not self.intensify_event
            and self.auto_events_enabled is None
        )


def strip_quoted_reply(text: str) -> str:
    """Remove quoted previous email lines so instructions in the footer are not re-parsed."""
    clean_lines: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith(">"):
            continue
        if re.match(r"^On .+ wrote:$", stripped) or re.match(r"^\d{4}年\d{1,2}月\d{1,2}日.+:$", stripped):
            break
        if stripped.startswith("---"):
            break
        clean_lines.append(line)
    return "\n".join(clean_lines).strip()


def parse_directive_text(
    text: str,
    source: str = "email",
    message_id: str | None = None,
) -> EvolutionDirective:
    """Safely parse natural-language or keyword directives from email reply text."""
    body = strip_quoted_reply(text)
    lower = body.lower()

    event: str | None = None
    if "カンブリア" in body or "cambrian" in lower:
        event = "cambrian_explosion"
    elif "スノーボール" in body or "snowball" in lower or "氷河" in body:
        event = "snowball_earth"
    elif "隕石" in body or "meteor" in lower:
        event = "meteor_impact"
    elif "大酸化" in body or "酸素" in body or "oxygen" in lower:
        event = "oxygen_surge"
    elif "気候変動" in body or "氷期" in body or "climate" in lower:
        event = "climate_oscillation"
    elif "干潟" in body or "潮汐" in body or "浅瀬" in body or "tidal" in lower:
        event = "tidal_shallows"
    elif "植物上陸" in body or "陸上繁栄" in body or "bloom" in lower:
        event = "terrestrial_bloom"
    elif "イベント解除" in body or "通常" in body or "event=none" in lower:
        event = "none"

    strategy: str | None = None
    if "固定" in body or "strategy=fixed" in lower:
        strategy = "fixed"
    elif "ランダム" in body or "strategy=random" in lower:
        strategy = "random"
    elif "適応" in body or "自動" in body or "strategy=adaptive" in lower:
        strategy = "adaptive"

    auto_events_enabled: bool | None = None
    if "自動停止" in body or "イベント停止" in body or "auto_events=off" in lower or "stop auto" in lower:
        auto_events_enabled = False
        # Avoid accidentally flipping strategy to adaptive when user says "自動停止"
        if strategy == "adaptive" and "適応" not in body and "strategy=adaptive" not in lower:
            strategy = None
    elif "自動再開" in body or "auto_events=on" in lower:
        auto_events_enabled = True

    nutrients_delta = 0
    if re.search(r"(?:栄養|餌|エサ|えさ).{0,6}(?:増|多)", body) or "more food" in lower:
        nutrients_delta += 4
    elif re.search(r"(?:栄養|餌|エサ|えさ).{0,6}(?:減|少)", body) or "less food" in lower:
        nutrients_delta -= 3

    desiccation_delta = 0.0
    friction_delta = 0.0
    if re.search(r"乾燥.{0,4}強", body) or "陸上" in body or "drier" in lower:
        desiccation_delta += 0.002
        friction_delta += 0.15
    elif re.search(r"乾燥.{0,4}弱", body) or "海洋" in body or "wetter" in lower:
        desiccation_delta -= 0.002
        friction_delta -= 0.15

    base_temp_delta = 0.0
    if "寒冷" in body or "colder" in lower:
        base_temp_delta -= 0.15
    elif "温暖" in body or "warmer" in lower:
        base_temp_delta += 0.15

    steps_override: int | None = None
    m_steps = re.search(r"(?:steps|ステップ)\s*[=＝:]\s*(\d+)", body, re.IGNORECASE)
    if m_steps:
        steps_override = min(500, max(20, int(m_steps.group(1))))

    reset_to_ocean = "海洋時代" in body or "海に戻" in body or "reset_ocean" in lower
    intensify_event = any(k in body for k in ("さらに変化", "次段階", "強化", "段階")) or "intensify" in lower

    max_pop_delta = 0
    if re.search(r"個体数.{0,4}(?:増|多)", body):
        max_pop_delta += 10
    elif re.search(r"個体数.{0,4}(?:減|少)", body):
        max_pop_delta -= 10

    return EvolutionDirective(
        source=source,
        raw_text=body[:500],
        message_id=message_id,
        event=event,
        strategy=strategy,
        nutrients_delta=nutrients_delta,
        desiccation_delta=desiccation_delta,
        friction_delta=friction_delta,
        base_temp_delta=base_temp_delta,
        steps_override=steps_override,
        reset_to_ocean=reset_to_ocean,
        max_pop_delta=max_pop_delta,
        intensify_event=intensify_event,
        auto_events_enabled=auto_events_enabled,
    )


def apply_directive_to_params(
    params: EnvironmentParameters,
    directive: EvolutionDirective,
) -> EnvironmentParameters:
    """Apply parsed user directive onto current EnvironmentParameters."""
    updated = params
    if directive.reset_to_ocean:
        updated = EnvironmentParameters(
            base_temp=0.5,
            temp_gradient_x=updated.temp_gradient_x,
            max_nutrients=updated.max_nutrients,
            nutrient_energy=updated.nutrient_energy,
            viscosity=0.85,
            ground_friction=0.0,
            gravity=0.0,
            desiccation_hazard=0.0,
            active_event=updated.active_event,
            event_stage=updated.event_stage,
            mutation_rate_boost=updated.mutation_rate_boost,
            metabolic_efficiency_scale=updated.metabolic_efficiency_scale,
            environment_volatility=updated.environment_volatility,
            obstacle_count=updated.obstacle_count,
            max_population=updated.max_population,
            arena_width=updated.arena_width,
            arena_height=updated.arena_height,
        )
    if directive.event is not None:
        if directive.event == updated.active_event and directive.event != "none":
            updated = apply_macro_event(updated, directive.event, stage=min(3, updated.event_stage + 1))
        else:
            updated = apply_macro_event(updated, directive.event, stage=1)
    elif directive.intensify_event and updated.active_event != "none":
        updated = apply_macro_event(updated, updated.active_event, stage=min(3, updated.event_stage + 1))

    return EnvironmentParameters(
        base_temp=min(0.85, max(0.15, round(updated.base_temp + directive.base_temp_delta, 4))),
        temp_gradient_x=updated.temp_gradient_x,
        max_nutrients=min(MAX_NUTRIENTS_CAP, max(12, updated.max_nutrients + directive.nutrients_delta)),
        nutrient_energy=updated.nutrient_energy,
        viscosity=updated.viscosity,
        ground_friction=min(0.85, max(0.0, round(updated.ground_friction + directive.friction_delta, 4))),
        gravity=updated.gravity,
        desiccation_hazard=min(0.008, max(0.0, round(updated.desiccation_hazard + directive.desiccation_delta, 5))),
        active_event=updated.active_event,
        event_stage=updated.event_stage,
        mutation_rate_boost=updated.mutation_rate_boost,
        metabolic_efficiency_scale=updated.metabolic_efficiency_scale,
        environment_volatility=updated.environment_volatility,
        obstacle_count=updated.obstacle_count,
        max_population=min(MAX_POPULATION_CAP, max(MIN_POPULATION_CAP, updated.max_population + directive.max_pop_delta)),
        arena_width=updated.arena_width,
        arena_height=updated.arena_height,
    )


def _decode_mime_header(value: str | None) -> str:
    if not value:
        return ""
    parts = decode_header(value)
    decoded: list[str] = []
    for chunk, enc in parts:
        if isinstance(chunk, bytes):
            decoded.append(chunk.decode(enc or "utf-8", errors="replace"))
        else:
            decoded.append(str(chunk))
    return "".join(decoded)


def _extract_plain_text(msg: email.message.Message) -> str:
    if msg.is_multipart():
        for part in msg.walk():
            if part.get_content_type() == "text/plain" and "attachment" not in str(part.get("Content-Disposition", "")):
                payload = part.get_payload(decode=True)
                if payload is not None:
                    charset = part.get_content_charset() or "utf-8"
                    return payload.decode(charset, errors="replace")
        return ""
    payload = msg.get_payload(decode=True)
    if payload is None:
        return ""
    charset = msg.get_content_charset() or "utf-8"
    return payload.decode(charset, errors="replace")


def fetch_latest_reply_directive(
    gmail_address: str,
    app_password: str,
    allowed_senders: Sequence[str],
    processed_message_ids: Sequence[str],
) -> EvolutionDirective | None:
    """Check Gmail IMAP inbox for the latest authorized reply to [emergent-body-ai]."""
    if not gmail_address or not app_password:
        return None
    allowed = {addr.strip().lower() for addr in allowed_senders if addr.strip()}
    seen_ids = set(processed_message_ids)

    try:
        with imaplib.IMAP4_SSL("imap.gmail.com", 993, timeout=20) as imap:
            imap.login(gmail_address, app_password)
            imap.select("INBOX")
            status, data = imap.search(None, '(SUBJECT "emergent-body-ai")')
            if status != "OK" or not data or not data[0]:
                return None
            msg_nums = data[0].split()[-10:]
            for num in reversed(msg_nums):
                res, msg_data = imap.fetch(num, "(RFC822)")
                if res != "OK" or not msg_data or not isinstance(msg_data[0], tuple):
                    continue
                msg = email.message_from_bytes(msg_data[0][1])
                msg_id = (msg.get("Message-ID") or "").strip()
                if msg_id and msg_id in seen_ids:
                    continue
                _, from_addr = parseaddr(msg.get("From", ""))
                if from_addr.lower() not in allowed:
                    continue
                subject = _decode_mime_header(msg.get("Subject"))
                in_reply_to = (msg.get("In-Reply-To") or "").strip()
                # Treat Re:/In-Reply-To replies or explicit directive subjects as user instructions
                if (
                    "re:" not in subject.lower()
                    and "re：" not in subject.lower()
                    and "指示" not in subject
                    and not in_reply_to
                ):
                    continue
                body = _extract_plain_text(msg)
                directive = parse_directive_text(body, source="email", message_id=msg_id or None)
                if not directive.is_empty():
                    print(f"[mail_directive] Parsed email directive: event={directive.event}, nutrients_delta={directive.nutrients_delta}")
                    return directive
    except Exception as exc:  # noqa: BLE001
        print(f"[mail_directive] IMAP check failed: {type(exc).__name__}")
        return None
    return None
