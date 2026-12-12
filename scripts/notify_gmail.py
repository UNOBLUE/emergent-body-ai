"""Send daily progress reports and milestone/unexpected-result alerts via Gmail SMTP."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import smtplib
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import markdown

JST = dt.timezone(dt.timedelta(hours=9))
ROOT_DIR = Path(__file__).resolve().parent.parent


def md_to_html(md_text: str, title: str) -> str:
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code"])
    return (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>{title}</title>"
        "<style>"
        "body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;"
        "line-height:1.6;color:#222;max-width:760px;margin:24px auto;padding:0 16px;}"
        "h1,h2,h3{color:#1a365d;} code{background:#f4f4f6;padding:2px 5px;border-radius:4px;}"
        "pre{background:#f4f4f6;padding:12px;border-radius:6px;overflow-x:auto;}"
        "</style></head><body>"
        f"{body}</body></html>"
    )


def send_email(
    subject: str,
    md_body: str,
    sender: str,
    password: str,
    recipient: str,
    inline_images: dict[str, Path] | None = None,
) -> None:
    root = MIMEMultipart("related")
    root["Subject"] = subject
    root["From"] = sender
    root["To"] = recipient

    alt = MIMEMultipart("alternative")
    alt.attach(MIMEText(md_body, "plain", "utf-8"))

    html_content = md_to_html(md_body, subject)
    if inline_images:
        img_blocks = "".join(
            f'<div style="margin:16px 0;"><img src="cid:{cid}" alt="{cid}" style="max-width:100%;border:1px solid #cbd5e1;border-radius:6px;"/></div>'
            for cid, p in inline_images.items()
            if p.exists()
        )
        html_content = html_content.replace("</body></html>", f"{img_blocks}</body></html>")

    alt.attach(MIMEText(html_content, "html", "utf-8"))
    root.attach(alt)

    if inline_images:
        for cid, img_path in inline_images.items():
            if not img_path.exists():
                continue
            img = MIMEImage(img_path.read_bytes())
            img.add_header("Content-ID", f"<{cid}>")
            img.add_header("Content-Disposition", "inline", filename=img_path.name)
            root.attach(img)

    msg = root

    # Prefer STARTTLS on port 587 (more reliable on cloud runners), fallback to SSL 465
    last_exc: Exception | None = None
    for mode in ("starttls_587", "ssl_465"):
        try:
            if mode == "starttls_587":
                with smtplib.SMTP("smtp.gmail.com", 587, timeout=30) as server:
                    server.ehlo()
                    server.starttls()
                    server.ehlo()
                    server.login(sender, password)
                    server.sendmail(sender, [recipient], msg.as_string())
                return
            else:
                with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
                    server.login(sender, password)
                    server.sendmail(sender, [recipient], msg.as_string())
                return
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
    if last_exc is not None:
        raise last_exc


def main() -> int:
    parser = argparse.ArgumentParser(description="Send emergent-body-ai Gmail reports.")
    parser.add_argument("--date", default=dt.datetime.now(JST).date().isoformat())
    parser.add_argument("--force", action="store_true", help="Send even if already sent today.")
    args = parser.parse_args()

    sender = os.environ.get("GMAIL_ADDRESS", "").strip()
    password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.environ.get("GMAIL_TO", "").strip() or sender

    if not sender or not password or not recipient:
        print("GMAIL_ADDRESS, GMAIL_APP_PASSWORD, or GMAIL_TO is not set; skipping Gmail notification.")
        return 0

    report_path = ROOT_DIR / "reports" / "daily" / f"{args.date}.md"
    if not report_path.exists():
        print(f"No daily report found at {report_path}; skipping.")
        return 0

    event_path = ROOT_DIR / "reports" / "daily" / f"{args.date}_event.json"
    event = json.loads(event_path.read_text(encoding="utf-8")) if event_path.exists() else {}
    if event.get("skipped_by_throttle") and not args.force:
        print("Cycle was skipped by closed-loop throttle; skipping email.")
        return 0

    report_text = report_path.read_text(encoding="utf-8")
    cycle_state_path = ROOT_DIR / "reports" / "cycle_state.json"
    cycle_state = (
        json.loads(cycle_state_path.read_text(encoding="utf-8"))
        if cycle_state_path.exists()
        else {}
    )
    already_sent_today = cycle_state.get("last_daily_email_date") == args.date

    phase_transition = bool(event.get("phase_transition"))
    unexpected = (event.get("unexpected_result") or "").strip()

    if args.force or not already_sent_today:
        daily_subject = f"[emergent-body-ai] 日次進捗レポート ({args.date})"
        send_email(daily_subject, report_text, sender, password, recipient)
        print(f"Sent daily report to {recipient}.")
        cycle_state["last_daily_email_date"] = args.date
        cycle_state_path.parent.mkdir(parents=True, exist_ok=True)
        cycle_state_path.write_text(
            json.dumps(cycle_state, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    if phase_transition or unexpected:
        tags = []
        if phase_transition:
            tags.append("Phase移行")
        if unexpected:
            tags.append("予想外の結果")
        alert_subject = f"[emergent-body-ai] 【重要】{'・'.join(tags)} ({args.date})"
        alert_body = (
            f"# 重要イベント通知 ({args.date})\n\n"
            f"- **Phase移行**: `{phase_transition}`\n"
            f"- **予想外の結果**: {unexpected or 'なし'}\n\n"
            "---\n\n"
            f"{report_text}"
        )
        send_email(alert_subject, alert_body, sender, password, recipient)
        print(f"Sent highlight alert ({', '.join(tags)}) to {recipient}.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
