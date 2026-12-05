"""Send daily progress reports and milestone/unexpected-result alerts via Gmail SMTP."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path

import markdown

JST = dt.timezone(dt.timedelta(hours=9))
ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_SENDER = "01904002@gmail.com"
DEFAULT_RECIPIENT = "01904002onnu@gmail.com"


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


def send_email(subject: str, md_body: str, sender: str, password: str, recipient: str) -> None:
    msg = MIMEMultipart("alternative")
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = recipient
    msg.attach(MIMEText(md_body, "plain", "utf-8"))
    msg.attach(MIMEText(md_to_html(md_body, subject), "html", "utf-8"))

    with smtplib.SMTP_SSL("smtp.gmail.com", 465, timeout=30) as server:
        server.login(sender, password)
        server.sendmail(sender, [recipient], msg.as_string())


def main() -> int:
    parser = argparse.ArgumentParser(description="Send emergent-body-ai Gmail reports.")
    parser.add_argument("--date", default=dt.datetime.now(JST).date().isoformat())
    args = parser.parse_args()

    sender = os.environ.get("GMAIL_ADDRESS", "").strip() or DEFAULT_SENDER
    password = os.environ.get("GMAIL_APP_PASSWORD", "").strip()
    recipient = os.environ.get("GMAIL_TO", "").strip() or DEFAULT_RECIPIENT

    if not sender or not password:
        print("GMAIL_ADDRESS or GMAIL_APP_PASSWORD is not set; skipping Gmail notification.")
        return 0

    report_path = ROOT_DIR / "reports" / "daily" / f"{args.date}.md"
    if not report_path.exists():
        print(f"No daily report found at {report_path}; skipping.")
        return 0

    report_text = report_path.read_text(encoding="utf-8")
    daily_subject = f"[emergent-body-ai] 日次進捗レポート ({args.date})"
    send_email(daily_subject, report_text, sender, password, recipient)
    print(f"Sent daily report to {recipient}.")

    event_path = ROOT_DIR / "reports" / "daily" / f"{args.date}_event.json"
    if event_path.exists():
        event = json.loads(event_path.read_text(encoding="utf-8"))
        phase_transition = bool(event.get("phase_transition"))
        unexpected = (event.get("unexpected_result") or "").strip()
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
