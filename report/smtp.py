"""Send via Gmail SMTP (SSL 465). Credentials come only from environment variables
(GMAIL_USER, GMAIL_APP_PASSWORD) — never from files in the repo."""
from __future__ import annotations

import os
import smtplib
import ssl
from email.message import EmailMessage


def send(cfg: dict, subject: str, text: str, html: str) -> None:
    ec = cfg["email"]
    user = os.environ.get(ec["user_env"])
    pwd = os.environ.get(ec["password_env"])
    to = os.environ.get("EMAIL_TO") or ec.get("to") or user
    if not user or not pwd:
        raise RuntimeError(f"missing env {ec['user_env']} / {ec['password_env']}")
    msg = EmailMessage()
    msg["Subject"], msg["From"], msg["To"] = subject, user, to
    msg.set_content(text)
    msg.add_alternative(html, subtype="html")
    _deliver(ec, user, pwd, msg)


class SendFailed(RuntimeError):
    pass


def _deliver(ec, user, pwd, msg, attempts=4, sleep=None):
    """Gmail sometimes drops the connection (Dec 30 2026: the 5 PM email was lost twice to
    SMTPServerDisconnected). Retry with backoff, alternating SSL 465 and STARTTLS 587, and say which phase failed
    (connect / login / send) so the log shows the cause without any email content."""
    import time
    sleep = sleep or time.sleep
    routes = [(ec["smtp_host"], int(ec["smtp_port"]), True), (ec["smtp_host"], 587, False)]
    errs = []
    for i in range(attempts):
        host, port, use_ssl = routes[i % len(routes)]
        phase = "connect"
        try:
            ctx = ssl.create_default_context()
            if use_ssl:
                s = smtplib.SMTP_SSL(host, port, context=ctx, timeout=60)
            else:
                s = smtplib.SMTP(host, port, timeout=60)
                s.ehlo()
                s.starttls(context=ctx)
                s.ehlo()
            with s:
                phase = "login"
                s.login(user, pwd)
                phase = "send"
                s.send_message(msg)
            return port
        except smtplib.SMTPAuthenticationError as e:
            raise SendFailed(f"login refused on port {port} (code {e.smtp_code}): check GMAIL_APP_PASSWORD") from e
        except (smtplib.SMTPException, OSError) as e:
            errs.append(f"{type(e).__name__} at {phase} on {port}")
            if i < attempts - 1:
                sleep(min(60, 5 * 2 ** i))
    raise SendFailed("email not sent after %d tries: %s" % (attempts, "; ".join(errs)))
