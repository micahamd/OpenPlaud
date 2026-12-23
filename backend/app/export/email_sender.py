"""Stdlib-only SMTP email sender for OpenPlaud plaintext exports."""

from __future__ import annotations

import re
import smtplib
import ssl
from email.message import EmailMessage
from typing import Any

_DOMAIN_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")


def validate_email_address(addr: str) -> str:
    """Validate a single email address and reject header injection characters."""
    if not isinstance(addr, str):
        raise ValueError("Email address must be a string.")
    if "\r" in addr or "\n" in addr:
        raise ValueError("Email address must not contain newline characters.")
    cleaned = addr.strip()
    if not cleaned:
        raise ValueError("Email address is required.")
    if any(ch.isspace() for ch in cleaned):
        raise ValueError("Email address must not contain whitespace.")
    if "," in cleaned or ";" in cleaned:
        raise ValueError("Only a single email address is allowed.")
    if cleaned.count("@") != 1:
        raise ValueError(f"Invalid email address: {cleaned!r}")

    local, domain = cleaned.split("@", 1)
    if not local or not domain:
        raise ValueError(f"Invalid email address: {cleaned!r}")

    if domain.lower() != "localhost":
        if "." not in domain:
            raise ValueError(f"Invalid email domain: {domain!r}")
        labels = domain.split(".")
        if any(not _DOMAIN_LABEL_RE.match(label) for label in labels):
            raise ValueError(f"Invalid email domain: {domain!r}")

    return cleaned


def send_transcript_email(
    *,
    smtp_host: str,
    smtp_port: int,
    smtp_username: str | None,
    smtp_password: str | None,
    from_email: str,
    to_email: str,
    subject: str,
    body_text: str,
    use_tls: bool = True,
    attachment_filename: str | None = None,
    timeout_s: float = 30.0,
) -> dict[str, Any]:
    """Send a plaintext transcript email via SMTP using Python stdlib only."""
    if not isinstance(smtp_host, str) or not smtp_host.strip():
        raise ValueError("SMTP host is required.")
    if "\r" in smtp_host or "\n" in smtp_host:
        raise ValueError("SMTP host must not contain newline characters.")
    clean_host = smtp_host.strip()

    if not isinstance(subject, str):
        raise ValueError("Email subject must be a string.")
    if "\r" in subject or "\n" in subject:
        raise ValueError("Email subject must not contain newline characters.")
    clean_subject = subject.strip() or "OpenPlaud Transcript"

    if attachment_filename is not None and (
        "\r" in attachment_filename or "\n" in attachment_filename
    ):
        raise ValueError("Attachment filename must not contain newline characters.")

    clean_from = validate_email_address(from_email)
    clean_to = validate_email_address(to_email)

    body_bytes = body_text.encode("utf-8")

    msg = EmailMessage()
    msg["From"] = clean_from
    msg["To"] = clean_to
    msg["Subject"] = clean_subject
    msg.set_content(body_text, subtype="plain", charset="utf-8")

    if attachment_filename:
        msg.add_attachment(
            body_bytes,
            maintype="text",
            subtype="plain",
            filename=attachment_filename,
        )

    if smtp_port == 465 and use_tls:
        context = ssl.create_default_context()
        with smtplib.SMTP_SSL(
            clean_host,
            smtp_port,
            timeout=timeout_s,
            context=context,
        ) as server:
            if smtp_username and smtp_password:
                server.login(smtp_username, smtp_password)
            server.send_message(msg)
    else:
        with smtplib.SMTP(clean_host, smtp_port, timeout=timeout_s) as server:
            server.ehlo()
            if use_tls:
                context = ssl.create_default_context()
                server.starttls(context=context)
                server.ehlo()
            if smtp_username and smtp_password:
                server.login(smtp_username, smtp_password)
            server.send_message(msg)

    return {
        "sent": True,
        "to_email": clean_to,
        "subject": clean_subject,
        "bytes_sent": len(body_bytes),
        "attached_filename": attachment_filename,
    }
