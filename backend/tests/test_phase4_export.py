"""Phase 4 tests covering plaintext export formatting, download endpoint, SMTP security, and email delivery."""

from __future__ import annotations

import email
import smtplib
import socketserver
import threading
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.export.email_sender import send_transcript_email
from backend.app.export.formatter import (
    format_recording_plaintext,
    sanitize_export_filename,
)
from backend.app.main import create_app

FIXTURES_DIR = Path(__file__).resolve().parent / "fixtures"
PHRASE1_WAV = FIXTURES_DIR / "phrase1_16k.wav"


class _LoopbackSmtpServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, server_address: tuple[str, int]) -> None:
        self.messages: list[bytes] = []
        self.lock = threading.Lock()
        super().__init__(server_address, _LoopbackSmtpHandler)


class _LoopbackSmtpHandler(socketserver.StreamRequestHandler):
    def _send(self, line: str) -> None:
        self.wfile.write((line + "\r\n").encode("ascii"))
        self.wfile.flush()

    def handle(self) -> None:
        self._send("220 127.0.0.1 OpenPlaud Loopback SMTP Ready")
        while True:
            raw_line = self.rfile.readline()
            if not raw_line:
                break
            line = raw_line.decode("utf-8", errors="replace").rstrip("\r\n")
            upper = line.upper()

            if upper.startswith("EHLO"):
                self._send("250-127.0.0.1")
                self._send("250 OK")
            elif upper.startswith("HELO"):
                self._send("250 127.0.0.1")
            elif upper.startswith("MAIL FROM:"):
                self._send("250 OK")
            elif upper.startswith("RCPT TO:"):
                self._send("250 OK")
            elif upper == "RSET":
                self._send("250 OK")
            elif upper == "NOOP":
                self._send("250 OK")
            elif upper == "DATA":
                self._send("354 End data with <CR><LF>.<CR><LF>")
                data_lines: list[bytes] = []
                while True:
                    dline = self.rfile.readline()
                    if not dline:
                        break
                    if dline in (b".\r\n", b".\n"):
                        break
                    if dline.startswith(b".."):
                        dline = dline[1:]
                    data_lines.append(dline)
                srv = self.server
                assert isinstance(srv, _LoopbackSmtpServer)
                with srv.lock:
                    srv.messages.append(b"".join(data_lines))
                self._send("250 OK queued")
            elif upper == "QUIT":
                self._send("221 Bye")
                break
            else:
                self._send("250 OK")


def _import_phrase1_earlybird(client: TestClient, title: str = "Export Test") -> dict[str, Any]:
    with PHRASE1_WAV.open("rb") as fh:
        resp = client.post(
            "/api/recordings/import",
            params={"sync": "true", "engine": "earlybird", "title": title},
            files={"file": ("phrase1_16k.wav", fh, "audio/wav")},
        )
    assert resp.status_code == 200, resp.text
    rec = resp.json()
    assert rec["status"] == "ready"
    assert len(rec["segments"]) >= 1
    return rec


def _assert_no_markdown(text: str) -> None:
    for token in ("**", "###", "```"):
        assert token not in text, f"Unexpected markdown token {token!r} in:\n{text}"


def test_sanitize_filename_and_plaintext_formatter() -> None:
    safe_name = sanitize_export_filename("split_1: Morning/Notes?*<>")
    assert safe_name.endswith(".txt")
    for forbidden in '<>:"/\\|?*':
        assert forbidden not in safe_name
    assert safe_name == "split_1_Morning_Notes.txt"

    assert sanitize_export_filename("") == "openplaud_transcript.txt"
    assert sanitize_export_filename("   ???///   ") == "openplaud_transcript.txt"

    long_title = "VeryLongTitle_" * 12
    truncated = sanitize_export_filename(long_title)
    assert truncated.endswith(".txt")
    stem = truncated[: -len(".txt")]
    assert 0 < len(stem) <= 80

    detail_polished: dict[str, Any] = {
        "title": "Morning Notes",
        "created_at": "2026-12-23T01:00:00Z",
        "total_duration_ms": 65000,
        "raw_text": "uh hello world this is raw",
        "active_text": "Hello world. This is polished.",
        "segments": [
            {
                "id": "seg-1",
                "start_ms": 1200,
                "end_ms": 4500,
                "raw_text": "uh hello world",
            },
            {
                "id": "seg-2",
                "start_ms": 62000,
                "end_ms": 65000,
                "raw_text": "this is raw",
            },
        ],
        "active_revision": {
            "provider": "google_agy",
            "segment_map": {
                "seg-1": "Hello world.",
                "seg-2": "This is polished.",
            },
        },
    }

    polished_plain = format_recording_plaintext(
        detail_polished, version="active", include_timestamps=False
    )
    assert "Title: Morning Notes" in polished_plain
    assert "Date: 2026-12-23T01:00:00Z" in polished_plain
    assert "Duration: 1:05" in polished_plain
    assert "Version: Polished" in polished_plain
    assert "Hello world.\n\nThis is polished." in polished_plain
    assert "[00:01] " not in polished_plain
    _assert_no_markdown(polished_plain)

    polished_ts = format_recording_plaintext(
        detail_polished, version="active", include_timestamps=True
    )
    assert "Version: Polished" in polished_ts
    assert "[00:01] Hello world." in polished_ts
    assert "[01:02] This is polished." in polished_ts
    _assert_no_markdown(polished_ts)

    detail_edited = dict(detail_polished)
    detail_edited["active_revision"] = {
        "provider": "manual",
        "segment_map": {
            "seg-1": "Hello edited world.",
            "seg-2": "Manually updated line.",
        },
    }
    edited_plain = format_recording_plaintext(
        detail_edited, version="active", include_timestamps=False
    )
    assert "Version: Edited" in edited_plain
    assert "Hello edited world." in edited_plain
    assert "Manually updated line." in edited_plain
    _assert_no_markdown(edited_plain)

    raw_plain = format_recording_plaintext(
        detail_edited, version="raw", include_timestamps=False
    )
    assert "Version: Raw" in raw_plain
    assert "uh hello world" in raw_plain
    assert "this is raw" in raw_plain
    assert "Hello edited world." not in raw_plain
    _assert_no_markdown(raw_plain)

    raw_ts = format_recording_plaintext(
        detail_edited, version="raw", include_timestamps=True
    )
    assert "Version: Raw" in raw_ts
    assert "[00:01] uh hello world" in raw_ts
    assert "[01:02] this is raw" in raw_ts
    _assert_no_markdown(raw_ts)

    empty_detail: dict[str, Any] = {
        "title": "Empty",
        "created_at": "2026-12-23T01:00:00Z",
        "total_duration_ms": 0,
        "segments": [],
        "raw_text": "",
        "active_text": "",
        "active_revision": None,
    }
    empty_plain = format_recording_plaintext(empty_detail, version="active")
    assert empty_plain.endswith("(Empty transcript)\n")
    _assert_no_markdown(empty_plain)


def test_export_txt_download_endpoint(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        rec = _import_phrase1_earlybird(client, title="Export Test")
        rec_id = rec["id"]
        orig_raw_seg1 = rec["segments"][0]["raw_text"]
        seg1_id = rec["segments"][0]["id"]
        manual_text = "Manual edited export verification line."

        r_edit = client.post(
            f"/api/recordings/{rec_id}/manual-edit",
            json={"segment_edits": {seg1_id: manual_text}},
        )
        assert r_edit.status_code == 200, r_edit.text

        r_active = client.get(
            f"/api/recordings/{rec_id}/export/txt",
            params={"version": "active"},
            headers={"Origin": "http://localhost:5173"},
        )
        assert r_active.status_code == 200
        assert "text/plain" in r_active.headers.get("content-type", "")
        assert "utf-8" in r_active.headers.get("content-type", "").lower()
        assert (
            r_active.headers.get("content-disposition")
            == 'attachment; filename="Export_Test.txt"'
        )
        expose_header = r_active.headers.get("access-control-expose-headers", "")
        exposed = {h.strip().lower() for h in expose_header.split(",") if h.strip()}
        assert "content-disposition" in exposed, f"Missing Content-Disposition in {expose_header!r}"
        assert manual_text in r_active.text
        assert "Version: Edited" in r_active.text
        _assert_no_markdown(r_active.text)

        r_raw = client.get(
            f"/api/recordings/{rec_id}/export/txt",
            params={"version": "raw"},
        )
        assert r_raw.status_code == 200
        assert "Version: Raw" in r_raw.text
        assert orig_raw_seg1 in r_raw.text
        assert manual_text not in r_raw.text
        _assert_no_markdown(r_raw.text)

        r_ts = client.get(
            f"/api/recordings/{rec_id}/export/txt",
            params={"version": "active", "include_timestamps": "true"},
        )
        assert r_ts.status_code == 200
        start_s = max(0, int(rec["segments"][0]["start_ms"]) // 1000)
        expected_tag = f"[{start_s // 60:02d}:{start_s % 60:02d}] "
        assert expected_tag in r_ts.text
        assert f"{expected_tag}{manual_text}" in r_ts.text
        _assert_no_markdown(r_ts.text)


def test_smtp_settings_never_leak_password(tmp_path: Path, monkeypatch: Any) -> None:
    secret = "super_secret_test_value"
    monkeypatch.setenv("SMTP_PASSWORD", secret)

    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        r_patch = client.patch(
            "/api/settings",
            json={
                "smtp_host": "smtp.example.com",
                "smtp_port": 587,
                "smtp_username": "user@example.com",
                "default_email_to": "dest@example.com",
            },
        )
        assert r_patch.status_code == 200, r_patch.text

        r_get = client.get("/api/settings")
        assert r_get.status_code == 200
        data = r_get.json()
        assert data["smtp_password_configured"] is True
        assert data["smtp_configured"] is True
        assert secret not in r_get.text

        settings_file = tmp_path / "settings.json"
        assert settings_file.is_file()
        disk_text = settings_file.read_text(encoding="utf-8")
        assert secret not in disk_text
        assert "smtp_password" not in disk_text


def test_email_export_unconfigured_returns_400(tmp_path: Path, monkeypatch: Any) -> None:
    monkeypatch.delenv("SMTP_HOST", raising=False)
    monkeypatch.delenv("SMTP_USERNAME", raising=False)
    monkeypatch.delenv("SMTP_PASSWORD", raising=False)
    monkeypatch.delenv("SMTP_FROM_EMAIL", raising=False)

    app = create_app(
        Settings(data_dir=tmp_path, smtp_host=None, smtp_password=None, _env_file=None)
    )
    with TestClient(app) as client:
        rec = _import_phrase1_earlybird(client, title="Unconfigured Email Test")
        rec_id = rec["id"]

        r_unconf = client.post(
            f"/api/recordings/{rec_id}/export/email",
            json={"to_email": "recipient@example.com"},
        )
        assert r_unconf.status_code == 400
        assert "smtp" in r_unconf.json()["detail"].lower()

        # Configure SMTP so header-injection test exercises email address validation.
        r_cfg = client.patch(
            "/api/settings",
            json={
                "smtp_host": "127.0.0.1",
                "smtp_port": 2525,
                "smtp_use_tls": False,
                "smtp_from_email": "sender@example.com",
            },
        )
        assert r_cfg.status_code == 200

        r_bad_addr = client.post(
            f"/api/recordings/{rec_id}/export/email",
            json={"to_email": "bad@example.com\r\nBcc: evil@x.com"},
        )
        assert r_bad_addr.status_code == 400


def test_email_export_real_local_smtp_loopback_server(tmp_path: Path) -> None:
    server = _LoopbackSmtpServer(("127.0.0.1", 0))
    bound_port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        app = create_app(Settings(data_dir=tmp_path, _env_file=None))
        with TestClient(app) as client:
            rec = _import_phrase1_earlybird(client, title="Loopback Test")
            rec_id = rec["id"]

            r_cfg = client.patch(
                "/api/settings",
                json={
                    "smtp_host": "127.0.0.1",
                    "smtp_port": bound_port,
                    "smtp_use_tls": False,
                    "smtp_from_email": "sender@example.com",
                },
            )
            assert r_cfg.status_code == 200, r_cfg.text

            expected_txt = client.get(
                f"/api/recordings/{rec_id}/export/txt",
                params={"version": "active"},
            ).text

            # 1. Plain body without attachment.
            r_send_plain = client.post(
                f"/api/recordings/{rec_id}/export/email",
                json={
                    "to_email": "recipient@example.com",
                    "subject": "OpenPlaud Test Note",
                    "version": "active",
                    "attach_txt": False,
                },
            )
            assert r_send_plain.status_code == 200, r_send_plain.text
            assert r_send_plain.json()["sent"] is True
            assert len(server.messages) == 1

            msg_plain = email.message_from_bytes(server.messages[0])
            assert msg_plain["Subject"] == "OpenPlaud Test Note"
            assert not msg_plain.is_multipart()
            payload_plain = msg_plain.get_payload(decode=True).decode("utf-8")
            assert payload_plain.replace("\r\n", "\n") == expected_txt.replace("\r\n", "\n")

            # 2. Multipart with .txt attachment and zero audio attachments.
            r_send_att = client.post(
                f"/api/recordings/{rec_id}/export/email",
                json={
                    "to_email": "recipient@example.com",
                    "subject": "OpenPlaud Test Note Attached",
                    "version": "active",
                    "attach_txt": True,
                },
            )
            assert r_send_att.status_code == 200, r_send_att.text
            assert r_send_att.json()["sent"] is True
            assert len(server.messages) == 2

            msg_att = email.message_from_bytes(server.messages[1])
            assert msg_att["Subject"] == "OpenPlaud Test Note Attached"
            assert msg_att.is_multipart()

            attachments: list[tuple[str, str, str]] = []
            for part in msg_att.walk():
                content_type = part.get_content_type()
                assert not content_type.startswith("audio/"), f"Unexpected audio part: {content_type}"
                filename = part.get_filename()
                if filename:
                    decoded = part.get_payload(decode=True).decode("utf-8")
                    attachments.append((filename, content_type, decoded))

            assert len(attachments) == 1
            att_name, att_type, att_body = attachments[0]
            assert att_name.endswith(".txt")
            assert att_type == "text/plain"
            assert att_body.replace("\r\n", "\n") == expected_txt.replace("\r\n", "\n")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


def test_email_sender_starttls_and_ssl_paths(monkeypatch: Any) -> None:
    calls: list[tuple[str, Any]] = []

    class _FakeSmtp:
        def __init__(self, host: str, port: int, timeout: float = 30.0) -> None:
            calls.append(("smtp_init", (host, port, timeout)))

        def __enter__(self) -> _FakeSmtp:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def ehlo(self) -> None:
            calls.append(("smtp_ehlo", None))

        def starttls(self, context: Any = None) -> None:
            calls.append(("smtp_starttls", context is not None))

        def login(self, username: str, password: str) -> None:
            calls.append(("smtp_login", (username, password)))

        def send_message(self, msg: Any) -> None:
            calls.append(("smtp_send_message", msg["Subject"]))

    class _FakeSmtpSsl:
        def __init__(
            self,
            host: str,
            port: int,
            timeout: float = 30.0,
            context: Any = None,
        ) -> None:
            calls.append(("ssl_init", (host, port, timeout, context is not None)))

        def __enter__(self) -> _FakeSmtpSsl:
            return self

        def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

        def login(self, username: str, password: str) -> None:
            calls.append(("ssl_login", (username, password)))

        def send_message(self, msg: Any) -> None:
            calls.append(("ssl_send_message", msg["Subject"]))

    monkeypatch.setattr(smtplib, "SMTP", _FakeSmtp)
    monkeypatch.setattr(smtplib, "SMTP_SSL", _FakeSmtpSsl)

    # Port 587 with STARTTLS
    res_tls = send_transcript_email(
        smtp_host="smtp.example.com",
        smtp_port=587,
        smtp_username="user@example.com",
        smtp_password="pw",
        from_email="sender@example.com",
        to_email="dest@example.com",
        subject="STARTTLS Test",
        body_text="Hello TLS\n",
        use_tls=True,
    )
    assert res_tls["sent"] is True
    assert ("smtp_ehlo", None) in calls
    assert ("smtp_starttls", True) in calls
    assert ("smtp_login", ("user@example.com", "pw")) in calls
    assert ("smtp_send_message", "STARTTLS Test") in calls

    calls.clear()

    # Port 465 with SMTP_SSL
    res_ssl = send_transcript_email(
        smtp_host="smtp.example.com",
        smtp_port=465,
        smtp_username="user@example.com",
        smtp_password="pw",
        from_email="sender@example.com",
        to_email="dest@example.com",
        subject="SSL Test",
        body_text="Hello SSL\n",
        use_tls=True,
    )
    assert res_ssl["sent"] is True
    assert ("ssl_init", ("smtp.example.com", 465, 30.0, True)) in calls
    assert ("ssl_login", ("user@example.com", "pw")) in calls
    assert ("ssl_send_message", "SSL Test") in calls
