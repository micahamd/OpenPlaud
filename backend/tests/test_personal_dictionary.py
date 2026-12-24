"""Unit and API tests for personal dictionary parsing, prompt injection, and persistence."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app.config import Settings
from backend.app.main import create_app
from backend.app.refinement.base import SegmentInput
from backend.app.refinement.prompts import (
    PERSONAL_DICTIONARY_MAX_TERM_LENGTH,
    PERSONAL_DICTIONARY_MAX_TERMS,
    build_cleanup_prompt,
    parse_personal_dictionary,
    serialize_personal_dictionary,
)


def test_parse_personal_dictionary_normalizes_and_deduplicates() -> None:
    raw = (
        "OpenPlaud, CoreML\r\n"
        "openplaud\n"
        "  Silero\x00VAD  ,\n"
        "\x07\x1f, ,\r\n"
        "coreml\n"
        + ("a" * (PERSONAL_DICTIONARY_MAX_TERM_LENGTH + 1))
        + "\n"
        + ("b" * PERSONAL_DICTIONARY_MAX_TERM_LENGTH)
        + "\n"
        "Dr. O'Connor"
    )
    parsed = parse_personal_dictionary(raw)
    assert parsed == [
        "OpenPlaud",
        "CoreML",
        "SileroVAD",
        "b" * PERSONAL_DICTIONARY_MAX_TERM_LENGTH,
        "Dr. O'Connor",
    ]
    assert serialize_personal_dictionary(raw) == "\n".join(parsed)
    assert parse_personal_dictionary(None) == []
    assert parse_personal_dictionary("") == []
    assert serialize_personal_dictionary(None) == ""


def test_parse_personal_dictionary_caps_at_max_terms() -> None:
    raw = "\n".join(f"Term{i}" for i in range(PERSONAL_DICTIONARY_MAX_TERMS + 25))
    parsed = parse_personal_dictionary(raw)
    assert len(parsed) == PERSONAL_DICTIONARY_MAX_TERMS
    assert parsed[0] == "Term0"
    assert parsed[-1] == f"Term{PERSONAL_DICTIONARY_MAX_TERMS - 1}"


def test_build_cleanup_prompt_with_and_without_personal_dictionary() -> None:
    segments = [SegmentInput(id="s1", text="we tested open plaud with core ml")]

    prompt_empty = build_cleanup_prompt(segments)
    assert "PERSONAL DICTIONARY" not in prompt_empty

    prompt_none = build_cleanup_prompt(segments, personal_dictionary=[])
    assert "PERSONAL DICTIONARY" not in prompt_none

    prompt_with_terms = build_cleanup_prompt(
        segments,
        personal_dictionary=["OpenPlaud", "CoreML"],
    )
    dict_idx = prompt_with_terms.index("PERSONAL DICTIONARY")
    seg_idx = prompt_with_terms.index("INPUT SEGMENTS:")
    assert dict_idx < seg_idx
    assert "- OpenPlaud" in prompt_with_terms
    assert "- CoreML" in prompt_with_terms


def test_personal_dictionary_settings_api_persistence(tmp_path: Path) -> None:
    app = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app) as client:
        r_get = client.get("/api/settings")
        assert r_get.status_code == 200, r_get.text
        assert r_get.json()["personal_dictionary"] == ""

        r_patch = client.patch(
            "/api/settings",
            json={"personal_dictionary": "OpenPlaud, CoreML\r\nopenplaud\nSpeechAnalyzer"},
        )
        assert r_patch.status_code == 200, r_patch.text
        expected = "OpenPlaud\nCoreML\nSpeechAnalyzer"
        assert r_patch.json()["personal_dictionary"] == expected

    # Reload from the same isolated tmp_path to verify disk persistence.
    app_reloaded = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app_reloaded) as client:
        r_after = client.get("/api/settings")
        assert r_after.status_code == 200, r_after.text
        assert r_after.json()["personal_dictionary"] == expected

        r_clear = client.patch("/api/settings", json={"personal_dictionary": ""})
        assert r_clear.status_code == 200, r_clear.text
        assert r_clear.json()["personal_dictionary"] == ""

    app_cleared = create_app(Settings(data_dir=tmp_path, _env_file=None))
    with TestClient(app_cleared) as client:
        r_final = client.get("/api/settings")
        assert r_final.status_code == 200, r_final.text
        assert r_final.json()["personal_dictionary"] == ""
