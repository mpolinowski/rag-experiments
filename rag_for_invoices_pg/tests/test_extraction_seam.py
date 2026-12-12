"""The model seam: exactly what we send to Ollama, and what we trust back.

``generate`` is the only network call in the whole extraction path. If the
payload shape drifts, GLM-OCR silently degrades to prose — so the request
contract (model, prompt, base64 images, temperature 0, no streaming) is pinned
here against a fake ``requests.post``, and the lenient entry point is pinned
against a fake ``generate``.
"""

import base64
from pathlib import Path

import pytest

import rag_for_invoices
from rag_for_invoices import prompts
from rag_for_invoices.ingestion import invoice_html
from rag_for_invoices.ingestion.invoice_html import generate
from rag_for_invoices.ingestion.invoice_json import (
    Invoice,
    Party,
    LineItem,
    extraction_prompt,
    extract_invoice_lenient,
)

INBOX = Path(rag_for_invoices.__file__).resolve().parent / "inbox"


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self._body = body

    def raise_for_status(self) -> None:  # happy path only here
        pass

    def json(self) -> dict:
        return self._body


def _capture_post(monkeypatch, body: dict) -> list[tuple[str, dict]]:
    calls: list[tuple[str, dict]] = []

    def fake_post(url: str, *args, **kwargs):
        calls.append((url, kwargs))
        return _FakeResponse(body)

    monkeypatch.setattr(invoice_html.requests, "post", fake_post)
    # Explicit env so the contract test never depends on the project .env.
    monkeypatch.setenv("OCR_MODEL", "glm-ocr:latest")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test:11434")
    return calls


def test_seam_posts_canonical_generate_payload(monkeypatch):
    calls = _capture_post(monkeypatch, {"response": "model-said-hello", "done": True})

    result = generate("Text Recognition:", "aW1hZ2U=")

    assert result == "model-said-hello"
    assert len(calls) == 1
    url, kwargs = calls[0]
    assert url == "http://ollama.test:11434/api/generate"
    # Exact shape: GLM-OCR is prompt-limited, an extra or missing key degrades it.
    assert kwargs == {
        "json": {
            "model": "glm-ocr:latest",
            "prompt": "Text Recognition:",
            "images": ["aW1hZ2U="],
            "stream": False,
            "options": {"temperature": 0},
        },
        "timeout": 300,
    }


def test_seam_strips_trailing_slash_from_base_url(monkeypatch):
    calls = _capture_post(monkeypatch, {"response": "ok"})
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test:11434/")

    generate("Text Recognition:", "YWJj")

    assert calls[0][0] == "http://ollama.test:11434/api/generate"


def test_seam_returns_only_the_response_text_field(monkeypatch):
    """Ollama's envelope carries more fields — we want the model's text only."""
    _capture_post(
        monkeypatch,
        {"response": "the useful part", "model": "glm-ocr:latest", "done": True},
    )

    assert generate("Text Recognition:", "YWJj") == "the useful part"


def test_seam_uses_resolved_config_values(monkeypatch):
    calls = _capture_post(monkeypatch, {"response": "ok"})
    monkeypatch.setenv("OCR_MODEL", "some-other-ocr:latest")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://10.0.0.5:11434")

    generate("Text Recognition:", "YWJj")

    assert calls[0][1]["json"]["model"] == "some-other-ocr:latest"
    assert calls[0][0].startswith("http://10.0.0.5:11434")


def test_extraction_prompt_is_fixed_instruction_plus_schema_skeleton(monkeypatch):
    """The prompt and the validation shape can never drift apart: the
    skeleton is generated from the same models the payload is validated
    against. The instruction line resolves through prompts (env > fallback);
    here we pin the fallback text so the contract never depends on .env."""
    monkeypatch.delenv("PROMPT_EXTRACTION_JSON", raising=False)
    prompt = extraction_prompt()

    assert prompt.startswith(prompts.EXTRACTION_JSON_FALLBACK + "\n")

    # Every field of every schema model must appear in the skeleton the
    # model is told to fill in.
    for model in (Invoice, Party, LineItem):
        for field_name in model.model_fields:
            assert f'"{field_name}":' in prompt, f"skeleton missing {model.__name__}.{field_name}"


def test_extraction_prompt_is_deterministic():
    # A drifting prompt changes the model's behavior; the skeleton is
    # derived, so repeated renders must be byte-identical.
    assert extraction_prompt() == extraction_prompt()


def test_lenient_extract_sends_fixed_prompt_and_file_bytes(monkeypatch):
    image = INBOX / "invoice1.jpg"
    sent = []

    def fake_generate(prompt: str, image_base64: str) -> str:
        sent.append((prompt, image_base64))
        return '{"invoice_number": "X"}'

    monkeypatch.setattr("rag_for_invoices.ingestion.invoice_json.generate", fake_generate)
    monkeypatch.setattr(invoice_html, "generate", fake_generate)

    payload, failed = extract_invoice_lenient(image)

    assert len(sent) == 1
    prompt, image_base64 = sent[0]
    assert prompt == extraction_prompt()
    expected_b64 = base64.b64encode(image.read_bytes()).decode("utf-8")
    assert image_base64 == expected_b64
    # line_items missing entirely: the lenient gate reports it, never raises,
    # and marks the field in place instead of dropping it
    assert failed == ["line_items"]
    assert payload["invoice_number"] == "X"
    assert payload["line_items"] == "ERROR"


def test_lenient_extract_missing_file_raises_filenotfound(tmp_path, monkeypatch):
    monkeypatch.setattr("rag_for_invoices.ingestion.invoice_json.generate", lambda p, b: "")
    monkeypatch.setattr(invoice_html, "generate", lambda p, b: "")

    with pytest.raises(FileNotFoundError):
        extract_invoice_lenient(tmp_path / "never-existed.jpg")
