"""Live multimodal check (P2, MISSION.md test strategy).

The offline suite proves the investigator wiring with stub models; this
module proves the real strata endpoint accepts the exact content format
the Investigator produces: a text block plus base64 JPEG image blocks
built from the stored snapshot fixture. Gated on CAMERA_HOST (MISSION.md:
"-m live ... never runs in CI"), like the other hardware-facing checks.

The full chain (CGI alarm -> capture -> rules -> real agent -> bounded
conclusion) is exercised by docs/probes/2026-12-19/p2_live_gate.sh, not
here — this file keeps the model-endpoint contract check narrow.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage

pytestmark = pytest.mark.live

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIXTURE_JPEG = PROJECT_ROOT / "tests" / "fixtures" / "snapshot_1.jpeg"

# .env is this PoC's configuration source of truth (the same file the
# CLIs load). override=False so an explicit shell export still wins; we
# only need CAMERA_HOST plus the model defaults/overrides to be present.
load_dotenv(PROJECT_ROOT / ".env", override=False)

requires_camera = pytest.mark.skipif(
    not os.environ.get("CAMERA_HOST"),
    reason="live hardware gate (MISSION.md): CAMERA_HOST not set",
)


@requires_camera
def test_live_strata_endpoint_responds():
    """The configured model endpoint answers a trivial text ping."""
    from netops_iot_alarmserver_agent.agent import make_model
    from netops_iot_alarmserver_agent.config import load_config

    cfg = load_config()
    model = make_model(cfg)
    result = model.invoke([HumanMessage(content="Reply with exactly one word: OK")])
    text = str(result.content).strip()
    assert text, "model endpoint returned an empty response"


@requires_camera
def test_live_multimodal_stored_snapshot_accepted():
    """The stored snapshot fixture rides the Investigator's exact content
    format (text block + image block) and the endpoint accepts it."""
    from netops_iot_alarmserver_agent.agent import _image_block, make_model
    from netops_iot_alarmserver_agent.config import load_config

    assert FIXTURE_JPEG.is_file(), f"missing stored snapshot fixture: {FIXTURE_JPEG}"
    cfg = load_config()
    model = make_model(cfg)
    content: list[str | dict] = [
        {"type": "text", "text": "One sentence: what do you see in this image?"},
        _image_block(FIXTURE_JPEG),
    ]
    result = model.invoke([HumanMessage(content=content)])
    text = str(result.content).strip()
    assert text, "multimodal call returned an empty response"