"""Deterministic alarm decoding — the contract lives in code, not in a doc.

Ground-truth rules (probes, MISSION.md):
- `triggers` and `object` are bitmasks: decode bitwise, never via the
  vendor doc's compound rows — the "Area6 & Audio = 567" row is a typo
  (512 + 64 = 576).
- Unknown bits are preserved and reported, never silently dropped.
- Malformed payloads raise ParseError; callers record them, they never
  vanish (fail closed).
"""

from __future__ import annotations

import json
from functools import reduce
from typing import Any, Iterable

from pydantic import BaseModel, Field, ValidationError, field_validator

# --- trigger bitmask (bit value -> flag name) ------------------------------
TRIGGER_FLAGS: dict[int, str] = {
    1: "area1",
    2: "area2",
    4: "area3",
    8: "area4",
    256: "area5",
    512: "area6",
    1024: "area7",
    2048: "area8",
    16: "pir",
    32: "input",
    64: "audio",
    128: "manual",
}
_TRIGGER_BITS = sorted(TRIGGER_FLAGS)
_FLAG_TO_TRIGGER_BIT = {name: bit for bit, name in TRIGGER_FLAGS.items()}
KNOWN_TRIGGER_MASK = reduce(lambda a, b: a | b, TRIGGER_FLAGS)

# --- object bitmask ---------------------------------------------------------
OBJECT_FLAGS: dict[int, str] = {1: "person", 2: "vehicle", 4: "animal"}
_OBJECT_BITS = sorted(OBJECT_FLAGS)
_FLAG_TO_OBJECT_BIT = {name: bit for bit, name in OBJECT_FLAGS.items()}
KNOWN_OBJECT_MASK = reduce(lambda a, b: a | b, OBJECT_FLAGS)

# YOLO output classes observed on the wire; "none" pads unused slots.
OBJECT_CLASSES = frozenset({"person", "vehicle", "animal", "none"})


class ParseError(ValueError):
    """A message could not be decoded. Recorded, never dropped."""


class DecodedFlags(BaseModel):
    flags: list[str] = []
    unknown_bits: int = 0


class DetectedObject(BaseModel):
    """One slot of the camera's 8-slot object detection array."""

    object_class: str = Field(alias="class")
    confidence: float
    x: int
    y: int
    w: int
    h: int


class AlarmEvent(BaseModel):
    """One normalized message from the camera's status feed."""

    kind: str
    camera_id: str
    topic: str
    suffix: str
    ts_recv: float
    ts_published: float | None = None
    raw_val: str | None = None
    payload: dict[str, Any] | None = None
    decoded: dict[str, Any] | None = None
    content_hash: str
    snapshot_path: str | None = None

    @field_validator("kind")
    @classmethod
    def _kind_non_empty(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("kind must be non-empty")
        return value

    @field_validator("ts_recv")
    @classmethod
    def _ts_recv_sane(cls, value: float) -> float:
        if not value > 0:
            raise ValueError("ts_recv must be a positive timestamp")
        return value


# --- bitmask decoding -------------------------------------------------------


def decode_triggers(value: int) -> DecodedFlags:
    if value < 0:
        raise ParseError(f"negative triggers value not allowed: {value}")
    flags = [TRIGGER_FLAGS[bit] for bit in _TRIGGER_BITS if value & bit]
    return DecodedFlags(flags=flags, unknown_bits=value & ~KNOWN_TRIGGER_MASK)


def encode_triggers(flags: Iterable[str], unknown_bits: int = 0) -> int:
    value = 0
    for name in flags:
        bit = _FLAG_TO_TRIGGER_BIT.get(name)
        if bit is None:
            raise ParseError(f"unknown trigger flag: {name!r}")
        value |= bit
    if unknown_bits < 0 or unknown_bits & KNOWN_TRIGGER_MASK:
        raise ParseError("unknown_bits must not overlap known trigger flags")
    return value | unknown_bits


def decode_objects(value: int) -> DecodedFlags:
    if value < 0:
        raise ParseError(f"negative object value not allowed: {value}")
    flags = [OBJECT_FLAGS[bit] for bit in _OBJECT_BITS if value & bit]
    return DecodedFlags(flags=flags, unknown_bits=value & ~KNOWN_OBJECT_MASK)


def encode_objects(flags: Iterable[str], unknown_bits: int = 0) -> int:
    value = 0
    for name in flags:
        bit = _FLAG_TO_OBJECT_BIT.get(name)
        if bit is None:
            raise ParseError(f"unknown object flag: {name!r}")
        value |= bit
    if unknown_bits < 0 or unknown_bits & KNOWN_OBJECT_MASK:
        raise ParseError("unknown_bits must not overlap known object flags")
    return value | unknown_bits


# --- payload helpers --------------------------------------------------------


def unwrap_val(parsed: Any) -> Any:
    """Camera status messages wrap scalars as ``{"val": ...}``.

    Arrays and other objects (config/state topics) pass through untouched.
    Only the exact single-key wrapper is unwrapped — fail closed on
    anything ambiguous.
    """
    if isinstance(parsed, dict) and set(parsed.keys()) == {"val"}:
        return parsed["val"]
    return parsed


def parse_int_val(raw: Any) -> int:
    try:
        value = int(str(raw).strip())
    except (TypeError, ValueError):
        raise ParseError(f"expected integer value, got {raw!r}") from None
    if value < 0:
        raise ParseError(f"negative bitmask value not allowed: {value}")
    return value


def parse_objects_array(raw: str) -> list[DetectedObject]:
    """Parse the raw JSON string of an 8-slot detection array."""
    try:
        parsed = json.loads(raw)
    except (json.JSONDecodeError, TypeError) as exc:
        raise ParseError(f"detection payload is not valid JSON: {exc}") from None
    return parse_objects_value(parsed)


def parse_objects_value(parsed: Any) -> list[DetectedObject]:
    if not isinstance(parsed, list):
        raise ParseError("detection payload is not a JSON array")
    objects: list[DetectedObject] = []
    for slot in parsed:
        obj = _parse_slot(slot)
        if obj is not None:
            objects.append(obj)
    if parsed and not objects:
        # Every slot malformed is a suspicious payload, not an empty scene.
        raise ParseError(f"all {len(parsed)} detection slots malformed")
    return objects


def _parse_slot(slot: Any) -> DetectedObject | None:
    if not isinstance(slot, dict):
        return None
    cls = slot.get("class")
    if not isinstance(cls, str) or cls not in OBJECT_CLASSES:
        return None
    conf = slot.get("confidence")
    if isinstance(conf, bool) or not isinstance(conf, (int, float)):
        return None
    conf = max(0.0, min(1.0, float(conf)))  # clamp per contract
    bbox: dict[str, int] = {}
    for key in ("x", "y", "w", "h"):
        val = slot.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        if val != int(val) or val < 0:
            return None
        bbox[key] = int(val)
    try:
        return DetectedObject.model_validate(
            {"class": cls, "confidence": conf, **bbox}
        )
    except ValidationError:
        return None