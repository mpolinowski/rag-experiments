"""Decode-contract tests — seeded with ground-truth probe observations.

The probe capture (docs/probes/2026-12-19/mqtt_capture.log, copied to
tests/fixtures/) is the trusted contract; these tests pin the decoder to
what the camera actually sent, including the vendor-doc typo regression
("Area6 & Audio = 567" is wrong: 512 + 64 = 576 — we decode bitwise).
"""

import itertools
import json

import pytest
from pydantic import ValidationError

from netops_iot_alarmserver_agent.parser import (
    TRIGGER_FLAGS,
    AlarmEvent,
    DetectedObject,
    ParseError,
    decode_objects,
    decode_triggers,
    encode_objects,
    encode_triggers,
    parse_int_val,
    parse_objects_array,
    unwrap_val,
)


# --- triggers: values observed on the wire ----------------------------------


class TestDecodeTriggersObserved:
    def test_audio_only_cycle(self):
        assert decode_triggers(64).flags == ["audio"]

    def test_manual_push(self):
        # pushalarm -> status/alarm/triggered=99 with triggers=128
        assert decode_triggers(128).flags == ["manual"]

    def test_area1_only(self):
        assert decode_triggers(1).flags == ["area1"]

    def test_area1_plus_pir(self):
        # observed: triggers=17 during the Area1+PIR injection
        assert decode_triggers(17).flags == ["area1", "pir"]

    def test_area4_plus_pir(self):
        # observed: triggers=24 during the Area4+PIR injection
        assert decode_triggers(24).flags == ["area4", "pir"]

    def test_idle(self):
        assert decode_triggers(0).flags == []
        assert decode_triggers(0).unknown_bits == 0


class TestDecodeTriggersBitmaskContract:
    def test_area6_audio_is_576_not_567(self):
        # Vendor-doc typo regression: the compound row says 567, but
        # 512 + 64 = 576. Bitwise decode is the contract; the doc row is
        # never used to build lookups. Flags come back in ascending bit
        # order: audio (64) before area6 (512).
        assert decode_triggers(576).flags == ["audio", "area6"]

    def test_doc_typo_value_decodes_to_its_actual_bits(self):
        # 567 = 512 + 32 + 16 + 4 + 2 + 1 — decodes bitwise, NOT as a
        # compound "Area6 & Audio" meaning.
        assert set(decode_triggers(567).flags) == {
            "area1",
            "area2",
            "area3",
            "pir",
            "input",
            "area6",
        }

    def test_unknown_bits_preserved_not_dropped(self):
        decoded = decode_triggers(4097)
        assert decoded.flags == ["area1"]
        assert decoded.unknown_bits == 4096

    def test_roundtrip_every_flag_combination(self):
        bits = sorted(TRIGGER_FLAGS)
        for r in range(len(bits) + 1):
            for combo in itertools.combinations(bits, r):
                names = [TRIGGER_FLAGS[bit] for bit in combo]
                assert decode_triggers(encode_triggers(names)).flags == names

    def test_encode_rejects_unknown_flag(self):
        with pytest.raises(ParseError):
            encode_triggers(["area9"])

    def test_encode_rejects_unknown_bits_overlapping_known(self):
        with pytest.raises(ParseError):
            encode_triggers([], unknown_bits=1)

    def test_negative_value_rejected(self):
        with pytest.raises(ParseError):
            decode_triggers(-1)


# --- objects: values observed on the wire -----------------------------------


class TestDecodeObjects:
    def test_none(self):
        assert decode_objects(0).flags == []

    def test_all_three(self):
        # observed: object=7 = person + vehicle + animal
        assert decode_objects(7).flags == ["person", "vehicle", "animal"]

    def test_animal_only(self):
        # observed: manual detection reported object value 4 = animal
        assert decode_objects(4).flags == ["animal"]

    def test_person_only(self):
        assert decode_objects(1).flags == ["person"]

    def test_unknown_bits_preserved(self):
        decoded = decode_objects(8)
        assert decoded.flags == []
        assert decoded.unknown_bits == 8

    def test_roundtrip(self):
        for mask in range(8):
            names = decode_objects(mask).flags
            assert decode_objects(encode_objects(names)).flags == names


# --- detection arrays --------------------------------------------------------


def _slot(cls: str, conf: float, x: int = 0, y: int = 0, w: int = 0, h: int = 0) -> dict:
    return {"class": cls, "confidence": conf, "x": x, "y": y, "w": w, "h": h}


class TestParseObjectsArray:
    def test_eight_slot_array_with_person(self):
        # Shape observed on the wire: 8 slots, one detection + "none" padding.
        arr = [_slot("person", 0.97, 1202, 234, 98, 310)] + [
            _slot("none", 0.0) for _ in range(7)
        ]
        objects = parse_objects_array(json.dumps(arr))
        assert len(objects) == 8
        assert objects[0].object_class == "person"
        assert objects[0].confidence == 0.97
        assert (objects[0].x, objects[0].y, objects[0].w, objects[0].h) == (
            1202,
            234,
            98,
            310,
        )
        assert objects[1].object_class == "none"

    def test_class_alias_roundtrips_through_dump(self):
        arr = [_slot("vehicle", 0.55, 10, 20, 30, 40)]
        obj = parse_objects_array(json.dumps(arr))[0]
        dumped = obj.model_dump(by_alias=True)
        assert dumped["class"] == "vehicle"
        assert "object_class" not in dumped

    def test_unknown_class_rejects_all_slots(self):
        arr = [_slot("banana", 0.9)]
        with pytest.raises(ParseError):
            parse_objects_array(json.dumps(arr))

    def test_confidence_clamped_to_unit_interval(self):
        assert parse_objects_array(json.dumps([_slot("person", 1.7)]))[0].confidence == 1.0
        assert parse_objects_array(json.dumps([_slot("person", -0.2)]))[0].confidence == 0.0

    def test_non_integer_bbox_rejects_slot(self):
        arr = [{"class": "person", "confidence": 0.9, "x": 12.5, "y": 0, "w": 10, "h": 10}]
        with pytest.raises(ParseError):
            parse_objects_array(json.dumps(arr))

    def test_negative_bbox_rejects_slot(self):
        arr = [_slot("person", 0.9, x=-5)]
        with pytest.raises(ParseError):
            parse_objects_array(json.dumps(arr))

    def test_missing_bbox_key_rejects_slot(self):
        arr = [{"class": "person", "confidence": 0.9}]
        with pytest.raises(ParseError):
            parse_objects_array(json.dumps(arr))

    def test_mixed_slots_keep_the_valid_ones(self):
        arr = [_slot("person", 0.9, 1, 2, 3, 4), _slot("banana", 0.5)]
        objects = parse_objects_array(json.dumps(arr))
        assert len(objects) == 1
        assert objects[0].object_class == "person"

    def test_empty_array_is_valid(self):
        assert parse_objects_array("[]") == []

    def test_non_array_rejected(self):
        with pytest.raises(ParseError):
            parse_objects_array('{"val":"17"}')

    def test_non_json_rejected(self):
        with pytest.raises(ParseError):
            parse_objects_array("not json")

    def test_non_dict_slot_rejected(self):
        with pytest.raises(ParseError):
            parse_objects_array(json.dumps(["person"]))


# --- payload helpers ---------------------------------------------------------


class TestUnwrapVal:
    def test_single_key_wrapper_unwrapped(self):
        assert unwrap_val({"val": "17"}) == "17"

    def test_array_passes_through(self):
        assert unwrap_val([1, 2]) == [1, 2]

    def test_multi_key_dict_passes_through(self):
        payload = {"val": "1", "extra": 2}
        assert unwrap_val(payload) is payload

    def test_scalar_passes_through(self):
        assert unwrap_val("17") == "17"


class TestParseIntVal:
    def test_numeric_string(self):
        assert parse_int_val("17") == 17

    def test_int_passes_through(self):
        assert parse_int_val(17) == 17

    def test_garbage_rejected(self):
        with pytest.raises(ParseError):
            parse_int_val("abc")

    def test_negative_rejected(self):
        with pytest.raises(ParseError):
            parse_int_val("-3")


# --- AlarmEvent model --------------------------------------------------------


class TestAlarmEventModel:
    def _event(self, **overrides) -> AlarmEvent:
        base = dict(
            kind="alarm_triggers",
            camera_id="224",
            topic="cameras/224/status/alarm/triggered/triggers",
            suffix="status/alarm/triggered/triggers",
            ts_recv=1797566400.0,
            content_hash="a" * 64,
        )
        base.update(overrides)
        return AlarmEvent(**base)

    def test_minimal_event_builds(self):
        assert self._event().ts_recv == 1797566400.0

    def test_zero_ts_rejected(self):
        with pytest.raises(ValidationError):
            self._event(ts_recv=0)

    def test_negative_ts_rejected(self):
        with pytest.raises(ValidationError):
            self._event(ts_recv=-1.0)

    def test_blank_kind_rejected(self):
        with pytest.raises(ValidationError):
            self._event(kind="   ")

    def test_snapshot_event_carries_path(self):
        event = self._event(kind="snapshot", snapshot_path="/data/snapshots/x.jpg")
        assert event.snapshot_path == "/data/snapshots/x.jpg"
        assert event.raw_val is None