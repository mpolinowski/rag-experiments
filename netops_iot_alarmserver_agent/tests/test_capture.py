"""Capture-layer unit tests: the snapshot ring.

The paho wiring itself is verified by the live smoke gate (P0 exit
criteria), not by unit tests — FeedHandler logic lives in test_feed.py.
"""

import pytest

from netops_iot_alarmserver_agent.capture import JPEG_MAGIC, SnapshotRing

TS0 = 1797566400.0


def _jpeg_stub(n: int = 64) -> bytes:
    # Magic + payload + EOI: enough for the ring's contract checks.
    return JPEG_MAGIC + b"\xe0" + b"\x00" * n + b"\xff\xd9"


class TestSnapshotRing:
    def test_push_writes_jpeg_to_disk(self, tmp_path):
        ring = SnapshotRing(tmp_path / "snaps", max_frames=6)
        path = ring.push(_jpeg_stub(), TS0)
        assert path.exists()
        assert path.read_bytes().startswith(JPEG_MAGIC)

    def test_ring_bounded_oldest_evicted(self, tmp_path):
        ring = SnapshotRing(tmp_path / "snaps", max_frames=6)
        paths = [ring.push(_jpeg_stub(), TS0 + i) for i in range(8)]
        frames = ring.frames()
        assert len(frames) == 6
        # The two oldest frames are gone; the newest survive.
        assert paths[0] not in frames
        assert paths[1] not in frames
        assert paths[-1] in frames

    def test_non_jpeg_rejected_and_nothing_written(self, tmp_path):
        ring = SnapshotRing(tmp_path / "snaps")
        with pytest.raises(ValueError):
            ring.push(b"not a jpeg at all", TS0)
        assert ring.frames() == []

    def test_frame_names_sort_chronologically(self, tmp_path):
        ring = SnapshotRing(tmp_path / "snaps", max_frames=10)
        for i in range(5):
            ring.push(_jpeg_stub(), TS0 + i * 10)
        frames = ring.frames()
        assert frames == sorted(frames)
        assert len(frames) == 5

    def test_invalid_max_frames_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            SnapshotRing(tmp_path / "snaps", max_frames=0)

    def test_directory_created_lazily(self, tmp_path):
        target = tmp_path / "deep" / "nested" / "snaps"
        ring = SnapshotRing(target, max_frames=2)
        assert target.is_dir()
        ring.push(_jpeg_stub(), TS0)
        assert len(ring.frames()) == 1