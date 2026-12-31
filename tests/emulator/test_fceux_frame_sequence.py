"""Unit tests for FCEUXEmulator.send_frame_sequence serialization (no emulator)."""

import pytest

pytest.importorskip("Cocoa", reason="emulator deps are macOS-only (uv sync --extra macOS)")

from emulator.fceux import FCEUXEmulator  # noqa: E402


class _Probe(FCEUXEmulator):
    """Bypass __init__ (no FCEUX process); capture the IPC command instead of sending."""

    def __init__(self):
        self.sent = []
        self._move_to_button = {
            "rot_ccw": "B",
            "rot_cw": "A",
            "move_left": "left",
            "move_right": "right",
            "move_down": "down",
        }

    def _send_command(self, cmd, timeout=None):
        self.sent.append(cmd)
        return True


def test_serializes_actions_with_noops_as_empty_fields():
    probe = _Probe()
    # 4 frames: A, noop, noop, left -> two empty fields between A and left
    probe.send_frame_sequence([("rot_cw",), ("noop",), ("noop",), ("move_left",)])
    assert probe.sent == ["frame_seq:A|||left"]


def test_leading_and_trailing_noops_preserved():
    probe = _Probe()
    probe.send_frame_sequence([("noop",), ("move_right",), ("noop",)])
    assert probe.sent == ["frame_seq:|right|"]


def test_rotations_map_to_buttons():
    probe = _Probe()
    probe.send_frame_sequence([("rot_ccw",), ("noop",), ("rot_cw",)])
    assert probe.sent == ["frame_seq:B||A"]


def test_all_noop_plan_is_skipped():
    probe = _Probe()
    probe.send_frame_sequence([("noop",), ("noop",)])
    assert probe.sent == []


def test_empty_plan_is_skipped():
    probe = _Probe()
    probe.send_frame_sequence([])
    assert probe.sent == []
