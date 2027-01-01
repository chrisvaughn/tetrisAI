"""Tests for the Python->NES placement targeting (no emulator needed)."""

from types import SimpleNamespace

import numpy as np

from bot.weighted_bot.search import find_all_placements
from emulator.nes_orientation import ORIENT_OFFSETS
from emulator.nes_targeting import piece_to_nes, target_for
from tetris import Board, GameState, Tetrominoes
from tetris.constants import MS_PER_KEYPRESS_FCEUX


def make_state(piece_name, board_array=None, frames_per_cell=2):
    board = Board(board=np.array(board_array, dtype=int)) if board_array is not None else Board()
    piece = next(p for p in Tetrominoes if p.name == piece_name).clone()
    piece.set_position(6, 1)
    piece.current_shape_idx = piece.default_shape_idx
    gs = GameState()
    gs.board = board
    gs.current_piece = piece
    gs.frames_per_cell = frames_per_cell
    gs.ms_per_keypress = MS_PER_KEYPRESS_FCEUX
    return gs


def test_roundtrip_all_pieces_rotations_columns():
    """For every piece/rotation/column, the NES (orient, px, py) re-expands to the
    exact engine cells — the load-bearing correctness proof for the whole controller."""
    for proto in Tetrominoes:
        for rot in range(len(proto.shapes)):
            for x in range(1, 11):
                p = proto.clone()
                p.current_shape_idx = rot
                p.set_position(x, 6)
                px0, py0 = p.zero_based_corner_xy
                cells = {(py0 + cy, px0 + cx) for cy, cx in p.cell_tuples}
                orient_id, npx, npy = piece_to_nes(p)
                expanded = {(npy + dy, npx + dx) for dx, dy in ORIENT_OFFSETS[orient_id]}
                assert expanded == cells, f"{proto.name} rot={rot} x={x}: {expanded} != {cells}"


def _tuck_board():
    # Shelf overhang: a 2-wide shelf at row 14 (cols 7-8) with a wall at col 9, leaving a
    # pocket under the shelf (cols 7-8, rows 15-19) reachable only by sliding right from
    # col 6 — a genuine tuck (lands lower than a straight drop, which hits the shelf).
    b = np.zeros((20, 10), dtype=int)
    b[14:, 9] = 1
    b[14, 7] = 1
    b[14, 8] = 1
    return b


def test_standard_placement_single_waypoint():
    gs = make_state("o", frames_per_cell=2)
    placements = find_all_placements(gs)
    # An O dropped straight in some column — pick any; all are straight drops on empty board.
    for p in placements:
        move = SimpleNamespace(input_sequence=p.inputs)
        waypoints = target_for(move, gs)
        assert len(waypoints) == 1, f"straight drop should be one waypoint, got {waypoints}"
        assert waypoints[0][:2] == (99, 10)  # O


def test_tuck_yields_waypoints_per_row():
    gs = make_state("l", board_array=_tuck_board(), frames_per_cell=2)
    placements = find_all_placements(gs)

    multi = []
    for p in placements:
        move = SimpleNamespace(input_sequence=p.inputs)
        waypoints = target_for(move, gs)
        if len(waypoints) > 1:
            multi.append(waypoints)

    assert multi, "expected at least one tuck placement with several waypoints"
    assert any(len({px for _, _, px in waypoints}) > 1 for waypoints in multi)
    for waypoints in multi:
        placements = [wp[1:] for wp in waypoints]
        assert all(a != b for a, b in zip(placements, placements[1:])), f"repeated waypoint: {waypoints}"
        # rows ascend
        rows = [wp[0] for wp in waypoints]
        assert rows == sorted(rows)


def test_waypoints_reproduce_final_column():
    """The last waypoint's column equals the piece's actual locked pivot column."""
    gs = make_state("j", frames_per_cell=2)
    for p in find_all_placements(gs):
        move = SimpleNamespace(input_sequence=p.inputs)
        waypoints = target_for(move, gs)
        # Reconstruct the locked piece's NES pivot from the placement and compare.
        locked = gs.clone()
        locked.current_piece.current_shape_idx = p.rot
        locked.current_piece._x = p.x + 3
        locked.current_piece._y = p.y + 3
        exp_orient, exp_px, _ = piece_to_nes(locked.current_piece)
        assert waypoints[-1] == (99, exp_orient, exp_px)


def test_late_rotation_gets_its_own_waypoint():
    """A piece that only fits after turning low down keeps its first orientation until then."""
    gs = make_state("t", board_array=_tuck_board(), frames_per_cell=2)
    schedules = [target_for(SimpleNamespace(input_sequence=p.inputs), gs) for p in find_all_placements(gs)]
    assert any(len({oid for _, oid, _ in waypoints}) > 1 for waypoints in schedules)
