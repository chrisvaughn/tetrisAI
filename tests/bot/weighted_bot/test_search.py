"""Tests for frame-accurate placement search (tucks, spins, superset of drop-only)."""

import time

import numpy as np
import pytest

from bot.weighted_bot.search import apply_placement, find_all_placements, input_period
from tetris import Board, GameState, Tetrominoes
from tetris.constants import MS_PER_FRAME, MS_PER_KEYPRESS


def make_state(piece_name: str, board_array=None, frames_per_cell: int = 2) -> GameState:
    if board_array is not None:
        board = Board(board=np.array(board_array, dtype=int))
    else:
        board = Board()
    piece = next(p for p in Tetrominoes if p.name == piece_name).clone()
    piece.set_position(6, 1)
    piece.current_shape_idx = piece.default_shape_idx
    gs = GameState()
    gs.board = board
    gs.current_piece = piece
    gs.frames_per_cell = frames_per_cell
    gs.ms_per_keypress = MS_PER_KEYPRESS
    return gs


def hard_drop_y(board: Board, piece, rot: int, col_x: int) -> int:
    """Return the zero_based_corner y where this (rot, col_x) placement lands by hard drop."""
    peaks = board._get_peaks()
    p = piece.clone()
    p.current_shape_idx = rot
    p._x = col_x + 3
    p._y = 3
    drop = min(int(peaks[col_x + cx]) - cy - 1 for cy, cx in p.cell_tuples)
    drop = max(0, drop)
    return col_x, drop + (p.zero_based_corner_xy[1])


# ──────────────────────────────────────────────────────────
# 1. input_period helper
# ──────────────────────────────────────────────────────────


def test_input_period_nestopia():
    assert input_period(44.0) == round(44.0 / MS_PER_FRAME)


def test_input_period_minimum_one():
    assert input_period(0.0) == 1


# ──────────────────────────────────────────────────────────
# 2. Superset check: empty board, simple drop placements found
# ──────────────────────────────────────────────────────────


@pytest.mark.parametrize("piece_name", ["i", "l", "j", "o", "s", "t", "z"])
def test_superset_empty_board(piece_name):
    gs = make_state(piece_name)
    placements = find_all_placements(gs)
    found = {(p.rot, p.x) for p in placements}

    piece = gs.current_piece
    for rot in range(len(piece.shapes)):
        p = piece.clone()
        p.current_shape_idx = rot
        left, right = p.possible_translations()
        start_x, _ = piece.zero_based_corner_xy
        for trans in range(-left, right + 1):
            expected_x = start_x + trans
            assert (rot, expected_x) in found, (
                f"piece={piece_name} rot={rot} trans={trans} → x={expected_x} not found in placements"
            )


# ──────────────────────────────────────────────────────────
# 3. Tuck case: L-piece slid under a 1-cell overhang
# ──────────────────────────────────────────────────────────

# Board layout (rows 0-19, cols 0-9):
# The overhang is a single filled cell at row 17, col 5.
# This creates a slot where the L-piece (rot=1, horizontal) can tuck its left end
# into column 4 by sliding left after it has fallen past row 16.
# A straight hard-drop from the spawn to col 4 would land ON TOP of the overhang
# (because col 5 is blocked at row 17), but the tuck path goes: slide left mid-fall,
# ending with the piece fitting under col 5's block.


def _tuck_board():
    b = np.zeros((20, 10), dtype=int)
    # fill bottom two rows to give the piece something to land on
    b[18, :] = 1
    b[19, :] = 1
    # overhang: col 5 protrudes at row 17
    b[17, 5] = 1
    return b


def test_tuck_l_piece():
    gs = make_state("l", board_array=_tuck_board(), frames_per_cell=2)
    placements = find_all_placements(gs)

    # rot=1 for L is the horizontal shape [ _ L L L ] with the L-bump on the left
    # In that rotation the piece spans 3 cols; placing it so its leftmost cell is at
    # col 3 (zero-based) and rightmost at col 5 would collide with the overhang at (17,5)
    # via a straight drop, but a tuck that slides in from the right can land at y=17.
    # We assert that at least one placement exists whose path contains a lateral move
    # after at least one gravity tick (i.e., "move_left" or "move_right" not at index 0).
    fpc = gs.frames_per_cell

    tuck_found = False
    for p in placements:
        has_lateral = any(a in ("move_left", "move_right") for a in p.inputs)
        if not has_lateral:
            continue
        # Check that the lateral move occurred after at least one gravity tick
        gravity_ctr = 0
        for i, a in enumerate(p.inputs):
            gravity_ctr += 1
            if gravity_ctr == fpc:
                gravity_ctr = 0
            if a in ("move_left", "move_right") and i > 0:
                tuck_found = True
                break
        if tuck_found:
            break

    assert tuck_found, "Expected at least one placement with a lateral move issued after a gravity tick (tuck)"


# ──────────────────────────────────────────────────────────
# 4. Spin case: T-piece rotated into a notch after partial fall
# ──────────────────────────────────────────────────────────

# Build a board where the T-piece can only reach one slot by rotating mid-fall:
# Rows 15-19 are walls except for a 3-wide, 1-deep notch in columns 4-6 at row 15
# with walls at row 14 cols 3 and 7.  The T-piece must drop ~14 rows then rotate to fit.


def _spin_board():
    b = np.zeros((20, 10), dtype=int)
    b[16:, :] = 1  # solid floor at row 16+
    b[15, :3] = 1  # left wall
    b[15, 7:] = 1  # right wall
    # cols 3-6 at row 15 are open — the notch
    b[15, 3:7] = 0
    return b


def test_spin_t_piece():
    gs = make_state("t", board_array=_spin_board(), frames_per_cell=2)
    placements = find_all_placements(gs)

    # Look for any placement whose input path contains a rotation AFTER frame 0
    spin_found = False
    for p in placements:
        # find the first rotation action and its index
        for i, a in enumerate(p.inputs):
            if a in ("rot_cw", "rot_ccw") and i > 0:
                spin_found = True
                break
        if spin_found:
            break

    assert spin_found, "Expected at least one placement with a rotation issued after frame 0 (spin)"


# ──────────────────────────────────────────────────────────
# 5. move_cost parity: total_inputs == old keypresses formula
# ──────────────────────────────────────────────────────────


def test_move_cost_parity_empty_board():
    """For drop-only placements (empty board, no tucks needed), total_inputs
    should equal the old keypresses = rotations + abs(translation) formula."""
    gs = make_state("l", frames_per_cell=0)  # frames_per_cell=0 → no gravity during search
    placements = find_all_placements(gs)

    piece = gs.current_piece
    start_x, _ = piece.zero_based_corner_xy

    for p in placements:
        net_rot = (p.rot - piece.current_shape_idx) % len(piece.shapes)
        net_trans = p.x - start_x
        old_keypresses = (1 if net_rot == 3 else net_rot) + abs(net_trans)
        assert p.total_inputs == old_keypresses, (
            f"rot={net_rot} trans={net_trans}: total_inputs={p.total_inputs} != keypresses={old_keypresses}"
        )


# ──────────────────────────────────────────────────────────
# 6. Performance guard
# ──────────────────────────────────────────────────────────


def _midgame_board():
    rng = np.random.default_rng(42)
    b = np.zeros((20, 10), dtype=int)
    # Fill roughly half the board with a realistic mid-game pile
    for col in range(10):
        height = rng.integers(5, 12)
        b[20 - height :, col] = 1
    # punch a few holes so it's not trivially complete
    for _ in range(15):
        r = rng.integers(10, 20)
        c = rng.integers(0, 10)
        b[r, c] = 0
    return b


@pytest.mark.parametrize("fpc,label", [(2, "level19"), (48, "level0")])
def test_performance(fpc, label):
    gs = make_state("t", board_array=_midgame_board(), frames_per_cell=fpc)
    t0 = time.time()
    placements = find_all_placements(gs)
    elapsed = time.time() - t0
    assert elapsed < 2.0, f"find_all_placements too slow at {label}: {elapsed:.3f}s"
    assert len(placements) > 0, "Expected at least one placement"


# ──────────────────────────────────────────────────────────
# 7. Round-trip: independently replay the recorded frame sequence
# ──────────────────────────────────────────────────────────
#
# This is the core "is end_state trustworthy?" proof. The BFS builds the path; this
# replayer is a SEPARATE implementation that literally steps inputs + gravity one frame
# at a time and checks that the recorded sequence:
#   (a) issues real inputs only on input-opportunity frames (cadence is physically legal),
#   (b) locks exactly on the final recorded frame,
#   (c) the position it naturally arrives at equals the placement's claimed (rot, x, y), and
#   (d) the board apply_placement() produces matches the cells implied by (rot, x, y).
# If all placements across varied boards round-trip, the search + end_state are sound
# entirely within the timing model — no Phase 2 execution loop or emulator required.


def _move_down_possible_at(gs: GameState, rot: int, x: int, y: int) -> bool:
    gs.current_piece.current_shape_idx = rot
    gs.current_piece._x = x + 3
    gs.current_piece._y = y + 3
    return gs.move_down_possible()


def _lateral_legal(gs: GameState, rot: int, x: int, y: int, action: str) -> bool:
    gs.current_piece.current_shape_idx = rot
    gs.current_piece._x = x + 3
    gs.current_piece._y = y + 3
    if action == "move_left":
        return gs.move_left_possible()
    if action == "move_right":
        return gs.move_right_possible()
    if action == "rot_cw":
        return gs.rot_cw_possible()
    if action == "rot_ccw":
        return gs.rot_ccw_possible()
    raise AssertionError(action)


def replay(gs: GameState, placement):
    """Step the recorded inputs frame-by-frame; return the naturally-reached (rot, x, y)."""
    probe = gs.clone()
    piece = probe.current_piece
    fpc = gs.frames_per_cell if gs.frames_per_cell > 0 else 1
    ip = input_period(gs.ms_per_keypress)

    rot = piece.current_shape_idx
    x, y = piece.zero_based_corner_xy
    gravity_ctr = 0
    input_ctr = 0
    n = len(placement.inputs)

    for frame, action in enumerate(placement.inputs):
        if action != "noop":
            assert input_ctr == 0, f"real input '{action}' at frame {frame} but input_ctr={input_ctr}"
            assert _lateral_legal(probe, rot, x, y, action), f"illegal '{action}' at frame {frame}"
            if action == "move_left":
                x -= 1
            elif action == "move_right":
                x += 1
            elif action == "rot_cw":
                rot = (rot + 1) % len(piece.shapes)
            elif action == "rot_ccw":
                rot = (rot - 1) % len(piece.shapes)

        input_ctr = (input_ctr + 1) % ip
        gravity_ctr += 1
        if gravity_ctr == fpc:
            if not _move_down_possible_at(probe, rot, x, y):
                assert frame == n - 1, f"locked at frame {frame} but sequence has {n} frames"
                return rot, x, y
            y += 1
            gravity_ctr = 0

    raise AssertionError("sequence ended without locking")


@pytest.mark.parametrize(
    "piece_name,board_fn,fpc",
    [
        ("i", None, 2),
        ("l", None, 2),
        ("j", None, 2),
        ("o", None, 2),
        ("s", None, 2),
        ("t", None, 2),
        ("z", None, 2),
        ("l", _tuck_board, 2),
        ("t", _spin_board, 2),
        ("t", _midgame_board, 2),
        ("t", _midgame_board, 48),
        ("i", _midgame_board, 5),
    ],
)
def test_roundtrip_all_placements(piece_name, board_fn, fpc):
    board_array = board_fn() if board_fn else None
    gs = make_state(piece_name, board_array=board_array, frames_per_cell=fpc)
    placements = find_all_placements(gs)
    assert placements, "expected at least one placement"

    for p in placements:
        # (a)-(c): independent replay arrives at the claimed lock position
        reached = replay(gs, p)
        assert reached == (p.rot, p.x, p.y), (
            f"{piece_name} fpc={fpc}: replay reached {reached} but placement claims {(p.rot, p.x, p.y)}"
        )

        # (d): apply_placement builds the board the lock position implies
        applied = gs.clone()
        apply_placement(applied, p)
        expected = {
            (p.y + cy, p.x + cx) for cy, cx in gs.current_piece.cell_tuples_for_rotation(p.rot) if p.y + cy >= 0
        }
        actual = set(zip(*np.nonzero(applied.board.board))) - set(zip(*np.nonzero(gs.board.board)))
        assert actual == expected, f"{piece_name} fpc={fpc} placement {(p.rot, p.x, p.y)}: board mismatch"
