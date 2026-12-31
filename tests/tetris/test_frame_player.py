"""Tests for the deterministic frame-stepper (tetris/frame_player.py).

Proves that playing a placement's per-frame plan through step_piece reproduces exactly
the board the search recorded — both the bare placement (vs apply_placement) and the
full Move.end_state (vs the scored, line-cleared end state).
"""

import numpy as np
import pytest

from bot.weighted_bot import by_mode
from bot.weighted_bot.evaluate import Evaluator
from bot.weighted_bot.search import apply_placement, find_all_placements
from tetris import Board, GameState, Tetrominoes
from tetris.constants import MS_PER_KEYPRESS_FCEUX
from tetris.frame_player import step_piece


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


def _tuck_board():
    b = np.zeros((20, 10), dtype=int)
    b[18, :] = 1
    b[19, :] = 1
    b[17, 5] = 1
    return b


def _spin_board():
    b = np.zeros((20, 10), dtype=int)
    b[16:, :] = 1
    b[15, :3] = 1
    b[15, 7:] = 1
    return b


def _midgame_board():
    rng = np.random.default_rng(42)
    b = np.zeros((20, 10), dtype=int)
    for col in range(10):
        b[20 - rng.integers(5, 12) :, col] = 1
    for _ in range(15):
        b[rng.integers(10, 20), rng.integers(0, 10)] = 0
    return b


BOARDS = [("empty", None), ("tuck", _tuck_board), ("spin", _spin_board), ("midgame", _midgame_board)]


@pytest.mark.parametrize("piece_name", ["i", "l", "j", "o", "s", "t", "z"])
@pytest.mark.parametrize("board_name,board_fn", BOARDS)
@pytest.mark.parametrize("fpc", [2, 5, 48])
def test_step_piece_reproduces_placement(piece_name, board_name, board_fn, fpc):
    """Playing each placement's plan through step_piece lands the exact board
    apply_placement produces (both pre-line-clear)."""
    board_array = board_fn() if board_fn else None
    base = make_state(piece_name, board_array=board_array, frames_per_cell=fpc)
    placements = find_all_placements(base)
    assert placements

    for p in placements:
        stepped = base.clone()
        locked_frames = list(step_piece(stepped, [(a,) for a in p.inputs]))
        assert locked_frames[-1] is True, "plan must end locked"
        assert sum(locked_frames) == 1, "should lock exactly once, on the final frame"

        applied = base.clone()
        apply_placement(applied, p)
        assert np.array_equal(stepped.board.board, applied.board.board), (
            f"{piece_name}/{board_name}/fpc={fpc} placement {(p.rot, p.x, p.y)}: board mismatch"
        )


@pytest.mark.parametrize("board_name,board_fn", BOARDS)
def test_step_piece_matches_move_end_state(board_name, board_fn):
    """The full Move path: step_piece + line clear reproduces Move.end_state.board."""
    board_array = board_fn() if board_fn else None
    base = make_state("t", board_array=board_array, frames_per_cell=2)
    ev = Evaluator(base, by_mode["lines"], parallel=False, scoring="v2")
    moves = ev.evaluate_all_moves()
    assert moves

    for mv in moves:
        stepped = base.clone()
        for _ in step_piece(stepped, mv.to_frame_sequence()):
            pass
        stepped.check_full_lines()  # Move.end_state is post-clear (scoring_func cleared it)
        assert np.array_equal(stepped.board.board, mv.end_state.board.board), (
            f"{board_name}: end_state mismatch for move rot={mv.rotations} trans={mv.translation}"
        )
