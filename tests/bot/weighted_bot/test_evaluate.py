import numpy as np

from bot.weighted_bot.evaluate import Evaluator, Weights
from tetris import Board, GameState


def _state_with_height(h):
    """GameState whose tallest column is `h` rows high (board is 20 tall)."""
    arr = np.zeros((20, 10), dtype=int)
    if h > 0:
        arr[20 - h :, 0] = 1
    s = GameState()
    s.board = Board(board=arr)
    return s


DANGER = Evaluator._BURN_DANGER_HEIGHT


def test_burn_no_penalty_for_zero_or_tetris():
    s = _state_with_height(5)
    assert Evaluator._burn_value(0, s) == 0.0  # nothing cleared
    assert Evaluator._burn_value(4, s) == 0.0  # a Tetris is never a burn


def test_burn_scales_with_lines_when_safe():
    s = _state_with_height(0)  # empty board → fully safe → safety == 1.0
    assert Evaluator._burn_value(1, s) == 1.0
    assert Evaluator._burn_value(2, s) == 2.0
    assert Evaluator._burn_value(3, s) == 3.0


def test_burn_decays_as_stack_grows():
    safe = Evaluator._burn_value(1, _state_with_height(2))
    high = Evaluator._burn_value(1, _state_with_height(DANGER - 2))
    assert safe > high > 0  # taller stack → smaller burn penalty


def test_burn_zero_in_danger_zone():
    assert Evaluator._burn_value(1, _state_with_height(DANGER)) == 0.0
    assert Evaluator._burn_value(3, _state_with_height(DANGER + 3)) == 0.0


def test_burn_exact_scaling():
    h = 7
    expected = 2 * (DANGER - h) / DANGER
    assert Evaluator._burn_value(2, _state_with_height(h)) == expected


def test_scoring_v2_backward_compat_without_burn_weight():
    # A genome pickled before `burn` existed must still score (getattr default 0.0).
    w = Weights()
    del w.__dict__["burn"]
    s = _state_with_height(3)  # no full rows, so check_full_lines is a no-op
    ev = Evaluator(s, w, parallel=False, scoring="v2")
    score, params = ev.scoring_v2(s)
    assert isinstance(score, float)
    assert "burn" in params["values"]
