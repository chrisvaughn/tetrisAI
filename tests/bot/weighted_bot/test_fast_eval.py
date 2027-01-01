"""The bitmask path must match the reference search and scoring exactly, floats included."""

import random

import numpy as np
import pytest

from bot.weighted_bot import fast_eval
from bot.weighted_bot.defined_weights import by_mode
from bot.weighted_bot.evaluate import Evaluator, Weights
from bot.weighted_bot.search import find_all_placements, input_period
from tetris import Board, GameState, Tetrominoes
from tetris.nes_rng import ODDS_AFTER

needs_rust = pytest.mark.skipif(fast_eval._native is None, reason="Rust module not installed (uv sync --extra fast)")


@pytest.fixture(params=["python", pytest.param("rust", marks=needs_rust)])
def engine(request, monkeypatch):
    """Run the test against each implementation of best_move."""
    if request.param == "python":
        monkeypatch.setattr(fast_eval, "_native", None)
    return request.param


def spawned(piece):
    piece = piece.clone()
    piece.set_position(6, 1)
    return piece


def make_state(board, piece, next_piece=None, frames_per_cell=2):
    state = GameState(piece_list=[])
    state.board = Board(np.array(board, dtype=int))
    state.current_piece = spawned(piece)
    state.next_piece = spawned(next_piece) if next_piece else None
    state.frames_per_cell = frames_per_cell
    return state


def random_board(rng):
    """Uneven stack with holes and no full rows."""
    height, density = rng.randint(0, 19), rng.choice([0.5, 0.8, 0.95])
    board = np.zeros((20, 10), dtype=int)
    for c in range(10):
        for r in range(max(0, min(20, 20 - height + rng.randint(-2, 2))), 20):
            board[r, c] = rng.random() < density
    board[board.all(axis=1), rng.randrange(10)] = 0
    return board


def near_clear_board(rng):
    """Low stack of rows that are full except for a shared one- or two-column gap."""
    board = np.zeros((20, 10), dtype=int)
    gap = rng.randrange(9)
    width = rng.choice([1, 1, 2])
    for r in range(20 - rng.randint(1, 10), 20):
        board[r] = 1
        board[r, gap : gap + width] = 0
        if rng.random() < 0.3:
            board[r, rng.randrange(10)] = 0
    return board


def random_weights(rng):
    return Weights(**{name: rng.uniform(-1.5, 1.5) for name in Weights().__dict__})


def evaluator(state, weights, lookahead=False, beam_width=None, unseen_piece=False):
    return Evaluator(
        state,
        weights,
        parallel=False,
        scoring="v2",
        lookahead=lookahead,
        beam_width=beam_width,
        unseen_piece=unseen_piece,
    )


def assert_same_move(ev):
    expected, _, expected_count = ev._best_move_reference()
    actual, _, actual_count = ev._best_move_fast()
    for field in ("score", "rotations", "translation", "lines_completed", "soft_drop_rows", "input_sequence"):
        assert getattr(actual, field) == getattr(expected, field), field
    assert actual_count == expected_count
    assert np.array_equal(actual.end_state.board.board, expected.end_state.board.board)
    assert np.array_equal(actual.end_state.board.piece_board, expected.end_state.board.piece_board)
    return actual


@pytest.mark.parametrize("frames_per_cell", [1, 2, 3, 5])
@pytest.mark.parametrize("ms_per_keypress", [17.0, 33.0, 44.0])
@pytest.mark.parametrize("reaction_frames", [0, 5])
def test_locks_match_reference_search(frames_per_cell, ms_per_keypress, reaction_frames):
    rng = random.Random(f"{frames_per_cell}-{ms_per_keypress}")
    for piece in Tetrominoes:
        for _ in range(4):
            state = make_state(random_board(rng), piece, frames_per_cell=frames_per_cell)
            state.ms_per_keypress = ms_per_keypress
            state.reaction_frames = reaction_frames
            p = state.current_piece
            if reaction_frames:
                p._y += rng.randint(0, 2)  # vision may find the piece a few rows down
            locks = fast_eval.find_locks(
                fast_eval.from_array(state.board.board).rows,
                fast_eval._piece_cells(p),
                p.current_shape_idx,
                *p.zero_based_corner_xy,
                frames_per_cell,
                input_period(ms_per_keypress),
                reaction_frames,
            )
            # Same positions, button sequences and order.
            assert [lock.to_path() for lock in locks] == find_all_placements(state)


@pytest.mark.parametrize("make_board", [random_board, near_clear_board])
def test_every_placement_scores_the_same(make_board):
    rng = random.Random(1)
    cleared = set()
    for _ in range(60):
        state = make_state(make_board(rng), rng.choice(Tetrominoes))
        ev = evaluator(state, random_weights(rng))
        expected = sorted((m.score, m.lines_completed) for m in ev.evaluate_all_moves())
        ranked = fast_eval.rank_candidates(state, ev._weights, False, None, Evaluator._BURN_DANGER_HEIGHT)
        assert sorted((c.score, c.lines) for c in ranked) == expected
        cleared.update(lines for _, lines in expected)
    if make_board is near_clear_board:
        assert cleared == {0, 1, 2, 3, 4}  # the fixture really exercises every clear size


@pytest.mark.parametrize("make_board", [random_board, near_clear_board])
@pytest.mark.parametrize("beam_width", [None, 3, 10])
def test_best_move_with_lookahead_matches_reference(engine, make_board, beam_width):
    rng = random.Random(2)
    for _ in range(12):
        state = make_state(
            make_board(rng), rng.choice(Tetrominoes), rng.choice(Tetrominoes), frames_per_cell=rng.choice([1, 2, 3])
        )
        ev = evaluator(state, random_weights(rng), lookahead=True, beam_width=beam_width)
        if ev.evaluate_all_moves():
            assert_same_move(ev)


def test_lookahead_counts_what_the_first_move_did(engine):
    """A clear by the current piece must cost as much as the same clear by the next piece."""
    board = np.zeros((20, 10), dtype=int)
    board[19, :6] = 1  # a flat I piece completes the row
    i_piece = next(p for p in Tetrominoes if p.name == "i")
    state = make_state(board, i_piece, i_piece)
    for weights in (Weights(lines=-1.0), Weights(burn=-1.0)):
        move = assert_same_move(evaluator(state, weights, lookahead=True))
        assert (move.lines_completed, move.score) == (0, 0)
    move = assert_same_move(evaluator(state, Weights(lines=1.0), lookahead=True))
    assert move.score == 1
    move = assert_same_move(evaluator(state, Weights(move_cost=-1.0), lookahead=True))
    assert (move.input_sequence.count("noop"), move.score) == (len(move.input_sequence), 0)


def crowded_board(rng):
    """Stack up to the top rows, where some pieces no longer have room to appear."""
    board = np.zeros((20, 10), dtype=int)
    for c in range(10):
        board[rng.randint(2, 6) :, c] = 1
    for r in range(20):
        board[r, rng.randrange(10)] = 0
    return board


@pytest.mark.parametrize("make_board", [random_board, near_clear_board, crowded_board])
def test_unseen_piece_matches_reference(monkeypatch, make_board):
    rng = random.Random(8)
    room = []  # whether each piece considered after the current one had room to appear
    spawned_moves = Evaluator._spawned_moves
    monkeypatch.setattr(
        Evaluator, "_spawned_moves", lambda *args: room.append(bool(moves := spawned_moves(*args))) or moves
    )
    for _ in range(10):
        state = make_state(make_board(rng), rng.choice(Tetrominoes), rng.choice(Tetrominoes))
        ev = evaluator(state, random_weights(rng), beam_width=rng.choice([None, 3, 10]), unseen_piece=True)
        if not ev.evaluate_all_moves():
            continue
        expected, _, count = ev._best_move_reference()
        for native in {None, fast_eval._native}:
            with pytest.MonkeyPatch.context() as m:
                m.setattr(fast_eval, "_native", native)
                actual, _, actual_count = ev._best_move_fast()
            assert (actual.score, actual.input_sequence) == (expected.score, expected.input_sequence)
            assert actual_count == count
    assert room.count(True) > 100
    if make_board is crowded_board:
        assert room.count(False) > 20  # the fixture really exercises pieces without room


def test_unseen_piece_settings_are_the_same_everywhere():
    assert (fast_eval.UNSEEN_BEAM, fast_eval.UNSEEN_WIDTH) == (Evaluator._UNSEEN_BEAM, Evaluator._UNSEEN_WIDTH)
    assert fast_eval.TETRIS_VALUE == Evaluator._TETRIS_VALUE


def test_unseen_piece_without_next_piece_is_plain_scoring(engine):
    rng = random.Random(9)
    for piece in Tetrominoes:
        state, weights = make_state(near_clear_board(rng), piece), random_weights(rng)
        plain = evaluator(state, weights)._best_move_fast()[0]
        move = assert_same_move(evaluator(state, weights, unseen_piece=True))
        assert (move.score, move.input_sequence) == (plain.score, plain.input_sequence)


def test_unseen_piece_is_averaged_by_its_chance(engine):
    """Four rows lack only the right column, and the two known pieces are O: an I is worth a tetris."""
    board = np.zeros((20, 10), dtype=int)
    board[16:, :9] = 1
    o_piece = next(p for p in Tetrominoes if p.name == "o")
    ev = evaluator(make_state(board, o_piece, o_piece), Weights(tetris=1.0), unseen_piece=True)
    move, _, _ = ev._best_move_fast()
    chance = next(chance for piece, chance in ODDS_AFTER["o"] if piece.name == "i")
    assert move.score == chance * Evaluator._TETRIS_VALUE


def test_tetris_weight_counts_for_every_piece(engine):
    board = np.zeros((20, 10), dtype=int)
    board[16:, :9] = 1
    i_piece, o_piece = (next(p for p in Tetrominoes if p.name == name) for name in "io")
    for first, second in ((i_piece, o_piece), (o_piece, i_piece)):
        ev = evaluator(make_state(board, first, second), Weights(tetris=0.5), lookahead=True)
        assert assert_same_move(ev).score == 0.5 * Evaluator._TETRIS_VALUE


def test_reaction_delay_matches_reference(engine):
    """The delay also applies to the next piece and the unseen one after it."""
    rng = random.Random(8)
    changed = 0
    for i in range(12):
        board, piece, following = random_board(rng), rng.choice(Tetrominoes), rng.choice(Tetrominoes)
        weights, moves = random_weights(rng), []
        for reaction_frames in (0, 5):
            state = make_state(board, piece, following, frames_per_cell=1)
            state.reaction_frames = reaction_frames
            ev = evaluator(state, weights, lookahead=True, beam_width=3, unseen_piece=i < 2)
            moves.append(assert_same_move(ev))
        assert all(action == "noop" for action in moves[1].input_sequence[:5])
        changed += moves[0].input_sequence != moves[1].input_sequence
    assert changed


def test_lookahead_without_next_piece_matches_reference(engine):
    rng = random.Random(3)
    for piece in Tetrominoes:
        assert_same_move(evaluator(make_state(near_clear_board(rng), piece), random_weights(rng), lookahead=True))


@pytest.mark.parametrize("mode", sorted(by_mode))
def test_consecutive_moves_match_reference(engine, mode):
    """Play on from each chosen board, so errors in the updated board would accumulate."""
    rng = random.Random(4)
    pieces = [rng.choice(Tetrominoes) for _ in range(41)]
    state = make_state(np.zeros((20, 10)), pieces[0], pieces[1])
    for piece, following in zip(pieces, pieces[1:]):
        state = make_state(state.board.board, piece, following)
        ev = evaluator(state, by_mode[mode], lookahead=True, beam_width=5)
        state = assert_same_move(ev).end_state


def test_result_board_equals_one_built_from_scratch():
    """The incrementally updated columns and transitions must equal a fresh conversion."""
    rng = random.Random(5)
    for _ in range(60):
        state = make_state(near_clear_board(rng), rng.choice(Tetrominoes))
        for candidate in fast_eval.rank_candidates(state, Weights(), False, None, 10):
            rows = [[row >> c & 1 for c in range(10)] for row in candidate.board.rows]
            assert candidate.board == fast_eval.from_array(np.array(rows))


def test_board_that_already_has_a_full_row(engine):
    """Vision can report a full row mid-clear; it is cleared by the next lock."""
    board = np.zeros((20, 10), dtype=int)
    board[17] = 1
    board[18, :9] = 1
    for piece in Tetrominoes:
        assert_same_move(evaluator(make_state(board, piece, Tetrominoes[0]), by_mode["lines"], lookahead=True))


def test_weights_pickled_before_a_field_existed(engine):
    weights = Weights(holes=-1.0, roughness=-0.5)
    del weights.__dict__["burn"]
    assert_same_move(evaluator(make_state(np.zeros((20, 10)), Tetrominoes[0]), weights))


def test_memo_tables_stay_bounded(monkeypatch):
    monkeypatch.setattr(fast_eval, "_native", None)
    monkeypatch.setattr(fast_eval, "_CACHE_LIMIT", 50)
    monkeypatch.setattr(fast_eval, "_column_cache", {})
    monkeypatch.setattr(fast_eval, "_flood_cache", {})
    rng = random.Random(6)
    for _ in range(10):
        assert_same_move(evaluator(make_state(random_board(rng), rng.choice(Tetrominoes)), random_weights(rng)))
    assert len(fast_eval._column_cache) <= 50
    assert len(fast_eval._flood_cache) <= 50


def test_best_move_uses_reference_path_for_debug_and_v1(monkeypatch, capsys):
    state = make_state(np.zeros((20, 10)), Tetrominoes[0])
    monkeypatch.setattr(Evaluator, "_best_move_fast", lambda self: pytest.fail("fast path used"))
    move, _, _ = evaluator(state, by_mode["lines"]).best_move(debug=True)
    assert "holes" in move.score_parameters["values"]
    Evaluator(state, by_mode["lines"], parallel=False, scoring="v1").best_move()


@needs_rust
@pytest.mark.parametrize("make_board", [random_board, near_clear_board])
@pytest.mark.parametrize("lookahead", [False, True])
def test_rust_ranks_every_move_like_python(make_board, lookahead):
    """Whole ranking, not just the winner: scores, order, positions and button sequences."""
    rng = random.Random(7)
    for _ in range(60):
        state = make_state(
            make_board(rng),
            rng.choice(Tetrominoes),
            rng.choice([None, *Tetrominoes]),
            frames_per_cell=rng.choice([1, 2, 3, 5, 48]),
        )
        state.ms_per_keypress = rng.choice([17.0, 33.0, 44.0, 80.0])
        state.reaction_frames = rng.choice([0, 1, 5, 12])
        unseen_piece = lookahead and rng.random() < 0.3
        args = (state, random_weights(rng), lookahead, rng.choice([None, 3, 10]), rng.choice([10, 14]), unseen_piece)
        expected = fast_eval.rank_candidates(*args)
        actual, considered = fast_eval._native_rank(*args)
        assert actual == [(c.score, c.lines, c.lock.to_path()) for c in expected]
        assert considered == len(expected)


@needs_rust
def test_rust_rejects_bad_input_instead_of_crashing():
    state = make_state(np.zeros((20, 10)), Tetrominoes[0])
    state.current_piece._x = 60
    with pytest.raises(ValueError):
        fast_eval.best_move(state, Weights(), False, None, 10)
