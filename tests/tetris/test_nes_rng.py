import json
from collections import Counter
from pathlib import Path

import pytest

from tetris import Board, GameState
from tetris.nes_rng import ODDS_AFTER, SPAWN_IDS, SPAWN_ORDER, draw, generate_piece_list, step

LOG = Path(__file__).parents[2] / "fceux" / "tetris_log.jsonl"


def names(num_pieces, seed):
    return [p.name for p in generate_piece_list(num_pieces, seed)]


def test_draw_reproduces_pieces_recorded_from_the_nes():
    """Predict each next piece in an FCEUX recording from the RNG value logged before it."""
    events = [json.loads(line) for line in LOG.read_text().splitlines()]
    pieces = [SPAWN_IDS.index(e["next_id"]) for e in events]
    # This recording has the two RNG bytes the other way round from what step() expects.
    values = [(e["prng"] & 0xFF) << 8 | e["prng"] >> 8 for e in events]
    frames = [e["frame"] for e in events]
    # Fixed for the whole recording: the draw follows the log entry by 5 frames, and the
    # game's piece counter was at 4 (mod 8) for the first draw.
    draw_delay, first_count = 5, 4

    rerolls = 0
    for i in range(len(events) - 1):
        value = values[i]
        for _ in range(draw_delay):
            value = step(value)
        piece, after = draw(value, first_count + i, pieces[i])
        assert piece == pieces[i + 1]
        rerolls += after != value
        # One step per frame from there leads to the next logged RNG value.
        for _ in range(frames[i + 1] - frames[i] - draw_delay):
            after = step(after)
        assert after == values[i + 1]
    assert rerolls == 10  # the recording covers the reroll branch too


def test_sequence_statistics():
    pieces = [name for seed in range(40) for name in names(1000, seed)]
    total = len(pieces)
    counts = Counter(pieces)
    assert all(0.125 < counts[n] / total < 0.16 for n in SPAWN_ORDER)

    follows = Counter(zip(pieces, pieces[1:]))
    repeats = sum(follows[n, n] for n in SPAWN_ORDER) / total
    assert 0.03 < repeats < 0.05
    # Any other piece can come next. The old generator allowed only 4 successors.
    for a in SPAWN_ORDER:
        for b in SPAWN_ORDER:
            if a != b:
                assert 0.12 < follows[a, b] / counts[a] < 0.23, (a, b)


def test_same_seed_same_pieces():
    assert names(200, 123) == names(200, 123)
    assert len({tuple(names(50, seed)) for seed in range(200)}) == 200


def test_unusual_seeds_give_varied_pieces():
    for seed in (0, -1, 0x10000, 2**32, 1767200000000):
        assert set(names(200, seed)) == set(SPAWN_ORDER)


def test_game_state_draws_the_same_sequence_at_spawn_position():
    state = GameState(seed=7)
    drawn = [state.select_next_piece() for _ in range(50)]
    assert [p.name for p in drawn] == names(50, 7)
    assert all(p.zero_based_corner_xy == (3, -2) for p in drawn)


def test_drawing_from_a_clone_leaves_the_original_alone():
    state = GameState(seed=7)
    state.board = Board()
    state.current_piece = state.select_next_piece()
    clone = state.clone()
    ahead = [clone.select_next_piece().name for _ in range(10)]
    assert [state.select_next_piece().name for _ in range(10)] == ahead


def test_odds_after_match_generated_pieces():
    counts = Counter()
    for seed in range(100):
        pieces = names(1000, seed)
        counts.update(zip(pieces, pieces[1:]))
    for previous, following in ODDS_AFTER.items():
        assert sum(chance for _, chance in following) == 1
        total = sum(counts[previous, piece.name] for piece, _ in following)
        for piece, chance in following:
            assert counts[previous, piece.name] / total == pytest.approx(chance, abs=0.015)
