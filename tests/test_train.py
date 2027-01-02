"""Tests for the training games."""

import numpy as np

from bot.weighted_bot.defined_weights import by_mode
from tetris.nes_rng import generate_piece_list
from train import GenomeFitness, Start, create_bot, load_starts, save_starts, simulate_game

WEIGHTS = by_mode["lines"]


def play(**options):
    return simulate_game(create_bot("WeightedBot", WEIGHTS, parallel=False), generate_piece_list(200, 1), **options)


class SpeedRecorder:
    """A bot that notes the fall speed and reaction delay of each of its moves."""

    def __init__(self):
        self.bot = create_bot("WeightedBot", WEIGHTS, parallel=False)
        self.seen = []

    def update_state(self, state):
        self.seen.append((state.frames_per_cell, state.reaction_frames))
        self.bot.update_state(state)

    def get_best_move(self, debug):
        return self.bot.get_best_move(debug)


def test_continuing_from_a_start_is_the_same_as_playing_on():
    whole = play()
    first = play(max_lines=10)
    assert first["lines"] >= 10
    # Cells are 1 in a saved board, whatever piece they came from.
    used = (first["lines"] * 10 + np.count_nonzero(first["board"])) // 4
    rest = simulate_game(
        create_bot("WeightedBot", WEIGHTS, parallel=False),
        generate_piece_list(200, 1)[used:],
        start=Start((first["board"] != 0).astype(int), first["lines"]),
    )
    assert first["lines"] + rest["lines"] == whole["lines"]
    assert first["score"] + rest["score"] == whole["score"]
    assert np.array_equal(rest["board"] != 0, whole["board"] != 0)


def test_start_sets_the_level_and_it_goes_up_at_230_lines():
    bot = SpeedRecorder()
    start = Start(np.zeros((20, 10), dtype=int), 222)
    result = simulate_game(bot, generate_piece_list(100, 1), start=start, max_lines=15, reaction_frames=4)
    assert result["lines"] >= 15
    speeds = [frames for frames, _ in bot.seen]
    assert speeds[0] == 2 and speeds[-1] == 1
    assert speeds == sorted(speeds, reverse=True)
    assert {reaction for _, reaction in bot.seen} == {4}


def test_starts_survive_saving(tmp_path):
    board = np.zeros((20, 10), dtype=int)
    board[19, :7] = 5
    save_starts(tmp_path / "starts.npz", [Start(board, 222), Start(board * 0, 224)])
    first, second = load_starts(tmp_path / "starts.npz")
    assert np.array_equal(first.board, board != 0) and first.lines == 222
    assert not second.board.any() and second.lines == 224


def test_fitness_picks_the_start_by_seed():
    full = np.ones((20, 10), dtype=int)
    full[:, 0] = 0
    full[0:2] = 0
    starts = [Start(np.zeros((20, 10), dtype=int), 222), Start(full, 222)]  # the second is as good as lost
    fitness = GenomeFitness(
        None, "lines", "v2", "WeightedBot", max_lines=5, fitness_fraction=1.0, starts=starts, reaction_frames=4
    )
    assert fitness(WEIGHTS, seeds=(2, 4)) > fitness(WEIGHTS, seeds=(3, 5))


def test_finish_bonus_counts_only_games_that_reach_max_lines():
    def fitness(bonus, starts):
        return GenomeFitness(
            None, "score", "v2", "WeightedBot", max_lines=5, fitness_fraction=1.0, starts=starts, finish_bonus=bonus
        )(WEIGHTS, seeds=(4, 5))  # both reach 5 lines from an empty board

    full = np.ones((20, 10), dtype=int)
    full[:, 0] = 0
    full[0:2] = 0
    empty, lost = Start(np.zeros((20, 10), dtype=int), 0), Start(full, 0)
    assert fitness(1000, [empty]) == fitness(0, [empty]) + 1000
    assert fitness(1000, [empty, lost]) == fitness(0, [empty, lost]) + 500
    assert fitness(1000, [lost]) == fitness(0, [lost])
