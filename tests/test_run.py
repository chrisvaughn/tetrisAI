"""Tests for run.py (no emulator, no windows)."""

import pickle
from types import SimpleNamespace

import pytest

import run
from bot import WeightedBot, Weights, by_mode
from bot.weighted_bot.evolution import Genome, SaveState
from tetris import GameState

LINES = by_mode["lines"]
OTHER = by_mode["lines_lookahead"]


def make_bot():
    return WeightedBot(LINES, parallel=False, scoring="v2")


def test_switches_once_at_the_line_count():
    bot = make_bot()
    switch = run.get_weight_switch(bot, "lines_lookahead", None, None, 19)
    switch.update(221)
    assert bot.weights is LINES and not switch.done
    switch.update(223)  # a clear can step over 222
    assert bot.weights is OTHER and switch.done
    bot.update_weights(LINES)
    switch.update(224)
    assert bot.weights is LINES


@pytest.mark.parametrize(("starting_level", "at_lines"), [(0, 282), (18, 222), (19, 222), (29, 0)])
def test_default_switch_is_shortly_before_level_29(starting_level, at_lines):
    assert run.get_weight_switch(make_bot(), "lines_lookahead", None, None, starting_level).at_lines == at_lines
    assert run.get_weight_switch(make_bot(), "lines_lookahead", None, 50, starting_level).at_lines == 50


def test_switch_to_a_save_file(tmp_path):
    first, second = Weights(holes=-1), Weights(holes=-2)
    path = tmp_path / "save.pkl"
    path.write_bytes(pickle.dumps(SaveState([Genome(first), Genome(second)], [Genome(second)], 3)))
    for generation, weights in [(None, second), (0, first)]:
        bot = make_bot()
        run.get_weight_switch(bot, str(path), generation, 0, 19).update(0)
        assert bot.weights == weights


def test_unknown_switch_target_is_an_error():
    with pytest.raises(SystemExit, match="no-such-file"):
        run.get_weight_switch(make_bot(), "no-such-file.pkl", None, None, 19)


def test_switch_during_a_game(monkeypatch, capsys):
    monkeypatch.setattr(GameState, "display", lambda self: None)
    monkeypatch.setattr(run.cv2, "waitKey", lambda delay: -1)
    monkeypatch.setattr(run.cv2, "destroyAllWindows", lambda: None)
    bot = make_bot()
    used = []
    choose = bot.get_best_move

    def get_best_move(debug):
        # What the search really uses, not only what the bot says.
        used.append(bot._evaluator._weights)
        return choose(debug)

    monkeypatch.setattr(bot, "get_best_move", get_best_move)
    args = SimpleNamespace(seed=3, level=19, speed=0, visualize=False, stats=False)
    run.run_in_memory(args, bot, run.get_weight_switch(bot, "lines_lookahead", None, 3, 19))
    assert used[0] is LINES and used[-1] is OTHER
    assert sum(a is not b for a, b in zip(used, used[1:])) == 1
    output = capsys.readouterr().out
    assert "Switched weights at" in output and "diverged" not in output
