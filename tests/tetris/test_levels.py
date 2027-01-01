import pytest

from tetris.levels import level_after, lines_to_reach


@pytest.mark.parametrize(
    ("start", "lines", "level"),
    [(0, 9, 0), (0, 10, 1), (18, 129, 18), (18, 130, 19), (19, 139, 19), (19, 140, 20), (19, 229, 28), (19, 230, 29)],
)
def test_level_after(start, lines, level):
    assert level_after(start, lines) == level


@pytest.mark.parametrize("start", range(29))
def test_lines_to_reach_is_where_the_level_begins(start):
    lines = lines_to_reach(start, 29)
    assert level_after(start, lines - 1) == 28
    assert level_after(start, lines) == 29


def test_lines_to_reach_a_level_already_reached():
    assert lines_to_reach(29, 29) == 0
