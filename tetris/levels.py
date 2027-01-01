"""When the level goes up, as on the NES."""


def _first_advance(starting_level: int) -> int:
    """Lines at which the game leaves the level it began at; after that it is every 10 lines."""
    return min(starting_level * 10 + 10, max(100, starting_level * 10 - 50))


def level_after(starting_level: int, lines: int) -> int:
    first_advance = _first_advance(starting_level)
    if lines < first_advance:
        return starting_level
    return starting_level + 1 + (lines - first_advance) // 10


def lines_to_reach(starting_level: int, level: int) -> int:
    """Lines cleared when `level` begins."""
    if level <= starting_level:
        return 0
    return _first_advance(starting_level) + (level - starting_level - 1) * 10
