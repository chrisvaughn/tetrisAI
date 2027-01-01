"""NES Tetris piece generation.

The NES steps a 16-bit LFSR once per frame, so its value has moved on by dozens of steps
between two pieces. To draw a piece it adds a per-piece counter to the LFSR's high byte and
looks up the low 3 bits. If that gives 7 (no such piece) or repeats the previous piece, it
steps the LFSR once more and draws again, accepting whatever comes out. Repeats are
therefore possible but rare: about 4%, against 14% for uniform draws.

`draw` is checked against pieces recorded from the real game in tests/tetris/test_nes_rng.py.
"""

from typing import NamedTuple, Optional, Tuple

from .pieces import Piece, Tetrominoes

# Lookup order used by the NES, and the orientation ID each piece spawns with.
SPAWN_ORDER = ("t", "j", "z", "o", "s", "l", "i")
SPAWN_IDS = (0x02, 0x07, 0x08, 0x0A, 0x0B, 0x0E, 0x12)

# Frames between two draws depend on how the game is played. Simulated games need the same
# pieces whatever the bot does, so the gap is drawn from the seed instead, over a range
# typical of level 19 (2 frames per row plus the entry delay).
MIN_FRAMES, MAX_FRAMES = 30, 70

_PIECES = {piece.name: piece for piece in Tetrominoes}


def step(value: int) -> int:
    """Advance the LFSR by one frame: 16-bit right shift, feedback from bits 1 and 9.

    From NES RAM, value = ($0017 << 8) | $0018.
    """
    return ((value >> 1 ^ value >> 9) & 1) << 15 | value >> 1


def draw(value: int, count: int, previous: Optional[int]) -> Tuple[int, int]:
    """Pick a piece the way the NES does. Returns (index into SPAWN_ORDER, new LFSR value)."""
    index = ((value >> 8) + count) & 7
    if index != 7 and index != previous:
        return index, value
    value = step(value)
    previous_id = 0 if previous is None else SPAWN_IDS[previous]
    return (((value >> 8) & 7) + previous_id) % 7, value


def _odds_after(previous: int) -> list:
    """Chance of each piece (in SPAWN_ORDER) after `previous`, for uniformly random LFSR bits."""
    in_64 = [0] * len(SPAWN_ORDER)
    for first in range(8):
        if first != 7 and first != previous:
            in_64[first] += 8
        else:
            for second in range(8):
                in_64[(second + SPAWN_IDS[previous]) % 7] += 1
    return [n / 64 for n in in_64]


# What a player can know about the piece after a visible one: each candidate and its chance.
ODDS_AFTER = {
    name: tuple((_PIECES[piece], chance) for piece, chance in zip(SPAWN_ORDER, _odds_after(i)))
    for i, name in enumerate(SPAWN_ORDER)
}


def _next_random(x: int) -> int:
    """32-bit linear congruential generator, used only for seeding and frame gaps."""
    return (x * 1664525 + 1013904223) & 0xFFFFFFFF


class PieceRng(NamedTuple):
    """Immutable generator state, so cloned game states can share it safely."""

    value: int
    count: int
    previous: Optional[int]
    gap_state: int

    @classmethod
    def from_seed(cls, seed: int) -> "PieceRng":
        x = _next_random(_next_random(seed & 0xFFFFFFFF))
        # The LFSR never leaves 0, so avoid starting there.
        return cls((x >> 16) or 1, x & 7, None, x)

    def next(self) -> Tuple[Piece, "PieceRng"]:
        """Returns the next piece, placed at the spawn position, and the generator's new state."""
        gap_state = _next_random(self.gap_state)
        value = self.value
        for _ in range(MIN_FRAMES + (gap_state >> 16) % (MAX_FRAMES - MIN_FRAMES + 1)):
            value = step(value)
        count = self.count + 1
        index, value = draw(value, count, self.previous)
        piece = _PIECES[SPAWN_ORDER[index]].clone()
        piece.set_position(6, 1)
        return piece, PieceRng(value, count, index, gap_state)


def generate_piece_list(num_pieces: int, seed: int = 0) -> list[Piece]:
    rng = PieceRng.from_seed(seed)
    pieces = []
    for _ in range(num_pieces):
        piece, rng = rng.next()
        pieces.append(piece)
    return pieces
