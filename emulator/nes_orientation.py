"""NES Tetris orientation tables (meatfighter ROM data, $8A9C).

Ground-truth mapping between NES piece state and board cells, validated by
`fceux/compare_log.py` against real NES RAM. Kept in this dependency-free module so
both the log-comparison tool and the live targeting code (`nes_targeting.py`) share
one source of truth. Platform-neutral — safe to import anywhere (no macOS deps).

NES orientation IDs (0x00-0x12, per ROM table at $8A9C):
  T: 0-3    J: 4-7    Z: 8-9    O: 10
  S: 11-12  L: 13-16  I: 17-18   (0x13 = 19 = I-vertical sentinel)
"""

# NES orientation ID → list of (dx, dy) cell offsets from the pivot stored in $0060/$0061.
# A piece at pivot (px, py) occupies board cells {(py + dy, px + dx)}.
ORIENT_OFFSETS: dict[int, list[tuple[int, int]]] = {
    0: [(-1, 0), (0, 0), (1, 0), (0, -1)],  # T up
    1: [(0, -1), (0, 0), (1, 0), (0, 1)],  # T right
    2: [(-1, 0), (0, 0), (1, 0), (0, 1)],  # T down  (spawn)
    3: [(0, -1), (-1, 0), (0, 0), (0, 1)],  # T left
    4: [(0, -1), (0, 0), (-1, 1), (0, 1)],  # J left
    5: [(-1, -1), (-1, 0), (0, 0), (1, 0)],  # J up
    6: [(0, -1), (1, -1), (0, 0), (0, 1)],  # J right
    7: [(-1, 0), (0, 0), (1, 0), (1, 1)],  # J down  (spawn)
    8: [(-1, 0), (0, 0), (0, 1), (1, 1)],  # Z horizontal (spawn)
    9: [(1, -1), (0, 0), (1, 0), (0, 1)],  # Z vertical
    10: [(-1, 0), (0, 0), (-1, 1), (0, 1)],  # O        (spawn, only orientation)
    11: [(0, 0), (1, 0), (-1, 1), (0, 1)],  # S horizontal (spawn)
    12: [(0, -1), (0, 0), (1, 0), (1, 1)],  # S vertical
    13: [(0, -1), (0, 0), (0, 1), (1, 1)],  # L right
    14: [(-1, 0), (0, 0), (1, 0), (-1, 1)],  # L down  (spawn)
    15: [(-1, -1), (0, -1), (0, 0), (0, 1)],  # L left
    16: [(1, -1), (-1, 0), (0, 0), (1, 0)],  # L up
    17: [(0, -2), (0, -1), (0, 0), (0, 1)],  # I vertical
    18: [(-2, 0), (-1, 0), (0, 0), (1, 0)],  # I horizontal (spawn)
    19: [(0, -2), (0, -1), (0, 0), (0, 1)],  # I vertical (sentinel 0x13, same as 17)
}

# NES orientation ID → NES piece type (0-6)
ORIENT_TO_NES_TYPE: dict[int, int] = {
    **{k: 0 for k in range(0, 4)},  # T
    **{k: 1 for k in range(4, 8)},  # J
    **{k: 2 for k in range(8, 10)},  # Z
    10: 3,  # O
    **{k: 4 for k in range(11, 13)},  # S
    **{k: 5 for k in range(13, 17)},  # L
    **{k: 6 for k in range(17, 20)},  # I  (incl. sentinel 19)
}

# NES piece type → Python Tetrominoes index.  T→t J→j Z→z O→o S→s L→l I→i
NES_TYPE_TO_PYTHON: dict[int, int] = {0: 5, 1: 2, 2: 6, 3: 3, 4: 4, 5: 1, 6: 0}
