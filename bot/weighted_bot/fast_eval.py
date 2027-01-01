"""Bitmask implementation of the v2 move evaluation (search + scoring + lookahead).

Chooses exactly the same move, score and input sequence as the reference path in
`Evaluator` (`find_all_placements` + `scoring_v2`), roughly 10x faster. The reference
path stays as the readable specification, and serves `--debug` and v1 scoring;
tests/bot/weighted_bot/test_fast_eval.py holds the two equal. Any change to
`scoring_v2` or to the placement search must be mirrored here and in rust/src/lib.rs.

`best_move` runs the Rust port of this module if it is installed (`uv sync --extra fast`),
otherwise the Python code below. Both give identical results.

Representation:
- a row mask has bit c set iff column c is filled
- a column mask has bit r set iff row r is filled (row 0 is the top)
"""

from typing import List, NamedTuple, Optional, Tuple

import numpy as np

from tetris import Board, GameState, Piece
from tetris.nes_rng import ODDS_AFTER

from .search import SPAWN_Y, PlacementPath, first_press_frame, input_period

try:
    import tetris_fast as _native
except ImportError:
    _native = None

ROWS, COLS = Board.rows, Board.columns
FULL_ROW = (1 << COLS) - 1
SPAWN_COLS = 0b1111000  # columns 3-6, see Board.spawn_zone_filled

# Spawn corner column of a piece at set_position(6, 1), 0-based; its row is search.SPAWN_Y.
SPAWN_X = 3

# In the search, x positions are bits too. Pieces can hang up to 2 columns past the left
# wall (empty shape columns), so x is offset to keep bit indices positive.
_X_OFF = 4
_ANY_X = (1 << (COLS + 2 * _X_OFF)) - 1

# Filled/empty changes along each possible row, counting the walls as filled.
_ROW_TRANSITIONS = [
    ((r ^ (r >> 1)) & (FULL_ROW >> 1)).bit_count() + (not r & 1) + (not r >> (COLS - 1) & 1) for r in range(1 << COLS)
]

_COLUMN_BITS = 1 << np.arange(COLS)

# Memo tables, per process. Few distinct entries occur in practice; the cap only guards
# against unbounded growth in very long training runs.
_CACHE_LIMIT = 200_000
_column_cache: dict = {}
_flood_cache: dict = {}

# Order matters: summing floats in the same order as scoring_v2 gives bit-identical scores.
_WEIGHT_ORDER = (
    "lines",
    "well_cells",
    "deep_well_count",
    "holes",
    "depth_weighted_holes",
    "cumulative_height",
    "roughness",
    "row_transitions",
    "relative_height",
    "absolute_height",
    "total_cells",
    "total_weighted_cells",
    "right_well",
    "burn",
    "tetris",
)

# Evaluator._TETRIS_VALUE, _UNSEEN_BEAM and _UNSEEN_WIDTH.
TETRIS_VALUE = 20
UNSEEN_BEAM = 5
UNSEEN_WIDTH = 3


class BitBoard(NamedTuple):
    rows: List[int]
    cols: List[int]
    info: List[Tuple[int, int, int, int, int]]  # _column_info of each column
    transitions: int


class Lock(NamedTuple):
    """A reachable lock position. `node` links back through the button presses."""

    rot: int
    x: int
    y: int
    node: Optional[tuple]  # (previous node, frame, action), None if nothing was pressed
    presses: int
    last_input_y: int
    frames: int

    def to_path(self) -> PlacementPath:
        inputs = ["noop"] * self.frames
        node = self.node
        while node is not None:
            node, frame, action = node
            inputs[frame] = action
        return PlacementPath(self.rot, self.x, self.y, tuple(inputs), self.presses, self.y - self.last_input_y)


class Candidate(NamedTuple):
    score: float
    lines: int
    board: BitBoard
    lock: Lock


def _column_info(col: int) -> Tuple[int, int, int, int, int]:
    """(peak row, holes, row-weighted holes, cells below peak, row-weighted cells below peak)."""
    info = _column_cache.get(col)
    if info is not None:
        return info
    if not col:
        info = (ROWS, 0, 0, 0, 0)
    else:
        peak = (col & -col).bit_length() - 1
        holes = weighted_holes = cells = weighted_cells = 0
        for r in range(peak + 1, ROWS):
            if col >> r & 1:
                cells += 1
                weighted_cells += r
            else:
                holes += 1
                weighted_holes += r
        info = (peak, holes, weighted_holes, cells, weighted_cells)
    if len(_column_cache) >= _CACHE_LIMIT:
        _column_cache.clear()
    _column_cache[col] = info
    return info


def _flood_row(reachable_above: int, empty: int) -> int:
    """Empty cells of a row reachable from the row above, spreading sideways."""
    key = reachable_above << COLS | empty
    reached = _flood_cache.get(key)
    if reached is not None:
        return reached
    reached = reachable_above & empty
    prev = -1
    while reached != prev:
        prev = reached
        reached = (reached | reached << 1 | reached >> 1) & empty
    if len(_flood_cache) >= _CACHE_LIMIT:
        _flood_cache.clear()
    _flood_cache[key] = reached
    return reached


def _piece_cells(piece: Piece) -> list:
    """(row, col) cells of every rotation of `piece`."""
    return [piece.cell_tuples_for_rotation(r) for r in range(len(piece.shapes))]


def from_array(board: np.ndarray) -> BitBoard:
    rows = []
    cols = [0] * COLS
    for r, row in enumerate(board.tolist()):
        mask = 0
        for c, cell in enumerate(row):
            if cell:
                mask |= 1 << c
                cols[c] |= 1 << r
        rows.append(mask)
    return BitBoard(rows, cols, [_column_info(c) for c in cols], sum(_ROW_TRANSITIONS[r] for r in rows))


def _burn(lines: int, height: int, danger_height: int) -> float:
    """Evaluator._burn_value, for the stack height after clearing."""
    if 0 < lines < 4 and height < danger_height:
        return lines * ((danger_height - height) / danger_height)
    return 0.0


def place_and_score(
    board: BitBoard, cells: list, x: int, y: int, weights: tuple, burn_danger_height: int
) -> Tuple[float, int, BitBoard]:
    """Lock `cells` at (x, y). Returns (v2 score without move_cost, lines cleared, resulting board)."""
    rows, cols, info = board.rows[:], board.cols[:], board.info[:]
    transitions = board.transitions
    touched_rows, touched_cols = set(), set()
    for cy, cx in cells:
        r = y + cy
        if r >= 0:  # cells above the visible board are dropped, as in place_piece_on_board
            c = x + cx
            rows[r] |= 1 << c
            cols[c] |= 1 << r
            touched_rows.add(r)
            touched_cols.add(c)

    full_rows = []
    for r in touched_rows:
        transitions += _ROW_TRANSITIONS[rows[r]] - _ROW_TRANSITIONS[board.rows[r]]
    for r, row in enumerate(rows):
        if row == FULL_ROW:
            full_rows.append(r)
    for c in touched_cols:
        info[c] = _column_info(cols[c])

    # Holes and cell counts are measured before full lines are cleared, everything else after.
    holes = weighted_holes = cells_below = weighted_cells = 0
    for _, h, wh, n, wn in info:
        holes += h
        weighted_holes += wh
        cells_below += n
        weighted_cells += wn

    lines = len(full_rows)
    covered = holes
    if lines:
        for r in full_rows:
            above = (1 << r) - 1
            below = ~((2 << r) - 1)
            cols = [(c & above) << 1 | (c & below) for c in cols]
        rows = [0] * lines + [row for row in rows if row != FULL_ROW]
        transitions += lines * _ROW_TRANSITIONS[0]  # a full row has none
        info = [_column_info(c) for c in cols]
        covered = sum([i[1] for i in info])

    peaks = [i[0] for i in info]
    top, bottom = min(peaks), max(peaks)
    height = ROWS - top
    roughness = deep_wells = well_cells = left = 0
    last = COLS - 1
    for c, peak in enumerate(peaks):
        drop_left = peak - left  # the walls count as peak row 0
        drop_right = peak - peaks[c + 1] if c < last else peak
        if c:
            roughness += abs(drop_left)
        depth = drop_left if drop_left < drop_right else drop_right
        if depth > 0:
            well_cells += depth
            if depth >= 3 and c < last:  # Board.deep_well_count skips the last column
                deep_wells += 1
        left = peak
    right_well = max(0, min(4, peaks[last] - max(peaks[:last])))

    values = (
        lines,
        well_cells,
        deep_wells,
        holes,
        weighted_holes,
        ROWS * COLS - sum(peaks),
        roughness,
        transitions,
        bottom - top,
        height,
        cells_below,
        weighted_cells,
        right_well,
        _burn(lines, height, burn_danger_height),
        TETRIS_VALUE if lines == 4 else 0,
    )
    score = 0
    for weight, value in zip(weights, values):
        score += weight * value

    if covered:  # with no covered cell, nothing can be sealed off from the top
        unreachable = 0
        reachable = FULL_ROW
        for row in rows[top:]:
            empty = row ^ FULL_ROW
            reachable = _flood_row(reachable, empty)
            unreachable += (empty ^ reachable).bit_count()
        if unreachable:
            score -= 1000 * unreachable
    if top < 2:
        spawn_blocked = (rows[0] & SPAWN_COLS).bit_count() + (rows[1] & SPAWN_COLS).bit_count()
        if spawn_blocked:
            score -= 1000 * spawn_blocked
    return score, lines, BitBoard(rows, cols, info, transitions)


def find_locks(
    rows: List[int],
    cells: list,
    rot: int,
    x: int,
    y: int,
    frames_per_cell: int,
    period: int,
    reaction_frames: int = 0,
) -> List[Lock]:
    """Every reachable lock position, in the order `find_all_placements` returns them.

    The fall rate is fixed, so the frame number alone determines y and both the gravity and
    input timers. The search therefore only tracks (rot, x) per frame. Each layer is kept in
    discovery order, which reproduces the reference BFS's choice among equally long paths.
    """
    n_rot = len(cells)
    empty = [(r ^ FULL_ROW) << _X_OFF for r in rows] + [0] * 8  # floor and walls are never empty

    def fits(at_y: int) -> list:
        """Per rotation, the mask of x positions where the piece fits with its corner at `at_y`."""
        masks = []
        for shape in cells:
            mask = _ANY_X
            for cy, cx in shape:
                if at_y + cy >= 0:
                    mask &= empty[at_y + cy] >> cx
            masks.append(mask)
        return masks

    layer = [(rot, x + _X_OFF, None, 0, y)]  # (rot, x, node, presses, last_input_y)
    fit = fits(y)
    frame = 0
    first_press = first_press_frame(reaction_frames, frames_per_cell, y)
    locks = []
    while layer:
        if frame >= first_press and (frame - first_press) % period == 0:
            expanded = []
            seen = [0] * n_rot
            for entry in layer:
                r, px, node, presses, _ = entry
                bit = 1 << px
                if not seen[r] & bit:
                    seen[r] |= bit
                    expanded.append(entry)
                free = fit[r] & ~seen[r]
                presses += 1
                if free & (bit >> 1):
                    seen[r] |= bit >> 1
                    expanded.append((r, px - 1, (node, frame, "move_left"), presses, y))
                if free & (bit << 1):
                    seen[r] |= bit << 1
                    expanded.append((r, px + 1, (node, frame, "move_right"), presses, y))
                for new_r, action in (((r + 1) % n_rot, "rot_cw"), ((r - 1) % n_rot, "rot_ccw")):
                    if fit[new_r] & bit and not seen[new_r] & bit:
                        seen[new_r] |= bit
                        expanded.append((new_r, px, (node, frame, action), presses, y))
            layer = expanded
        frame += 1
        if frame % frames_per_cell == 0:
            fit_below = fits(y + 1)
            falling = []
            for entry in layer:
                r, px, node, presses, last_input_y = entry
                if fit_below[r] >> px & 1:
                    falling.append(entry)
                else:
                    locks.append(Lock(r, px - _X_OFF, y, node, presses, last_input_y, frame))
            layer = falling
            y += 1
            fit = fit_below
    return locks


def _spawn_blocked(rows: List[int], cells: list) -> bool:
    """Same test as GameState.check_game_over for a piece in its default rotation."""
    return any(cy + SPAWN_Y >= 0 and rows[cy + SPAWN_Y] >> (cx + SPAWN_X) & 1 for cy, cx in cells)


def rank_candidates(
    state: GameState,
    weights,
    lookahead: bool,
    beam_width: Optional[int],
    burn_danger_height: int,
    unseen_piece: bool = False,
) -> List[Candidate]:
    """All considered moves for the current piece, best first (empty if it cannot lock anywhere)."""
    values = tuple(getattr(weights, name, 0.0) for name in _WEIGHT_ORDER)
    weight_of = dict(zip(_WEIGHT_ORDER, values))
    move_cost = weights.move_cost
    frames_per_cell = state.frames_per_cell if state.frames_per_cell > 0 else 1
    period = input_period(state.ms_per_keypress)

    piece = state.current_piece
    cells = _piece_cells(piece)
    start_rot = piece.current_shape_idx
    start_x, start_y = piece.zero_based_corner_xy
    board = from_array(state.board.board)

    def placements(on: BitBoard, cells: list, rot: int, x: int, y: int) -> List[Candidate]:
        moves = []
        for lock in find_locks(on.rows, cells, rot, x, y, frames_per_cell, period, state.reaction_frames):
            score, lines, after = place_and_score(on, cells[lock.rot], lock.x, lock.y, values, burn_danger_height)
            moves.append(Candidate(score + move_cost * lock.presses, lines, after, lock))
        return moves

    def spawned(on: BitBoard, cells: list, rot: int) -> List[Candidate]:
        """Every placement of a piece from the spawn position, none if it has no room to appear."""
        return [] if _spawn_blocked(on.rows, cells[rot]) else placements(on, cells, rot, SPAWN_X, SPAWN_Y)

    def events(c: Candidate) -> float:
        """Terms the board after the move no longer shows, see Evaluator._event_score."""
        height = ROWS - min(peak for peak, *_ in c.board.info)
        return (
            weight_of["lines"] * c.lines
            + weight_of["burn"] * _burn(c.lines, height, burn_danger_height)
            + weight_of["tetris"] * (TETRIS_VALUE if c.lines == 4 else 0)
            + move_cost * c.lock.presses
        )

    candidates = placements(board, cells, start_rot, start_x, start_y)

    if lookahead:
        candidates.sort(key=lambda c: c.score, reverse=True)
        if beam_width:
            candidates = candidates[:beam_width]
        if state.next_piece is not None:
            next_cells, next_rot = _piece_cells(state.next_piece), state.next_piece.default_shape_idx
            for i, candidate in enumerate(candidates):
                scores = [c.score for c in spawned(candidate.board, next_cells, next_rot)]
                if scores:  # else game over: keep the first-level score
                    candidates[i] = candidate._replace(score=events(candidate) + max(scores))

    def preference(c: Candidate):
        return (
            1 if c.lines == 4 else 0,
            c.score,
            c.lines,
            -abs(c.lock.x - start_x),
            -((c.lock.rot - start_rot) % len(cells)),
        )

    candidates.sort(key=preference, reverse=True)

    if unseen_piece and state.next_piece is not None:
        possible = [(_piece_cells(p), p.default_shape_idx, chance) for p, chance in ODDS_AFTER[state.next_piece.name]]

        def with_unseen(c: Candidate) -> float:
            """See Evaluator._unseen_piece_score."""
            seconds = spawned(c.board, next_cells, next_rot)
            seconds.sort(key=lambda s: s.score, reverse=True)
            if not seconds:
                return c.score
            totals = []
            for second in seconds[:UNSEEN_WIDTH]:
                second_events = events(second)
                mean = 0.0
                for third_cells, third_rot, chance in possible:
                    thirds = spawned(second.board, third_cells, third_rot)
                    mean += chance * max((t.score for t in thirds), default=second.score - second_events)
                totals.append(second_events + mean)
            return events(c) + max(totals)

        candidates = [c._replace(score=with_unseen(c)) for c in candidates[:UNSEEN_BEAM]]
        candidates.sort(key=preference, reverse=True)
    return candidates


def engine() -> str:
    """Which implementation `best_move` uses."""
    return "Python" if _native is None else "Rust"


def _native_rank(
    state: GameState,
    weights,
    lookahead: bool,
    beam_width: Optional[int],
    burn_danger_height: int,
    unseen_piece: bool = False,
    limit: Optional[int] = None,
) -> Tuple[List[Tuple[float, int, PlacementPath]], int]:
    """`rank_candidates` in Rust: the first `limit` moves, and how many were considered."""
    piece, following = state.current_piece, state.next_piece
    board = state.board.board
    unseen = None
    if unseen_piece and following is not None:
        possible = ODDS_AFTER[following.name]
        unseen = ([(_piece_cells(p), p.default_shape_idx, chance) for p, chance in possible], UNSEEN_BEAM, UNSEEN_WIDTH)
    ranked, considered = _native.rank_moves(
        ((board != 0) @ _COLUMN_BITS).tolist(),
        _piece_cells(piece),
        (piece.current_shape_idx, *piece.zero_based_corner_xy),
        (_piece_cells(following), following.default_shape_idx) if lookahead and following is not None else None,
        [getattr(weights, name, 0.0) for name in _WEIGHT_ORDER],
        weights.move_cost,
        state.frames_per_cell if state.frames_per_cell > 0 else 1,
        input_period(state.ms_per_keypress),
        lookahead,
        beam_width,
        burn_danger_height,
        unseen,
        limit,
        state.reaction_frames,
    )
    moves = [
        (score, lines, PlacementPath(rot, x, y, tuple(inputs), presses, y - last_input_y))
        for score, lines, rot, x, y, presses, last_input_y, inputs in ranked
    ]
    return moves, considered


def best_move(
    state: GameState,
    weights,
    lookahead: bool,
    beam_width: Optional[int],
    burn_danger_height: int,
    unseen_piece: bool = False,
) -> Tuple[float, int, PlacementPath, int]:
    """(score, lines cleared, placement, moves considered). Raises IndexError if no move exists."""
    args = (state, weights, lookahead or unseen_piece, beam_width, burn_danger_height, unseen_piece)
    if _native is not None:
        moves, considered = _native_rank(*args, limit=1)
        return *moves[0], considered
    candidates = rank_candidates(*args)
    best = candidates[0]
    return best.score, best.lines, best.lock.to_path(), len(candidates)
