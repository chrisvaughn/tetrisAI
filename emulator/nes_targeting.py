"""Convert a planned placement into an NES steering target for the FCEUX bridge.

The closed-loop controller in `fceux_bridge.lua` steers the real piece toward a target
expressed in NES terms: for each row, the orientation id and pivot column ($0060) the piece
should have when it falls out of that row. This module computes that target from the engine's chosen move by
inverting the ground-truth offset tables in `nes_orientation.py`.

Platform-neutral (no macOS deps) so it's unit-testable anywhere.
"""

from tetris import Tetrominoes
from tetris.frame_player import step_piece

from .nes_orientation import NES_TYPE_TO_PYTHON, ORIENT_OFFSETS, ORIENT_TO_NES_TYPE

# Python Tetrominoes index → NES piece type (inverse of NES_TYPE_TO_PYTHON).
_PY_INDEX_TO_NES_TYPE = {py_idx: nes_type for nes_type, py_idx in NES_TYPE_TO_PYTHON.items()}


def _normalized(cells):
    """Cells (row, col) translated so the bounding-box corner is at (0, 0)."""
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    return frozenset((r - min_r, c - min_c) for r, c in cells)


def _build_py_to_nes():
    """Map each Python (piece_name, shape_idx) -> (orient_id, pivot_dx, pivot_dy).

    pivot_dx/dy are the pivot's offset from the cell bounding-box corner, so a placement
    whose cells have corner (min_row, min_col) has NES pivot
    (px = min_col - pivot_dx, py = min_row - pivot_dy).
    Asserts the round-trip for every piece/rotation so a bad table fails at import.
    """
    # NES orient_id -> (normalized shape, pivot_dx, pivot_dy)
    nes_by_shape: dict[int, dict] = {}
    for orient_id, offsets in ORIENT_OFFSETS.items():
        # offsets are (dx, dy); cells relative to pivot are (dy, dx) = (row, col)
        cells = [(dy, dx) for dx, dy in offsets]
        min_r = min(r for r, _ in cells)
        min_c = min(c for _, c in cells)
        nes_type = ORIENT_TO_NES_TYPE[orient_id]
        nes_by_shape.setdefault(nes_type, []).append(
            (orient_id, _normalized(cells), min_c, min_r)  # pivot_dx=min_c (col), pivot_dy=min_r (row)
        )

    py_to_nes: dict[tuple[str, int], tuple[int, int, int]] = {}
    for py_idx, piece in enumerate(Tetrominoes):
        nes_type = _PY_INDEX_TO_NES_TYPE[py_idx]
        for shape_idx in range(len(piece.shapes)):
            shape_cells = piece.cell_tuples_for_rotation(shape_idx)
            norm = _normalized(shape_cells)
            match = next((c for c in nes_by_shape[nes_type] if c[1] == norm), None)
            if match is None:
                raise AssertionError(f"No NES orientation matches {piece.name} shape {shape_idx}")
            orient_id, _, pivot_dx, pivot_dy = match
            py_to_nes[(piece.name, shape_idx)] = (orient_id, pivot_dx, pivot_dy)

            # Round-trip: expanding the orient offsets at the derived pivot must reproduce the cells.
            min_r = min(r for r, _ in shape_cells)
            min_c = min(c for _, c in shape_cells)
            px = min_c - pivot_dx
            py = min_r - pivot_dy
            expanded = {(py + dy, px + dx) for dx, dy in ORIENT_OFFSETS[orient_id]}
            if expanded != set(shape_cells):
                raise AssertionError(
                    f"Round-trip failed for {piece.name} shape {shape_idx}: {expanded} != {set(shape_cells)}"
                )
    return py_to_nes


PY_TO_NES = _build_py_to_nes()


def piece_to_nes(piece) -> tuple[int, int, int]:
    """A live Piece -> (orient_id, pivot_px, pivot_py) in NES coordinates."""
    px0, py0 = piece.zero_based_corner_xy
    cells = [(py0 + cy, px0 + cx) for cy, cx in piece.cell_tuples]
    orient_id, pivot_dx, pivot_dy = PY_TO_NES[(piece.name, piece.current_shape_idx)]
    min_r = min(r for r, _ in cells)
    min_c = min(c for _, c in cells)
    return orient_id, int(min_c - pivot_dx), int(min_r - pivot_dy)


def _hard_drop_corner_y(state, rot: int, corner_x: int) -> int:
    """Zero-based corner row where (rot, corner_x) lands by a straight hard drop."""
    probe = state.clone()
    pc = probe.current_piece
    pc.current_shape_idx = rot
    pc._x = corner_x + 3
    pc._y = 1  # spawn-ish (corner y = -2)
    while probe.move_down_possible():
        pc._y += 1
    return pc.zero_based_corner_xy[1]


def target_for(move, state) -> list[tuple[int, int, int]]:
    """Compute the steering waypoints for a planned move.

    `move` carries a per-frame `input_sequence` (BotMove or Move); `state` is the
    GameState the move was planned from. Waypoints are [(py_end, orient_id, px), ...]
    ascending: "while the pivot row is <= py_end, aim for this orientation and pivot
    column"; the bridge uses the first whose py_end >= the piece's row. The last one is
    the final placement, with py_end 99.

    A straight drop (final placement reachable from directly above) collapses to ONE
    waypoint: the bridge gets the piece there early and lets it fall. Any other move (a
    tuck under an overhang, a late rotation) follows the plan row by row, because both the
    slide and the rotation may only be possible at a certain height. Being driven by rows
    and not by time keeps it robust to when the target arrives.
    """
    scratch = state.clone()
    trajectory = [piece_to_nes(scratch.current_piece)]
    for _ in step_piece(scratch, [(action,) for action in move.input_sequence]):
        trajectory.append(piece_to_nes(scratch.current_piece))

    locked = scratch.current_piece
    final_oid, final_px, _ = trajectory[-1]
    final_corner_x, final_corner_y = locked.zero_based_corner_xy
    final = (99, final_oid, final_px)

    if _hard_drop_corner_y(state, locked.current_shape_idx, final_corner_x) == final_corner_y:
        return [final]

    # What the piece looks like when it falls out of each row. A frame's action comes before its
    # fall, so that is the state after the fall.
    waypoints: list[tuple[int, int, int]] = []
    for (_, _, py), (oid, px, next_py) in zip(trajectory, trajectory[1:]):
        if next_py <= py:
            continue
        if waypoints and waypoints[-1][1:] == (oid, px):
            waypoints.pop()  # same as the row above: extend that waypoint
        waypoints.append((py, oid, px))
    if waypoints and waypoints[-1][1:] == final[1:]:
        waypoints.pop()
    return [*waypoints, final]
