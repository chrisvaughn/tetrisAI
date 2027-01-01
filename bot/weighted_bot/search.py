"""Frame-accurate placement search.

Enumerates every lock position `(rotation, x, y)` reachable from a piece's spawn
position given NES gravity (`frames_per_cell`) and realistic input cadence
(`ms_per_keypress`). This is a superset of the simple "rotate, slide, hard-drop"
placements: it also finds tucks (sliding sideways into a column after partial fall,
e.g. under an overhang) and spins (rotating into a notch mid-fall).
"""

from collections import deque
from dataclasses import dataclass
from typing import List, Optional, Tuple

from tetris.constants import MS_PER_FRAME
from tetris.state import GameState

ACTIONS = ("move_left", "move_right", "rot_cw", "rot_ccw")
SPAWN_Y = -2  # corner row where a piece appears


def input_period(ms_per_keypress: float) -> int:
    """Number of frames between input opportunities, derived from keypress timing."""
    return max(1, round(ms_per_keypress / MS_PER_FRAME))


def first_press_frame(reaction_frames: int, frames_per_cell: int, y: int) -> int:
    """Frames until the first input for a piece at row `y`, which may have been falling for a while."""
    return max(0, reaction_frames - frames_per_cell * (y - SPAWN_Y))


@dataclass(frozen=True)
class SearchNode:
    rot: int
    x: int
    y: int
    gravity_ctr: int  # frames since last gravity-forced move_down, 0..frames_per_cell-1
    input_ctr: int  # frames since last input opportunity, 0..input_period-1; negative before the first one


@dataclass(frozen=True)
class PlacementPath:
    rot: int
    x: int
    y: int
    inputs: Tuple[str, ...]  # one entry per frame: "noop"/"move_left"/"move_right"/"rot_cw"/"rot_ccw"
    total_inputs: int  # count of non-noop entries
    soft_drop_rows: int  # rows fallen by gravity after the last real input (NES soft-drop if held)


def _apply_action(
    scratch_piece, scratch_state: GameState, rot: int, x: int, y: int, action: str
) -> Optional[Tuple[int, int, int]]:
    """Return the resulting (rot, x, y) if `action` is legal from (rot, x, y), else None."""
    scratch_piece.current_shape_idx = rot
    scratch_piece._x = x + 3
    scratch_piece._y = y + 3
    if action == "move_left":
        return (rot, x - 1, y) if scratch_state.move_left_possible() else None
    if action == "move_right":
        return (rot, x + 1, y) if scratch_state.move_right_possible() else None
    if action == "rot_cw":
        new_rot = (rot + 1) % len(scratch_piece.shapes)
        return (new_rot, x, y) if scratch_state.rot_cw_possible() else None
    if action == "rot_ccw":
        new_rot = (rot - 1) % len(scratch_piece.shapes)
        return (new_rot, x, y) if scratch_state.rot_ccw_possible() else None
    raise ValueError(f"Unknown action: {action}")


def _move_down_possible(scratch_piece, scratch_state: GameState, rot: int, x: int, y: int) -> bool:
    scratch_piece.current_shape_idx = rot
    scratch_piece._x = x + 3
    scratch_piece._y = y + 3
    return scratch_state.move_down_possible()


def find_all_placements(state: GameState) -> List[PlacementPath]:
    """BFS over reachable lock states (rotation, x, y) from the current piece's spawn."""
    piece = state.current_piece
    frames_per_cell = state.frames_per_cell if state.frames_per_cell > 0 else 1
    ip = input_period(state.ms_per_keypress)

    scratch_piece = piece.clone()
    scratch_state = GameState.__new__(GameState)
    scratch_state.board = state.board
    scratch_state.current_piece = scratch_piece

    start_rot = piece.current_shape_idx
    start_x, start_y = piece.zero_based_corner_xy

    start = SearchNode(
        start_rot, start_x, start_y, 0, -first_press_frame(state.reaction_frames, frames_per_cell, start_y)
    )
    queue = deque([(start, (), start_y)])
    visited = {start}
    locked = {}

    while queue:
        node, path, last_input_y = queue.popleft()

        candidate_actions = ["noop"]
        if node.input_ctr == 0:
            candidate_actions.extend(ACTIONS)

        for action in candidate_actions:
            if action == "noop":
                new_rot, new_x, new_y = node.rot, node.x, node.y
                new_last_input_y = last_input_y
            else:
                result = _apply_action(scratch_piece, scratch_state, node.rot, node.x, node.y, action)
                if result is None:
                    continue
                new_rot, new_x, new_y = result
                new_last_input_y = new_y

            new_input_ctr = node.input_ctr + 1 if node.input_ctr < 0 else (node.input_ctr + 1) % ip
            new_gravity_ctr = node.gravity_ctr + 1

            if new_gravity_ctr == frames_per_cell:
                if not _move_down_possible(scratch_piece, scratch_state, new_rot, new_x, new_y):
                    key = (new_rot, new_x, new_y)
                    if key not in locked:
                        full_path = path + (action,)
                        total_inputs = sum(1 for a in full_path if a != "noop")
                        soft_drop_rows = new_y - new_last_input_y
                        locked[key] = PlacementPath(new_rot, new_x, new_y, full_path, total_inputs, soft_drop_rows)
                    continue
                new_y += 1
                new_gravity_ctr = 0

            child = SearchNode(new_rot, new_x, new_y, new_gravity_ctr, new_input_ctr)
            if child not in visited:
                visited.add(child)
                queue.append((child, path + (action,), new_last_input_y))

    return list(locked.values())


def apply_placement(state: GameState, placement: PlacementPath) -> None:
    """Teleport `state.current_piece` to a proven lock position and place it on the board."""
    piece = state.current_piece
    piece.current_shape_idx = placement.rot
    piece._x = placement.x + 3
    piece._y = placement.y + 3
    state.move_down()
