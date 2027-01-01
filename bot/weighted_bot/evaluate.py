import time
from dataclasses import dataclass, field
from typing import List, Tuple, Union

from tetris import MS_PER_FRAME, GameState, InvalidMove, Piece
from tetris.nes_rng import ODDS_AFTER

from . import fast_eval
from .evaluation_pool import get_pool
from .search import PlacementPath, apply_placement, find_all_placements


@dataclass
class Weights:
    holes: float = 0
    depth_weighted_holes: float = 0
    roughness: float = 0
    lines: float = 0
    relative_height: float = 0
    absolute_height: float = 0
    cumulative_height: float = 0
    well_count: float = 0
    well_cells: float = 0
    deep_well_count: float = 0
    total_cells: float = 0
    total_weighted_cells: float = 0
    row_transitions: float = 0
    right_well: float = 0
    burn: float = 0
    tetris: float = 0
    move_cost: float = 0


@dataclass
class Move:
    rotations: int
    translation: int
    score: float
    score_parameters: dict
    final_state: Union[GameState, None]
    lines_completed: int
    end_state: GameState
    soft_drop_rows: int = 0
    input_sequence: Tuple[str, ...] = field(default_factory=tuple)

    def to_sequence(self) -> List[Tuple[str]]:
        rotations = []
        translations = []

        if self.rotations == 3:
            rotations.append("rot_ccw")
        else:
            for i in range(self.rotations):
                rotations.append("rot_cw")
        if self.translation < 0:
            for _ in range(abs(self.translation)):
                translations.append("move_left")
        if self.translation > 0:
            for _ in range(abs(self.translation)):
                translations.append("move_right")
        seq = [(r,) for r in rotations] + [(t,) for t in translations]
        if not seq:
            seq.append(("noop",))
        return seq

    def to_frame_sequence(self) -> List[Tuple[str]]:
        """One entry per frame (including "noop" waits), from the placement search."""
        return [(a,) for a in self.input_sequence]


def execute_move(state: GameState, rot: int, trans: int) -> int:
    """Apply rotation/translation then drop the piece straight down to lock.

    Returns the number of rows the piece fell during that final straight drop —
    the row count that would be awarded as soft-drop score in NES Tetris if the
    player held down continuously into the lock (the rotation/translation above
    represents positioning, and this drop is the final, unshifted "move down").
    """
    # Simulate piece falling while the player executes the move sequence.
    # rot=3 maps to 1 CCW keypress in practice (see BotMove.to_sequence).
    if state.frames_per_cell > 0:
        effective_rotations = 1 if rot == 3 else rot
        keypresses = effective_rotations + abs(trans)
        ms_per_row = state.frames_per_cell * MS_PER_FRAME
        rows_to_drop = int(keypresses * state.ms_per_keypress / ms_per_row)
        for _ in range(rows_to_drop):
            if not state.move_down_possible():
                break
            state.current_piece.move_down()

    if rot > 0 and not state.rot_cw(rot):
        raise InvalidMove(state.current_piece)
    if trans < 0 and not state.move_left(abs(trans)):
        raise InvalidMove(state.current_piece)
    if trans > 0 and not state.move_right(trans):
        raise InvalidMove(state.current_piece)

    # Fast drop: compute exact landing row from column peaks. Cells still
    # above the visible board (negative row) must be included too, since
    # they can be the ones that limit how far the piece can fall.
    px, py = state.current_piece.zero_based_corner_xy
    peaks = state.board._get_peaks()
    drop = min(int(peaks[px + cx]) - (py + cy) - 1 for cy, cx in state.current_piece.cell_tuples)
    drop = max(0, drop)
    if drop > 0:
        state.current_piece.move_down(drop)
    while state.move_down_possible():
        state.move_down()
    state.move_down()
    return drop


class Evaluator:
    def __init__(
        self,
        state: GameState,
        weights: Weights,
        parallel: bool = True,
        scoring: str = "v1",
        lookahead: bool = False,
        beam_width: int = None,
        unseen_piece: bool = False,
    ):
        """`unseen_piece` also averages over the piece after the next one, and implies `lookahead`."""
        self._initial_state = state
        self._weights = weights
        self.parallel = parallel
        self._lookahead = lookahead or unseen_piece
        self._unseen_piece = unseen_piece
        self._beam_width = beam_width
        self._scoring = scoring
        if scoring == "v1":
            self.scoring_func = self.scoring_v1
        elif scoring == "v2":
            self.scoring_func = self.scoring_v2
        else:
            raise ValueError(f"Invalid scoring function {scoring}")

    def update_state(self, state: GameState):
        self._initial_state = state

    def update_weights(self, weights: Weights):
        self._weights = weights

    def execute_and_score(self, placement: PlacementPath) -> Move:
        state = self._initial_state.clone()
        apply_placement(state, placement)

        score, parameters = self.scoring_func(state)
        score += self._weights.move_cost * placement.total_inputs
        parameters["values"]["move_cost"] = placement.total_inputs

        piece = self._initial_state.current_piece
        start_x, _ = piece.zero_based_corner_xy
        net_rot = (placement.rot - piece.current_shape_idx) % len(piece.shapes)
        net_trans = placement.x - start_x

        return Move(
            net_rot,
            net_trans,
            score,
            parameters,
            None,
            parameters["values"]["lines"],
            state,
            placement.soft_drop_rows,
            placement.inputs,
        )

    def scoring_v1(self, state: GameState) -> Tuple[float, dict]:
        holes, depth_weighted = state.count_holes()
        values = {
            "holes": holes,
            "depth_weighted_holes": depth_weighted,
            "roughness": state.roughness(),
            "lines": state.check_full_lines(),
            "relative_height": state.relative_height(),
            "absolute_height": state.absolute_height(),
            "cumulative_height": state.cumulative_height(),
            "well_count": state.deep_well_count(),
        }
        score = 0
        for k in values.keys():
            score += getattr(self._weights, k) * values[k]
        unreachable = state.unreachable_cells()
        if unreachable > 0:
            score -= 1000 * unreachable
        spawn_blocked = state.spawn_zone_filled()
        if spawn_blocked > 0:
            score -= 1000 * spawn_blocked
        return score, {"values": values, "weights": self._weights}

    # Stack height (tallest column, 0-20) at/above which clearing 1-3 lines is treated
    # as survival rather than a wasted well — no burn penalty applies in this zone.
    # Lowered 14 -> 10 after hardware testing: at 14 the gate opened too late (only 6 rows
    # from the top), so the strongly-burn-penalized champion would top out in I-piece
    # droughts rather than survival-clear. 10 gives ~10 rows of headroom to recover.
    _BURN_DANGER_HEIGHT = 10

    # Feature value of a tetris. Evolved weights start in -1..1 and move in steps of up to 0.4,
    # while useful tetris bonuses are 15 points or more.
    _TETRIS_VALUE = 20

    # With unseen_piece: how many of the best moves are judged by averaging over the unseen piece,
    # and how many placements of the next piece are tried for each.
    _UNSEEN_BEAM = 5
    _UNSEEN_WIDTH = 3

    @staticmethod
    def _burn_value(lines: int, state: GameState) -> float:
        """Magnitude of a "burn": clearing 1-3 lines instead of saving the well for a
        Tetris. 0 for no clear and for a Tetris (4 lines). For a 1-3 line clear it is
        the number of lines burned, scaled DOWN as the post-clear stack nears the danger
        zone (clearing to survive a tall board must not be punished). Pair with a negative
        weight so the bot only opens its well for a Tetris while it still has room.
        """
        if lines <= 0 or lines >= 4:
            return 0.0
        height = state.absolute_height()
        if height >= Evaluator._BURN_DANGER_HEIGHT:
            return 0.0
        safety = (Evaluator._BURN_DANGER_HEIGHT - height) / Evaluator._BURN_DANGER_HEIGHT
        return lines * safety

    def scoring_v2(self, state: GameState) -> Tuple[float, dict]:
        # Mirrored by place_and_score in fast_eval.py and rust/src/lib.rs; change all three together.
        holes, depth_weighted = state.count_holes()
        cells, weighted_cells = state.count_cells()
        lines = state.check_full_lines()
        values = {
            "lines": lines,
            "well_cells": state.well_cells(),
            "deep_well_count": state.deep_well_count(),
            "holes": holes,
            "depth_weighted_holes": depth_weighted,
            "cumulative_height": state.cumulative_height(),
            "roughness": state.roughness(),
            "row_transitions": state.row_transitions(),
            "relative_height": state.relative_height(),
            "absolute_height": state.absolute_height(),
            "total_cells": cells,
            "total_weighted_cells": weighted_cells,
            "right_well": state.right_well(),
            "burn": self._burn_value(lines, state),
            "tetris": self._TETRIS_VALUE if lines == 4 else 0,
        }
        score = 0
        for k in values.keys():
            # getattr default keeps older saved genomes (pickled before a weight existed) working.
            score += getattr(self._weights, k, 0.0) * values[k]
        unreachable = state.unreachable_cells()
        if unreachable > 0:
            score -= 1000 * unreachable
        spawn_blocked = state.spawn_zone_filled()
        if spawn_blocked > 0:
            score -= 1000 * spawn_blocked
        return score, {"values": values, "weights": self._weights}

    def evaluate_all_moves(self) -> List[Move]:
        placements = find_all_placements(self._initial_state)

        if self.parallel:
            return list(get_pool().imap_unordered(self.execute_and_score, placements))
        return [self.execute_and_score(p) for p in placements]

    def _event_score(self, move: Move) -> float:
        """The part of a move's score that its end board no longer shows: what it cleared and cost."""
        values = move.score_parameters["values"]
        return (
            self._weights.lines * values["lines"]
            + getattr(self._weights, "burn", 0.0) * values.get("burn", 0.0)
            + getattr(self._weights, "tetris", 0.0) * values.get("tetris", 0.0)
            + self._weights.move_cost * values["move_cost"]
        )

    def _best_lookahead_score(self, move: Move) -> float:
        """Score of `move` followed by the best placement of the next piece.

        The final board already reflects both moves, so board terms count once, from there.
        The first move's events (see _event_score) must be added or they would be lost.
        """
        state = move.end_state.clone()
        # end_state already has lines cleared (scoring_func calls check_full_lines).
        # If game is over or next piece unknown, fall back to the level-1 score.
        if state.next_piece is None or state.check_game_over():
            return move.score
        # Normalize next piece to spawn position/rotation regardless of detection source.
        next_p = state.next_piece.clone()
        next_p.set_position(6, 1)
        next_p.current_shape_idx = next_p.default_shape_idx
        state.current_piece = next_p
        state.next_piece = None
        best = float("-inf")
        for placement in find_all_placements(state):
            s = state.clone()
            apply_placement(s, placement)
            score2, _ = self.scoring_func(s)
            score2 += self._weights.move_cost * placement.total_inputs
            if score2 > best:
                best = score2
        return self._event_score(move) + best if best > float("-inf") else move.score

    def _spawned_moves(self, state: GameState, piece: Piece) -> List[Move]:
        """Every placement of `piece` on the board of `state`, none if it has no room to appear."""
        if state.check_game_over(piece):
            return []
        state = state.clone()
        state.current_piece = piece.clone()
        state.current_piece.set_position(6, 1)
        state.current_piece.current_shape_idx = piece.default_shape_idx
        return Evaluator(state, self._weights, parallel=False, scoring=self._scoring).evaluate_all_moves()

    def _unseen_piece_score(self, move: Move) -> float:
        """Score of `move`, the next piece, and the average over what may follow.

        The piece after the next is unknown, so each possibility is placed as well as it can be
        and weighted by its chance. Events of the first two moves are added, as in
        _best_lookahead_score.
        """
        following = move.end_state.next_piece
        seconds = sorted(self._spawned_moves(move.end_state, following), key=lambda m: m.score, reverse=True)
        if not seconds:
            return move.score
        values = []
        for second in seconds[: self._UNSEEN_WIDTH]:
            events = self._event_score(second)
            mean = 0.0
            for piece, chance in ODDS_AFTER[following.name]:
                thirds = self._spawned_moves(second.end_state, piece)
                # Without room for the piece, the board stays as it is.
                mean += chance * max((m.score for m in thirds), default=second.score - events)
            values.append(events + mean)
        return self._event_score(move) + max(values)

    def best_move(self, debug=False) -> Tuple[Move, float, int]:
        # Debug output needs the per-feature values, which only the reference path records.
        if self._scoring == "v2" and not debug:
            return self._best_move_fast()
        return self._best_move_reference(debug)

    def _best_move_fast(self) -> Tuple[Move, float, int]:
        """Same result as `_best_move_reference` for v2 scoring, without `score_parameters`."""
        start = time.time()
        initial = self._initial_state
        score, lines, placement, considered = fast_eval.best_move(
            initial, self._weights, self._lookahead, self._beam_width, self._BURN_DANGER_HEIGHT, self._unseen_piece
        )
        end_state = initial.clone()
        apply_placement(end_state, placement)
        end_state.check_full_lines()
        piece = initial.current_piece
        move = Move(
            (placement.rot - piece.current_shape_idx) % len(piece.shapes),
            placement.x - piece.zero_based_corner_xy[0],
            score,
            {},
            None,
            lines,
            end_state,
            placement.soft_drop_rows,
            placement.inputs,
        )
        return move, time.time() - start, considered

    def _best_move_reference(self, debug=False) -> Tuple[Move, float, int]:
        start = time.time()
        candidates = self.evaluate_all_moves()

        if self._lookahead and candidates:
            candidates.sort(key=lambda m: m.score, reverse=True)
            beam = candidates[: self._beam_width] if self._beam_width else candidates
            for move in beam:
                move.score = self._best_lookahead_score(move)
            candidates = beam

        def preference(x: Move):
            return (
                1 if x.lines_completed == 4 else 0,
                x.score,
                x.lines_completed,
                -abs(x.translation),
                -x.rotations,
            )

        all_moves = sorted(candidates, key=preference, reverse=True)
        if self._unseen_piece and self._initial_state.next_piece is not None:
            all_moves = all_moves[: self._UNSEEN_BEAM]
            for move in all_moves:
                move.score = self._unseen_piece_score(move)
            all_moves.sort(key=preference, reverse=True)
        if debug:
            print(all_moves)
        best_move = all_moves[0]
        end = time.time()
        return best_move, end - start, len(all_moves)
