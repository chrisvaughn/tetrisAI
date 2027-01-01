#!/usr/bin/env python

import argparse
import os
import pickle
import time
from collections import Counter
from typing import Union

import cv2
import numpy as np

from bot import RandomBot, WeightedBot, by_mode, get_pool, shutdown_pool
from bot.weighted_bot import fast_eval
from emulator.nes_targeting import target_for
from tetris import Board, GameState, Tetrominoes, frames_per_cell_by_level
from tetris.constants import MS_PER_FRAME, REACTION_FRAMES_FCEUX
from tetris.frame_player import step_piece
from tetris.game import score_by_number_of_lines_cleared
from tetris.levels import level_after, lines_to_reach
from vision import FCEUX_OFFSETS, Detectorist
from vision.detect import LineCounter
from visualization import LiveViewer


def get_bot(
    bot_model, save_file=None, save_gen=None, lookahead=False, beam_width=None, scoring="v2", unseen_piece=False
):
    """Create a bot instance based on the bot-model argument"""
    if bot_model == "Random":
        return RandomBot("RandomBot")
    elif bot_model == "WeightedBotLines":
        mode = "lines_lookahead" if (lookahead and not save_file) else "lines"
        weights = get_weights_from_save(mode, save_file, save_gen)
        return WeightedBot(
            weights,
            name="WeightedBotLines",
            lookahead=lookahead,
            beam_width=beam_width,
            scoring=scoring,
            unseen_piece=unseen_piece,
        )
    elif bot_model == "WeightedBotScore":
        weights = get_weights_from_save("score", save_file, save_gen)
        return WeightedBot(
            weights,
            name="WeightedBotScore",
            lookahead=lookahead,
            beam_width=beam_width,
            scoring=scoring,
            unseen_piece=unseen_piece,
        )
    else:
        raise ValueError(f"Unknown bot model: {bot_model}")


def get_weights_from_save(mode, save_file=None, save_gen=None):
    """Get weights from save file or use default weights"""
    if save_file and os.path.isfile(save_file):
        with open(save_file, "rb") as f:
            saved = pickle.load(f)
            if save_gen is not None:
                g = saved.best_for_each_generation[save_gen]
                print(f"Using Genome {g.id} from generation {save_gen}")
                return g.weights
            else:
                return saved.genomes[0].weights
    print(f"Getting weights for mode: {mode}")
    return by_mode[mode]


# Switching this many lines before level 29 (about 20 pieces) leaves time to burn the stack down.
SWITCH_LINES_BEFORE_29 = 8


class WeightSwitch:
    """Gives the bot other weights, once, when enough lines are cleared."""

    def __init__(self, bot, weights, at_lines):
        self._bot = bot
        self._weights = weights
        self.at_lines = at_lines
        self.done = False

    def update(self, lines):
        if self.done or lines < self.at_lines:
            return
        self._bot.update_weights(self._weights)
        self.done = True
        print(f"Switched weights at {lines} lines")


def get_weight_switch(bot, switch_to, switch_gen, at_lines, starting_level):
    """`switch_to` is a save file or the name of built-in weights."""
    if switch_to in by_mode:
        weights = by_mode[switch_to]
    elif os.path.isfile(switch_to):
        weights = get_weights_from_save(None, switch_to, switch_gen)
    else:
        raise SystemExit(f"--switch-to: {switch_to} is neither a save file nor one of {', '.join(by_mode)}")
    if at_lines is None:
        at_lines = max(0, lines_to_reach(starting_level, 29) - SWITCH_LINES_BEFORE_29)
    return WeightSwitch(bot, weights, at_lines)


def print_board_diff(expected, actual):
    """Print a grid highlighting cells that differ between expected and actual boards.
    '.' = both empty, '#' = both filled, 'E' = expected only, 'A' = actual only."""
    print("Diff (E=expected only, A=actual only):")
    print("-" * 12)
    for ey, ay in zip(expected.board, actual.board):
        print("|", end="")
        for e, a in zip(ey, ay):
            if e and a:
                print("#", end="")
            elif e:
                print("E", end="")
            elif a:
                print("A", end="")
            else:
                print(".", end="")
        print("|")
    print("-" * 12)


def classify_placement(planned_from, planned_end, actual):
    """Compare where a piece was planned to land vs where it actually landed.

    Diffs both the planned end board and the actual board against the shared pre-move
    baseline to isolate each one's newly-placed cells (clean when no lines cleared).
    Returns (kind, dcol, drow, n_planned, n_actual) where kind is
    match / horizontal / vertical / rotation-shape / board-diff.
    """
    base = planned_from.board != 0
    pcells = set(zip(*np.nonzero((planned_end.board != 0) & ~base)))
    acells = set(zip(*np.nonzero((actual.board != 0) & ~base)))
    if not pcells or not acells:
        # The piece cleared line(s), so the per-cell diff can't isolate it. Fall back to
        # comparing the full predicted vs actual boards: equal = the placement matched.
        if np.array_equal(planned_end.board, actual.board):
            return ("match", 0, 0, len(pcells), len(acells))
        return ("board-diff", 0, 0, len(pcells), len(acells))
    if pcells == acells:
        return ("match", 0, 0, len(pcells), len(acells))

    def normalized(cells):
        r0 = min(r for r, _ in cells)
        c0 = min(c for _, c in cells)
        return frozenset((r - r0, c - c0) for r, c in cells)

    dcol = min(c for _, c in acells) - min(c for _, c in pcells)
    drow = min(r for r, _ in acells) - min(r for r, _ in pcells)
    if normalized(pcells) == normalized(acells):
        kind = "horizontal" if dcol != 0 else "vertical"
    else:
        kind = "rotation-shape"
    return (kind, dcol, drow, len(pcells), len(acells))


def print_final_stats(lines: int, piece_stats: Counter, combos: Counter):
    print(f"Lines Completed: {lines}")
    print(f"Piece Stats: Total {sum(piece_stats.values())}")
    for piece in Tetrominoes:
        print(f"\t{piece.name.upper()}: {piece_stats[piece.name]}")
    print("Line Combos:")
    for i in range(1, 5):
        print(f"\t{i}: {combos[i]}")


def main(args):
    # init evaluation pool
    get_pool()
    bot = get_bot(
        args.bot_model,
        args.save_file,
        args.save_gen,
        args.lookahead or args.unseen_piece,
        args.beam_width,
        args.scoring,
        args.unseen_piece,
    )
    print(f"Using bot: {bot.name}")
    print(f"Bot stats: {bot.get_stats()}")
    if args.bot_model != "Random":
        # Only these need the original scoring code; in-memory games ignore --debug when choosing moves.
        slow = args.scoring == "v1" or (args.debug and args.emulator)
        print(f"Move evaluation: {'Python (original, slow)' if slow else fast_eval.engine()}")
    switch = None
    if args.switch_to:
        if args.bot_model == "Random":
            raise SystemExit("--switch-to needs a weighted bot")
        switch = get_weight_switch(bot, args.switch_to, args.switch_gen, args.switch_lines, args.level)
        print(f"Switching to {args.switch_to} at {switch.at_lines} lines")
    if args.emulator:
        run_with_emulator(args, bot, switch)
    else:
        run_in_memory(args, bot, switch)


def run_in_memory(args, bot, switch=None):
    """Deterministic frame-stepped playback.

    Each piece's per-frame plan (`best_move.to_frame_sequence()`) is played through
    `step_piece`, which advances gravity and inputs in lockstep with the model the
    placement search assumed. There is no real-time gravity thread — every frame is
    rendered as it is stepped, paced by `--speed`, so tucks/spins are visible.
    """
    state = GameState(args.seed)
    state.board = Board()
    level = args.level
    starting_level = level
    state.frames_per_cell = frames_per_cell_by_level[level]
    frame_delay = (MS_PER_FRAME / 1000.0) / args.speed if args.speed > 0 else 0.0

    lines = 0
    score = 0
    move_count = 0
    piece_stats = Counter()
    line_combos = Counter()
    viewer = LiveViewer(window_name="Bot View") if args.visualize else None

    cp = state.select_next_piece()
    next_p = state.select_next_piece()
    next_p.set_position(6, 1)
    state.update(state.board, cp, next_p)

    quit_requested = False
    while not quit_requested:
        move_count += 1
        piece_stats[cp.name] += 1
        if switch is not None:
            switch.update(lines)
        bot.update_state(state)
        best_move, time_taken, moves_considered = bot.get_best_move(debug=False)
        if args.stats:
            print(
                f"Move {move_count}: Piece: {cp.name}, "
                f"Considered {moves_considered} moves in {int(time_taken * 1000)} ms."
            )
            print(f"\tFrames: {len(best_move.input_sequence)}")

        for locked in step_piece(state, best_move.to_frame_sequence()):
            state.display()
            if cv2.waitKey(1) & 0xFF == ord("q"):
                quit_requested = True
                break
            if viewer is not None:
                info = {"Move": move_count, "Lines": lines, "Piece": cp.name}
                if not viewer.update(state, best_move, info=info):
                    quit_requested = True
                    break
            if frame_delay > 0:
                time.sleep(frame_delay)
            if locked:
                break
        if quit_requested:
            break

        cleared = state.check_full_lines()
        if not state.board.compare(best_move.end_state.board):
            print("WARNING: playback diverged from predicted end_state")
        if cleared > 0:
            lines += cleared
            level = level_after(starting_level, lines)
            state.frames_per_cell = frames_per_cell_by_level.get(level, 1)
            if cleared <= len(score_by_number_of_lines_cleared):
                score += score_by_number_of_lines_cleared[cleared - 1] * (level + 1)
            line_combos[cleared] += 1

        if state.check_game_over(next_p):
            break
        cp = next_p
        next_p = state.select_next_piece()
        next_p.set_position(6, 1)
        state.update(state.board, cp, next_p)

    if viewer is not None:
        viewer.close()
    cv2.destroyAllWindows()
    print("Game Over")
    print_final_stats(lines, piece_stats, line_combos)


def run_with_emulator(args, bot, switch=None):
    from emulator.fceux import FCEUXEmulator

    emulator = FCEUXEmulator(args.music, args.level, args.sound, args.manual_start)
    try:
        _run_with_emulator(args, bot, emulator, switch)
    finally:
        emulator.destroy()


def _run_with_emulator(args, bot, emulator, switch=None):
    move_count = 0
    lines_completed = 0
    line_combos = Counter()
    piece_stats = Counter()

    gs = GameState(args.seed)
    level = args.level
    gs.frames_per_cell = frames_per_cell_by_level.get(level, 1)
    gs.reaction_frames = REACTION_FRAMES_FCEUX
    detector = Detectorist(FCEUX_OFFSETS)
    line_counter = LineCounter()

    expected_state: Union[GameState, None] = None
    last_move_info = None
    _diag_frame = 0
    _last_new_piece_time = time.time()
    _screen_wait_time = 0.0
    viewer = LiveViewer(window_name="Bot View") if args.visualize else None
    decision_move = None
    # --diag: compare each piece's planned landing vs where it actually landed.
    diag_planned_from = None  # board the previous move planned from (baseline)
    diag_planned_end = None  # planned result board
    diag_start = None  # (name, rot, x, y) detected at plan time
    diag_counts = Counter()
    diag_total = 0
    while True:
        _loop_start = time.time()
        screen = emulator.get_latest_image()
        if screen is None:
            _screen_wait_time += time.time() - _loop_start
            continue
        detector.update(screen)
        if detector.board.game_over():
            break
        # Read on every picture, so that a change is already known when the next piece appears.
        shown_level, shown_lines = detector.detect_level(), detector.detect_lines()

        if args.debug:
            _diag_frame += 1
            if _diag_frame % 30 == 1:
                piece_name = detector.current_piece.name if detector.current_piece else "None"
                print(f"[diag] frame={_diag_frame} current_piece={piece_name} gs.current_piece={gs.current_piece}")

        gs.update(detector.board, detector.current_piece, detector.next_piece)
        if gs.new_piece():
            if args.diag and diag_planned_from is not None:
                kind, dcol, drow, npc, nac = classify_placement(diag_planned_from, diag_planned_end, gs.board)
                diag_counts[kind] += 1
                diag_total += 1
                name, srot, sx, sy = diag_start
                print(
                    f"[diag] piece={name} start=(rot={srot},x={sx},y={sy}) -> {kind.upper()}"
                    + ("" if kind == "match" else f" dcol={dcol:+d} drow={drow:+d}")
                    + ("" if npc == nac == 4 else f"  [cells planned={npc} actual={nac}]")
                )
            if args.debug:
                now = time.time()
                cycle = now - _last_new_piece_time
                print(f"[timing] piece cycle: {cycle * 1000:.0f}ms (screen_wait={_screen_wait_time * 1000:.0f}ms)")
                _last_new_piece_time = now
                _screen_wait_time = 0.0
            if expected_state is not None and not gs.board.compare(expected_state.board) and args.debug:
                print("Board state not the same")
                print(f"Last move: {last_move_info}")
                print("Expected:")
                expected_state.board.print()
                print("Actual:")
                gs.board.print()
                print_board_diff(expected_state.board, gs.board)
                print("\n")
            # The level only goes up, and the game shows nonsense after 29. The first piece also corrects
            # a game that was started by hand on another level.
            if shown_level is not None and (shown_level > level or (move_count == 0 and shown_level != level)):
                level = shown_level
                gs.frames_per_cell = frames_per_cell_by_level.get(level, 1)
                print(f"Level {level}")
            line_counter.update(shown_lines)
            if switch is not None:
                switch.update(line_counter.lines)
            # Only needed here: the preview changes when a new piece appears.
            gs.next_piece = detector.detect_next_piece()
            # Plan from the current detected state. The search leaves out placements that can only be
            # reached by pressing before the target arrives (gs.reaction_frames).
            bot.update_state(gs)
            best_move, time_taken, moves_considered = bot.get_best_move(args.debug)

            emulator.drop_off()
            move_count += 1
            piece_stats[gs.current_piece.name] += 1
            # Compute the NES steering target and hand it to the bridge (buffered; the bridge
            # adopts it the moment the piece is controllable and steers via RAM feedback).
            waypoints = target_for(best_move, gs)
            emulator.send_target(gs.frames_per_cell, waypoints)
            # Use the end state from the bot move
            expected_state = best_move.end_state.clone() if best_move.end_state else gs.clone()
            if args.diag:
                cp = gs.current_piece
                px, py = cp.zero_based_corner_xy
                diag_start = (cp.name, cp.current_shape_idx, px, py)
                diag_planned_from = gs.board.clone()
                diag_planned_end = expected_state.board.clone()
                detected_cells = int((gs.board.board != 0).sum())
                end_cells = int((expected_state.board.board != 0).sum())
                print(f"[diag] plan: detected_board_cells={detected_cells} end_state_cells={end_cells} piece={cp.name}")
                if move_count <= 2:
                    print("[diag] detected board at plan time:")
                    gs.board.print()
                    print("[diag] planned end_state board:")
                    expected_state.board.print()
            last_move_info = (
                f"piece={gs.current_piece.name}, rotations={best_move.rotations}, "
                f"translation={best_move.translation}, target={waypoints}"
            )
            if args.stats:
                print(
                    f"Move {move_count}: Piece: {gs.current_piece.name}, "
                    f"Considered {moves_considered} moves in {int(time_taken * 1000)} ms."
                )
                print(f"\tTarget (row, orientation, column): {waypoints}")
                print(f"\tOn screen: level {shown_level}, lines {line_counter.lines}")
            # Track lines completed if available
            if hasattr(best_move, "lines_completed") and best_move.lines_completed:
                lines = best_move.lines_completed
                line_combos[lines] += 1
                lines_completed += lines
            decision_move = best_move

        if viewer is not None:
            info = {"Move": move_count, "Lines": line_counter.lines, "Level": level}
            if not viewer.update(gs, decision_move, info=info):
                break
            decision_move = None

    if viewer is not None:
        viewer.close()
    print("Game Over")
    print_final_stats(lines_completed, piece_stats, line_combos)
    if args.diag and diag_total:
        print("\n=== Placement diagnostics (planned vs actual landing) ===")
        match = diag_counts.get("match", 0)
        print(f"Pieces compared: {diag_total}  |  landed as planned: {match} ({100 * match / diag_total:.0f}%)")
        for kind in ("horizontal", "vertical", "rotation-shape", "board-diff"):
            if diag_counts.get(kind):
                print(f"  {kind:14}: {diag_counts[kind]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="run tetris bot")
    parser.add_argument("--emulator", action="store_true", default=False, help="run with emulator (FCEUX)")
    parser.add_argument(
        "--manual-start",
        dest="manual_start",
        action="store_true",
        default=False,
        help="skip automated menu navigation; start the game yourself then press Enter",
    )
    parser.add_argument("--stats", action="store_true", default=False, help="print move stats display")
    parser.add_argument(
        "--seed",
        default=int(time.time() * 100000),
        type=int,
        help="rng seed for non-emulator",
    )
    parser.add_argument(
        "--save-file",
        help="use weights from save file if present",
    )
    parser.add_argument(
        "--save-gen",
        type=int,
        help="use weights from specified generation in save file",
    )
    parser.add_argument(
        "--switch-to",
        metavar="WEIGHTS",
        help="change to these weights shortly before level 29: a save file, or built-in weights like lines_lookahead",
    )
    parser.add_argument(
        "--switch-gen",
        type=int,
        help="use weights from specified generation in the --switch-to save file",
    )
    parser.add_argument(
        "--switch-lines",
        type=int,
        help=f"lines at which to switch (default: {SWITCH_LINES_BEFORE_29} before level 29, 222 from level 19)",
    )
    parser.add_argument(
        "--drop",
        action="store_true",
        default=False,
        help="soft drop pieces",
    )
    parser.add_argument("--sound", action="store_true", default=False, help="enable all sounds")
    parser.add_argument("--music", action="store_true", default=False, help="play music")
    parser.add_argument("--level", default=19, type=int, help="level to start at")
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="in-memory playback speed multiplier (1.0 = real NES frame rate, 0 = uncapped)",
    )
    parser.add_argument(
        "--bot-model",
        default="WeightedBotLines",
        choices=["Random", "WeightedBotLines", "WeightedBotScore"],
        help="bot model to use",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        default=False,
        help="enable debug info to be logged",
    )
    parser.add_argument(
        "--diag",
        action="store_true",
        default=False,
        help="emulator: log each piece's planned vs actual landing and a miss-type summary",
    )
    parser.add_argument("--scoring", choices=["v1", "v2"], default="v2")
    parser.add_argument(
        "--lookahead", action="store_true", default=False, help="evaluate next piece for each candidate move"
    )
    parser.add_argument(
        "--unseen-piece",
        dest="unseen_piece",
        action="store_true",
        default=False,
        help="also average over the unseen piece after the next, weighted by its NES odds (implies --lookahead)",
    )
    parser.add_argument(
        "--beam-width",
        dest="beam_width",
        type=int,
        default=None,
        help="limit lookahead to top-N level-1 candidates (default: all)",
    )
    parser.add_argument(
        "--visualize",
        action="store_true",
        default=False,
        help="show a live view of the bot's board state and planned move",
    )

    args = parser.parse_args()
    try:
        main(args)
    except KeyboardInterrupt:
        print("\nInterrupted")
    finally:
        shutdown_pool()
