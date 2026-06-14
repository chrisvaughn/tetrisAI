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
from tetris import Board, GameState, Tetrominoes, frames_per_cell_by_level
from tetris.constants import MS_PER_FRAME
from tetris.frame_player import step_piece
from tetris.game import score_by_number_of_lines_cleared
from vision import FCEUX_OFFSETS, Detectorist
from visualization import LiveViewer


def get_bot(bot_model, save_file=None, save_gen=None, lookahead=False, beam_width=None, scoring="v2"):
    """Create a bot instance based on the bot-model argument"""
    if bot_model == "Random":
        return RandomBot("RandomBot")
    elif bot_model == "WeightedBotLines":
        mode = "lines_lookahead" if (lookahead and not save_file) else "lines"
        weights = get_weights_from_save(mode, save_file, save_gen)
        return WeightedBot(
            weights, name="WeightedBotLines", lookahead=lookahead, beam_width=beam_width, scoring=scoring
        )
    elif bot_model == "WeightedBotScore":
        weights = get_weights_from_save("score", save_file, save_gen)
        return WeightedBot(
            weights, name="WeightedBotScore", lookahead=lookahead, beam_width=beam_width, scoring=scoring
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


def apply_frame_offset(frame_sequence, offset):
    """Shift a per-frame plan by `offset` NES frames to test gravity-phase alignment.

    Positive: prepend `offset` noop frames (delays the maneuver relative to the NES
    gravity clock). Negative: drop that many leading noop frames (advances it), never
    dropping a real input. At level 19 (frames_per_cell=2) only the parity matters, so
    testing offset 0 vs 1 covers both possible gravity phases.
    """
    if offset > 0:
        return [("noop",)] * offset + list(frame_sequence)
    seq = list(frame_sequence)
    drop = -offset
    while drop > 0 and seq and seq[0] == ("noop",):
        seq.pop(0)
        drop -= 1
    return seq


def classify_placement(planned_from, planned_end, actual):
    """Compare where a piece was planned to land vs where it actually landed.

    Diffs both the planned end board and the actual board against the shared pre-move
    baseline to isolate each one's newly-placed cells (clean when no lines cleared).
    Returns (kind, dcol, drow, n_planned, n_actual) where kind is
    match / horizontal / vertical / rotation-shape / no-data.
    """
    base = planned_from.board != 0
    pcells = set(zip(*np.nonzero((planned_end.board != 0) & ~base)))
    acells = set(zip(*np.nonzero((actual.board != 0) & ~base)))
    if not pcells or not acells:
        return ("no-data", 0, 0, len(pcells), len(acells))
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
    bot = get_bot(args.bot_model, args.save_file, args.save_gen, args.lookahead, args.beam_width, args.scoring)
    print(f"Using bot: {bot.name}")
    print(f"Bot stats: {bot.get_stats()}")
    if args.emulator:
        run_with_emulator(args, bot)
    else:
        run_in_memory(args, bot)


def run_in_memory(args, bot):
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
    first_advance = min(level * 10 + 10, max(100, level * 10 - 50))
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
            if lines >= first_advance:
                new_level = starting_level + 1 + (lines - first_advance) // 10
                if new_level != level:
                    level = new_level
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


def run_with_emulator(args, bot):
    from emulator.fceux import FCEUXEmulator

    emulator = FCEUXEmulator(args.music, args.level, args.sound, args.manual_start)
    try:
        _run_with_emulator(args, bot, emulator)
    finally:
        emulator.destroy()


def _run_with_emulator(args, bot, emulator):
    soft_drop = args.drop
    frame_sequence = []
    move_count = 0
    lines_completed = 0
    line_combos = Counter()
    piece_stats = Counter()

    gs = GameState(args.seed)
    gs.frames_per_cell = frames_per_cell_by_level.get(args.level, 2)
    detector = Detectorist(FCEUX_OFFSETS)

    expected_state: Union[GameState, None] = None
    last_move_info = None
    move_sequence_executed = False
    next_best_move, next_time_taken, next_moves_considered = None, None, None
    _diag_frame = 0
    _last_new_piece_time = time.time()
    _screen_wait_time = 0.0
    _send_time = 0.0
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
            time.sleep(0.01)
            _screen_wait_time += time.time() - _loop_start
            continue
        detector.update(screen)
        if detector.board.game_over():
            break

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
                print(
                    f"[timing] piece cycle: {cycle * 1000:.0f}ms "
                    f"(screen_wait={_screen_wait_time * 1000:.0f}ms, send={_send_time * 1000:.0f}ms)"
                )
                _last_new_piece_time = now
                _screen_wait_time = 0.0
                _send_time = 0.0
            if expected_state is not None and not gs.board.compare(expected_state.board) or next_best_move is None:
                if expected_state is not None and args.debug:
                    print("Board state not the same")
                    print(f"Last move: {last_move_info}")
                    print("Expected:")
                    expected_state.board.print()
                    print("Actual:")
                    gs.board.print()
                    print_board_diff(expected_state.board, gs.board)
                    print("\n")
                # re-plan best move with current board state
                print("Re-planning best move")
                bot.update_state(gs)
                best_move, time_taken, moves_considered = bot.get_best_move(args.debug)
            else:
                best_move, time_taken, moves_considered = (
                    next_best_move,
                    next_time_taken,
                    next_moves_considered,
                )

            move_sequence_executed = False
            emulator.drop_off()
            move_count += 1
            piece_stats[gs.current_piece.name] += 1
            frame_sequence = apply_frame_offset(best_move.to_frame_sequence(), args.frame_offset)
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
                f"translation={best_move.translation}, frames={len(frame_sequence)}"
            )
            if args.stats:
                print(
                    f"Move {move_count}: Piece: {gs.current_piece.name}, "
                    f"Considered {moves_considered} moves in {int(time_taken * 1000)} ms."
                )
                print(f"\tFrames: {len(frame_sequence)} (offset {args.frame_offset})")
            # Track lines completed if available
            if hasattr(best_move, "lines_completed") and best_move.lines_completed:
                lines = best_move.lines_completed
                line_combos[lines] += 1
                lines_completed += lines
            decision_move = best_move
        elif move_sequence_executed and next_best_move is None:
            # we can plan the next move based on the expected board state and the next piece
            next_piece = detector.detect_next_piece()
            if next_piece:
                # use best move computed with "next piece" and expected board state
                next_piece_gs = GameState()
                next_piece.set_position(6, 1)
                next_piece_gs.update(expected_state.board, next_piece, None)
                bot.update_state(next_piece_gs)
                next_best_move, next_time_taken, next_moves_considered = bot.get_best_move(args.debug)

        if frame_sequence:
            move_sequence_executed = True
            next_best_move = None
            _send_start = time.time()
            emulator.send_frame_sequence(frame_sequence)
            frame_sequence = []
            _send_time += time.time() - _send_start

        if soft_drop:
            emulator.drop_on()

        if viewer is not None:
            info = {"Move": move_count, "Lines": lines_completed}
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
        for kind in ("horizontal", "vertical", "rotation-shape", "no-data"):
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
    parser.add_argument(
        "--frame-offset",
        dest="frame_offset",
        type=int,
        default=0,
        help="shift the emulator per-frame plan by N frames to test gravity-phase sync "
        "(positive = prepend noops; at level 19 try 0 vs 1)",
    )
    parser.add_argument("--scoring", choices=["v1", "v2"], default="v2")
    parser.add_argument(
        "--lookahead", action="store_true", default=False, help="evaluate next piece for each candidate move"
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
