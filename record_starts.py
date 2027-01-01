#!/usr/bin/env python
"""Save the boards a trained genome has after a number of lines, for `train.py --start-file`."""

import argparse
import multiprocessing
import pickle
from functools import partial

import numpy as np

from tetris.constants import REACTION_FRAMES_FCEUX
from tetris.nes_rng import generate_piece_list
from train import Start, create_bot, save_starts, simulate_game


def play(seed, weights, at_lines, bot_options, reaction_frames):
    """The board when `at_lines` are cleared (up to three more), or None if the game ends before."""
    bot = create_bot("WeightedBot", weights, parallel=False, **bot_options)
    pieces = generate_piece_list(1000, seed)
    result = simulate_game(bot, pieces, max_lines=at_lines, reaction_frames=reaction_frames)
    if result["lines"] < at_lines:
        return None
    return Start(result["board"], result["lines"])


def main(args):
    # Save files are written by train.py — trusted local data only.
    with open(args.save_file, "rb") as f:
        genomes = pickle.load(f).best_for_each_generation
    best = max(genomes, key=lambda g: g.fitness)
    print(f"Playing {args.games} games with genome {best.id} (fitness {best.fitness:.0f})")
    bot_options = {"lookahead": args.lookahead, "beam_width": args.beam_width, "unseen_piece": args.unseen_piece}
    run = partial(
        play,
        weights=best.weights,
        at_lines=args.at_lines,
        bot_options=bot_options,
        reaction_frames=args.reaction_frames,
    )
    with multiprocessing.get_context("spawn").Pool(args.parallel_runners) as pool:
        results = pool.map(run, range(args.seed, args.seed + args.games), chunksize=4)
    starts = [start for start in results if start is not None]
    if not starts:
        raise SystemExit(f"No game reached {args.at_lines} lines")
    save_starts(args.output, starts)
    heights = [20 - np.argmax((start.board != 0).any(axis=1)) if start.board.any() else 0 for start in starts]
    print(f"Saved {len(starts)} boards to {args.output}, {np.mean(heights):.1f} rows high on average")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save-file", required=True, help="play with the best genome of this save file")
    parser.add_argument("--output", required=True, help="file to write, ending in .npz")
    parser.add_argument("--at-lines", type=int, default=222, help="lines before the board is saved (default: 222)")
    parser.add_argument("--games", type=int, default=1000, help="games to play (default: 1000)")
    parser.add_argument("--seed", type=int, default=0, help="seed of the first game (default: 0)")
    parser.add_argument("--lookahead", action="store_true", help="as in train.py")
    parser.add_argument("--unseen-piece", action="store_true", help="as in train.py")
    parser.add_argument("--beam-width", type=int, help="as in train.py")
    parser.add_argument(
        "--reaction-frames",
        type=int,
        default=REACTION_FRAMES_FCEUX,
        help="as in train.py (default: %(default)s, as on the emulator)",
    )
    parser.add_argument("--parallel-runners", type=int, default=8)
    main(parser.parse_args())
