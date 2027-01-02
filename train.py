#!/usr/bin/env python
import argparse
import os
import pickle
from random import randrange
from typing import NamedTuple

import numpy as np

from bot import GA, RandomBot, WeightedBot, Weights
from bot.weighted_bot import fast_eval
from bot.weighted_bot.defined_weights import by_mode as defined_weights_by_mode
from bot.weighted_bot.evolution import GameSeeds
from tetris import Board, Game, GameState, Piece, frames_per_cell_by_level
from tetris.game import score_by_number_of_lines_cleared
from tetris.levels import level_after
from tetris.nes_rng import generate_piece_list


class Start(NamedTuple):
    """Where a game picks up: the board, and the lines cleared so far, which set the level."""

    board: np.ndarray
    lines: int


def save_starts(path, starts: list[Start]):
    np.savez_compressed(
        path, boards=np.array([s.board != 0 for s in starts], dtype=np.uint8), lines=[s.lines for s in starts]
    )


def load_starts(path) -> list[Start]:
    with np.load(path) as data:
        return [Start(board.astype(int), int(lines)) for board, lines in zip(data["boards"], data["lines"])]


class GenomeFitness:
    """Picklable fitness callable for genome-level parallel evaluation."""

    def __init__(
        self,
        piece_lists,
        result_key,
        scoring,
        bot_model,
        max_lines=None,
        lookahead=False,
        beam_width=None,
        fitness_fraction=0.33,
        soft_drop_score=False,
        consistency=False,
        unseen_piece=False,
        starts=None,
        reaction_frames=0,
        finish_bonus=0,
    ):
        self.piece_lists = piece_lists
        self.result_key = result_key
        self.scoring = scoring
        self.bot_model = bot_model
        self.max_lines = max_lines
        self.lookahead = lookahead
        self.beam_width = beam_width
        self.fitness_fraction = fitness_fraction
        self.soft_drop_score = soft_drop_score
        self.consistency = consistency
        self.unseen_piece = unseen_piece
        self.starts = starts  # boards to start from instead of an empty one
        self.reaction_frames = reaction_frames
        self.finish_bonus = finish_bonus  # added to the result of each game that reaches max_lines
        self._seeds = None

    def _games(self, seeds):
        if seeds is None:
            return self.piece_lists
        if seeds != self._seeds:  # one set is kept, it is reused for every genome of a generation
            self._seeds = seeds
            self.piece_lists = [generate_piece_list(1000, seed) for seed in seeds]
        return self.piece_lists

    def _start(self, game, seeds):
        """The same seed always gets the same start, so that all genomes play the same games."""
        if not self.starts:
            return None
        return self.starts[(seeds[game] if seeds is not None else game) % len(self.starts)]

    def __call__(self, weights, seeds=None):
        bot = create_bot(
            self.bot_model,
            weights=weights,
            parallel=False,
            scoring=self.scoring,
            lookahead=self.lookahead,
            beam_width=self.beam_width,
            unseen_piece=self.unseen_piece,
        )
        results = []
        for game, piece_list in enumerate(self._games(seeds)):
            result = simulate_game(
                bot,
                piece_list,
                max_lines=self.max_lines,
                soft_drop_score=self.soft_drop_score,
                start=self._start(game, seeds),
                reaction_frames=self.reaction_frames,
            )
            finished = self.max_lines and result["lines"] >= self.max_lines
            results.append(result[self.result_key] + (self.finish_bonus if finished else 0))
        results = sorted(results)
        n = len(results)
        if self.consistency:
            # Optimize the WORST fraction (raise the floor) so the genome rarely tops out
            # early — robust/consistent play rather than an occasional high-ceiling game.
            k = max(1, int(n * self.fitness_fraction))
            selected = results[:k]
        else:
            # Optimize the BEST fraction (ceiling) — the original top-fraction average.
            selected = results[int(n * (1 - self.fitness_fraction)) :]
        return sum(selected) / len(selected)


def main(args):
    genome_workers = 1 if args.no_parallel else args.num_of_parallel

    print(f"Training {args.bot_model} model...")
    print(f"Fitness method: {args.fitness_method}")
    print(f"Scoring: {args.scoring}")
    print(f"Population: {args.population}, Generations: {args.generations}")
    print(f"Genome workers: {genome_workers}")
    if args.scoring == "v2":
        print(f"Move evaluation: {fast_eval.engine()}")
    print("-" * 50)

    if args.save_file:
        filename = args.save_file
    else:
        filename = os.path.join("saves", f"save_{args.fitness_method}.pkl")
    os.makedirs(os.path.dirname(filename) or ".", exist_ok=True)

    game_seeds = GameSeeds(randrange(1 << 32), args.num_iterations)
    piece_lists = None
    if os.path.isfile(filename):
        # Save files are written by this same process — trusted local data only.
        with open(filename, "rb") as f:
            save = pickle.load(f)
        game_seeds = getattr(save, "game_seeds", None)
        if game_seeds is None:
            piece_lists = getattr(save, "piece_lists", None)
            if not piece_lists:
                raise SystemExit(f"{filename} does not contain the games it was trained on, use another --save-file")
            print(f"Save file uses a fixed set of games: every generation plays the same {len(piece_lists)}")
    if game_seeds is not None:
        print(
            f"New games every generation: {game_seeds.games_per_set} per genome, best genomes validated on "
            f"{game_seeds.games_per_set * game_seeds.validation_sets} fixed games"
        )

    max_lines = args.max_lines or None

    seed_weights = []
    for mode in args.seed_builtin or []:
        if mode in defined_weights_by_mode:
            seed_weights.append(defined_weights_by_mode[mode])
            print(f"Seeding from built-in weights: {mode}")
    for seed_file in args.seed_file or []:
        if os.path.isfile(seed_file):
            # Save files are written by this same process — trusted local data only.
            with open(seed_file, "rb") as f:
                seed_save = pickle.load(f)
            best = max(seed_save.best_for_each_generation, key=lambda g: g.fitness)
            seed_weights.append(best.weights)
            print(f"Seeding from {seed_file}: genome id={best.id} fitness={best.fitness:.4f}")
    if seed_weights:
        n_seeded = len(seed_weights) * args.seeds_per_genome
        print(f"{len(seed_weights)} seed(s) × {args.seeds_per_genome} variants = {n_seeded} seeded genomes")

    starts = None
    if args.start_file:
        starts = load_starts(args.start_file)
        print(f"Games start from {len(starts)} saved boards in {args.start_file}")
    if args.reaction_frames:
        print(f"Reaction delay: {args.reaction_frames} frames")
    if args.finish_bonus:
        print(f"Bonus for each game that reaches {args.max_lines} lines: {args.finish_bonus}")

    fitness_methods = {
        "score": top_two_thirds_avg_of(
            piece_lists,
            "score",
            args.scoring,
            args.bot_model,
            max_lines,
            args.lookahead,
            args.beam_width,
            args.fitness_fraction,
            args.soft_drop_score,
            args.consistency,
            args.unseen_piece,
            starts,
            args.reaction_frames,
            args.finish_bonus,
        ),
        "lines": top_two_thirds_avg_of(
            piece_lists,
            "lines",
            args.scoring,
            args.bot_model,
            max_lines,
            args.lookahead,
            args.beam_width,
            args.fitness_fraction,
            consistency=args.consistency,
            unseen_piece=args.unseen_piece,
            starts=starts,
            reaction_frames=args.reaction_frames,
        ),
    }
    ga = GA(
        args.population,
        args.generations,
        fitness_methods[args.fitness_method],
        filename,
        command_args=vars(args),
        genome_workers=genome_workers,
        piece_lists=piece_lists,
        seed_weights=seed_weights,
        seeds_per_genome=args.seeds_per_genome,
        seed_noise=args.seed_noise,
        restart_noise=args.restart_noise,
        restart_random_count=args.restart_random_count,
        game_seeds=game_seeds,
    )
    best = ga.run(resume=True)
    print("All Done")
    print(best)


def create_bot(
    bot_model: str,
    weights: Weights = None,
    parallel: bool = True,
    scoring: str = "v2",
    lookahead: bool = False,
    beam_width: int = None,
    unseen_piece: bool = False,
):
    if bot_model == "WeightedBot":
        if weights is None:
            weights = Weights()
        return WeightedBot(
            weights,
            parallel=parallel,
            scoring=scoring,
            lookahead=lookahead,
            beam_width=beam_width,
            unseen_piece=unseen_piece,
        )
    elif bot_model == "RandomBot":
        return RandomBot("RandomBot")
    else:
        raise ValueError(f"Unknown bot model: {bot_model}")


def top_two_thirds_avg_of(
    piece_lists,
    result_key,
    scoring,
    bot_model,
    max_lines=None,
    lookahead=False,
    beam_width=None,
    fitness_fraction=0.33,
    soft_drop_score=False,
    consistency=False,
    unseen_piece=False,
    starts=None,
    reaction_frames=0,
    finish_bonus=0,
):
    return GenomeFitness(
        piece_lists,
        result_key,
        scoring,
        bot_model,
        max_lines,
        lookahead,
        beam_width,
        fitness_fraction,
        soft_drop_score,
        consistency,
        unseen_piece,
        starts,
        reaction_frames,
        finish_bonus,
    )


def simulate_game(
    bot,
    piece_list: list[Piece],
    max_lines: int = None,
    level: int = 19,
    soft_drop_score: bool = False,
    start: Start = None,
    reaction_frames: int = 0,
):
    """Fast synchronous game simulation for training — no threading, no sleeping.

    `level` is the level the game began at. With `start`, play continues from there, and `max_lines` and the
    returned lines and score count only what is cleared after it. Also returns the last board.
    """
    state = GameState(piece_list=list(piece_list))
    state.board = Board(board=start.board.copy()) if start else Board()
    state.reaction_frames = reaction_frames

    lines = 0
    score = 0
    starting_level = level
    lines_before = start.lines if start else 0
    level = level_after(starting_level, lines_before)
    state.frames_per_cell = frames_per_cell_by_level.get(level, 1)

    cp = state.select_next_piece()
    next_p = state.piece_list[0].clone() if state.piece_list else None
    if next_p:
        next_p.set_position(6, 1)
    state.update(state.board, cp, next_p)

    while True:
        if max_lines and lines >= max_lines:
            break
        if not state.piece_list:
            break

        bot.update_state(state)
        try:
            best_move, _, _ = bot.get_best_move(debug=False)
        except IndexError:
            break
        end = best_move.end_state

        if np.any(end.board.board[0] != 0):
            break

        cleared = best_move.lines_completed
        if cleared > 0:
            lines += cleared
            level = level_after(starting_level, lines_before + lines)
            state.frames_per_cell = frames_per_cell_by_level.get(level, 1)
            if cleared <= len(score_by_number_of_lines_cleared):
                score += score_by_number_of_lines_cleared[cleared - 1] * (level + 1)

        if soft_drop_score:
            score += best_move.soft_drop_rows

        state.board = end.board
        cp = state.select_next_piece()
        next_p = state.piece_list[0].clone() if state.piece_list else None
        if next_p:
            next_p.set_position(6, 1)
        state.update(state.board, cp, next_p)

    return {"lines": lines, "score": score, "board": state.board.board}


def evaluate_with_bot(bot: WeightedBot, piece_list: list[Piece], max_lines: int = None):
    game = Game(level=19, piece_list=piece_list)
    drop_enabled = False
    move_count = 0
    move_sequence = []
    game.start()
    while not game.game_over:
        if max_lines and game.lines >= max_lines:
            break
        if game.state.new_piece() and not move_sequence:
            drop_enabled = False
            move_count += 1
            bot.update_state(game.state)
            best_move, time_taken, moves_considered = bot.get_best_move(debug=False)
            move_sequence = best_move.to_sequence()

        if move_sequence:
            moves = move_sequence.pop(0)
            for move in moves:
                if move != "noop":
                    getattr(game, move)()
            game.move_seq_complete()
            drop_enabled = True
        elif drop_enabled:
            game.move_down()

    return {"lines": game.lines, "score": game.score}


def evaluate(
    weights: Weights,
    piece_list: list[Piece],
    parallel: bool = True,
    scoring: str = "v2",
    bot_model: str = "WeightedBot",
):
    """Legacy evaluate function for backward compatibility"""
    bot = create_bot(bot_model, weights, parallel, scoring)
    return evaluate_with_bot(bot, piece_list)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="train a tetris bot")
    parser.add_argument(
        "--no-parallel",
        dest="no_parallel",
        action="store_true",
        default=False,
        help="do not run evaluator in parallel",
    )
    parser.add_argument(
        "--fitness",
        dest="fitness_method",
        default="lines",
        choices=["lines", "score"],
        help="fitness method",
    )
    parser.add_argument(
        "--save-file",
        help="override save file name",
    )
    parser.add_argument("--population", "-p", type=int, default=100)
    parser.add_argument("--generations", "-g", type=int, default=100)
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=100,
        help="number of iterations to average top 3rd",
    )
    parser.add_argument("--parallel-runners", dest="num_of_parallel", type=int, default=8)
    parser.add_argument(
        "--max-lines",
        type=int,
        default=230,
        help="stop each evaluation game after this many lines cleared (0 = no cap)",
    )
    parser.add_argument("--scoring", choices=["v1", "v2"], default="v2")
    parser.add_argument(
        "--soft-drop-score",
        dest="soft_drop_score",
        action="store_true",
        default=False,
        help="award NES soft-drop points (1 per row of the final drop) for --fitness score",
    )
    parser.add_argument(
        "--bot-model", choices=["WeightedBot", "RandomBot"], default="WeightedBot", help="bot model to train"
    )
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
        "--fitness-fraction",
        dest="fitness_fraction",
        type=float,
        default=0.33,
        help="fraction of games averaged for fitness (default: 0.33). Top fraction by "
        "default; with --consistency, the WORST fraction.",
    )
    parser.add_argument(
        "--consistency",
        action="store_true",
        default=False,
        help="optimize the worst fraction of games (raise the floor) instead of the best, "
        "for low-variance/robust play that rarely tops out early",
    )
    parser.add_argument(
        "--seed-file",
        dest="seed_file",
        action="append",
        metavar="PATH",
        help="seed population from best genome in save file (repeatable)",
    )
    parser.add_argument(
        "--seed-builtin",
        dest="seed_builtin",
        action="append",
        choices=["lines", "score"],
        metavar="{lines,score}",
        help="seed population from built-in defined weights (repeatable)",
    )
    parser.add_argument(
        "--seeds-per-genome",
        dest="seeds_per_genome",
        type=int,
        default=5,
        help="variants to generate per seed genome (default: 5)",
    )
    parser.add_argument(
        "--seed-noise",
        dest="seed_noise",
        type=float,
        default=0.3,
        help="gauss std for seed variation (default: 0.3)",
    )
    parser.add_argument(
        "--restart-noise",
        dest="restart_noise",
        type=float,
        default=2.0,
        help="gauss std for restart variants (default: 2.0)",
    )
    parser.add_argument(
        "--restart-random",
        dest="restart_random_count",
        type=int,
        default=20,
        help="fresh random genomes injected on each restart (default: 20)",
    )
    parser.add_argument(
        "--start-file",
        dest="start_file",
        metavar="PATH",
        help="start every game from a board saved by record_starts.py instead of an empty one; "
        "--max-lines and the fitness then count from there",
    )
    parser.add_argument(
        "--reaction-frames",
        dest="reaction_frames",
        type=int,
        default=0,
        help="frames a new piece falls before the first button press (default: 0; emulator play has 4)",
    )
    parser.add_argument(
        "--finish-bonus",
        dest="finish_bonus",
        type=int,
        default=0,
        help="with --fitness score, points added for each game that reaches --max-lines: what the rest of "
        "the game is worth when other weights take over there (default: 0)",
    )
    args = parser.parse_args()
    if args.finish_bonus and (args.fitness_method != "score" or not args.max_lines):
        parser.error("--finish-bonus needs --fitness score and a --max-lines above 0")
    main(args)
