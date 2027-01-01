import pickle
import random

import pytest

from bot.weighted_bot.evolution import GA, GameSeeds, Genome, Weights


class Fitness:
    """Deterministic fitness that counts calls and can simulate a crash (picklable for pools)."""

    def __init__(self, fail_after=None):
        self.calls = 0
        self.fail_after = fail_after

    def __call__(self, weights):
        if self.fail_after is not None and self.calls >= self.fail_after:
            raise KeyboardInterrupt
        self.calls += 1
        return weights.lines - weights.holes


def make_ga(path, fitness, generations=1, args=None, workers=1):
    return GA(24, generations, fitness, str(path), command_args=args or {"a": 1}, genome_workers=workers)


def interrupt(path, after):
    with pytest.raises(KeyboardInterrupt):
        make_ga(path, Fitness(fail_after=after)).run(resume=True)


def test_resume_skips_already_evaluated_genomes(tmp_path):
    path = tmp_path / "s.pkl"
    interrupt(path, 10)
    ga = make_ga(path, Fitness())
    genomes = pickle.loads(path.read_bytes()).genomes
    best = ga.select_best(genomes, 1, progress=False)

    assert ga.fitness.calls == 14
    assert all(g.fitness == g.weights.lines - g.weights.holes for g in genomes)
    assert best[0].fitness == max(g.fitness for g in genomes)


def test_interrupted_run_matches_uninterrupted_generation(tmp_path):
    path = tmp_path / "s.pkl"
    interrupt(path, 10)
    initial = pickle.loads(path.read_bytes()).genomes
    make_ga(path, Fitness()).run(resume=True)
    save = pickle.loads(path.read_bytes())

    assert save.current_generation == 2
    assert save.best_for_each_generation[0].fitness == max(g.weights.lines - g.weights.holes for g in initial)


@pytest.mark.parametrize("change", ["generation", "args", "weights"])
def test_partial_from_different_evaluation_is_ignored(tmp_path, change):
    path = tmp_path / "s.pkl"
    interrupt(path, 10)
    genomes = pickle.loads(path.read_bytes()).genomes
    if change == "weights":
        genomes[0].weights.lines += random.random() + 1
    ga = make_ga(path, Fitness(), args={"a": 2} if change == "args" else None)
    ga.select_best(genomes, 2 if change == "generation" else 1, progress=False)

    assert ga.fitness.calls == 24


def test_corrupt_partial_is_ignored(tmp_path):
    path = tmp_path / "s.pkl"
    interrupt(path, 10)
    (tmp_path / "s.pkl.partial").write_bytes(b"\x80junk")
    ga = make_ga(path, Fitness())
    ga.select_best(pickle.loads(path.read_bytes()).genomes, 1, progress=False)

    assert ga.fitness.calls == 24


def test_parallel_results_map_to_the_right_genomes(tmp_path):
    path = tmp_path / "s.pkl"
    make_ga(path, Fitness(), workers=2).run()
    best = pickle.loads(path.read_bytes()).best_for_each_generation[0]

    assert best.fitness == best.weights.lines - best.weights.holes


class SeededFitness:
    """Records the games it was given. Scores depend on them, except on validation games."""

    def __init__(self, seeds):
        self.validation = seeds.validation()
        self.played = []

    def __call__(self, weights, seeds):
        self.played.append(seeds)
        if seeds in self.validation:
            return weights.holes
        return weights.lines + seeds[0] % 1000


def make_seeded_ga(path, generations, workers=1, run_seed=7):
    seeds = GameSeeds(run_seed, games_per_set=3, validation_sets=2)
    return GA(24, generations, SeededFitness(seeds), str(path), genome_workers=workers, game_seeds=seeds)


def test_game_seeds():
    a, b = GameSeeds(1, 50), GameSeeds(2, 50)
    assert a.training(1) == GameSeeds(1, 50).training(1)  # a resumed generation replays its games
    sets = [a.training(1), a.training(2), b.training(1), *a.validation()]
    assert len({seed for s in sets for seed in s}) == len(sets) * 50
    assert a.validation() == b.validation()


def test_every_generation_plays_new_games_that_all_its_genomes_share(tmp_path):
    ga = make_seeded_ga(tmp_path / "s.pkl", 3)
    ga.run()
    training = [s for s in ga.fitness.played if s not in ga.fitness.validation]
    assert training == [ga.game_seeds.training(gen) for gen in (1, 2, 3) for _ in range(24)]


@pytest.mark.parametrize("workers", [1, 2])
def test_best_genome_is_the_validated_winner_of_the_top_five(tmp_path, workers):
    path = tmp_path / "s.pkl"
    ga = make_seeded_ga(path, 2, workers)
    best = ga.run()
    save = pickle.loads(path.read_bytes())

    for genome, stats in zip(save.best_for_each_generation, save.generation_stats, strict=True):
        # Still the validation score, although elites are scored again on the next games.
        assert genome.fitness == stats["validated"] == genome.weights.holes
    assert best.fitness == max(g.fitness for g in save.best_for_each_generation)


def test_validation_does_not_choose_the_parents(tmp_path):
    ga = make_seeded_ga(tmp_path / "s.pkl", 1)
    ranked = [Genome(Weights(holes=i, lines=-i), fitness=-i, id=i) for i in range(20)]
    top = ga._validated_best(ranked)
    assert (top.id, top.fitness) == (4, 4)  # best of the top five, not of all
    assert [(g.id, g.fitness) for g in ranked] == [(i, -i) for i in range(20)]


def test_resuming_keeps_the_runs_games(tmp_path):
    path = tmp_path / "s.pkl"
    make_seeded_ga(path, 1).run()
    resumed = make_seeded_ga(path, 2, run_seed=99)
    resumed.run(resume=True)
    assert resumed.game_seeds.run_seed == 7
    assert resumed.fitness.played[0] == GameSeeds(7, 3).training(2)


def test_resuming_an_older_save_keeps_its_fixed_games(tmp_path):
    path = tmp_path / "s.pkl"
    make_ga(path, Fitness()).run()
    save = pickle.loads(path.read_bytes())
    del save.__dict__["game_seeds"]
    path.write_bytes(pickle.dumps(save))

    ga = GA(24, 2, Fitness(), str(path), game_seeds=GameSeeds(7, 3))
    ga.run(resume=True)  # Fitness would reject being given seeds
    assert ga.game_seeds is None
    assert ga.fitness.calls == 24


@pytest.mark.parametrize(
    "scores, stalled",
    [
        ([100] * 20, True),
        ([100] * 19 + [110], False),
        ([100] * 10 + [110] + [100] * 9, False),  # improved, then a lower validated score
        ([110] + [90] * 18 + [100], True),  # recovering is not improving
    ],
)
def test_stall_detection_allows_for_falling_scores(tmp_path, scores, stalled):
    ga = make_ga(tmp_path / "s.pkl", Fitness())
    ga.best_per_generation = [Genome(fitness=s) for s in scores]
    assert ga._is_stalled(20) is stalled


def test_a_genome_is_validated_only_once(tmp_path):
    ga = make_seeded_ga(tmp_path / "s.pkl", 1)
    sets = len(ga.fitness.validation)
    genomes = [Genome(Weights(holes=i), id=i) for i in range(6)]

    assert ga._validated_best(genomes[:5]).fitness == 4
    assert len(ga.fitness.played) == 5 * sets
    top = ga._validated_best(genomes[1:])  # four known genomes and a new one
    assert (top.id, top.fitness) == (5, 5)
    assert len(ga.fitness.played) == 6 * sets


@pytest.mark.parametrize("args, replayed", [({"a": 1}, False), ({"a": 2}, True)])
def test_resumed_run_knows_its_validated_genomes(tmp_path, args, replayed):
    """Unless it is resumed with other arguments, which may change how games are played."""
    path = tmp_path / "s.pkl"
    ga = make_seeded_ga(path, 1)
    ga.command_args = {"a": 1}
    best = ga.run()

    resumed = make_seeded_ga(path, 1)
    resumed.command_args = args
    resumed.run(resume=True)
    assert resumed._validated_best([best]).fitness == best.fitness
    assert bool(resumed.fitness.played) is replayed
