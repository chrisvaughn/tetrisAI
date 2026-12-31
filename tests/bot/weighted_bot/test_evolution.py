import pickle
import random

import pytest

from bot.weighted_bot.evolution import GA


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
