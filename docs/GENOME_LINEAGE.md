# Genome Lineage

How the current best-playing genomes were bred. Each training run in `train.py` is
**seeded** from the best genome of a previous run (`--seed-file`), so the strong genomes
form a chain of descent rather than independent runs. This document traces that chain,
recorded from each save file's stored `command_args` (last verified 2026-06-17).

> **Why this file exists:** the seed relationships live only inside each `saves/*.pkl`
> (`command_args.seed_file`), and the `saves/` directory is gitignored. Without this map
> the provenance of the deployed genome is unrecoverable. Regenerate it with the script in
> [Reproducing this map](#reproducing-this-map).

## The chain

```
save_lines_lookahead_fa.pkl          ← ROOT (random init, no seed)
  │  fitness=lines · lookahead · beam 10 · frame-accurate search
  │  gen 0–4 · best ≈ 230 lines (hit the --max-lines cap)
  │  → the "Gen 5 base"; first frame-accurate hardware run (one misdrop)
  ▼  --seed-file
save_lines_consistency.pkl
  │  fitness=lines · --consistency (optimize the WORST third → raise the floor)
  │  gen 0–6 · best floor ≈ 142 lines · genome id=399
  ▼  --seed-file
save_score_tetris.pkl
  │  pivot to fitness=SCORE (rewards Tetrises ~7.5× per 4 lines vs 4 singles)
  │  gen 0–5 · best ≈ 586,191 · genome id=387
  ▼  --seed-file
save_score_rightwell.pkl
  │  + RIGHT-EDGE WELL heuristic (commit 7adbb7e)
  │  gen 0–15 · best ≈ 695,998 · genome id=835   ◄── THE CHAMPION (hardware-tested)
  ▼  --seed-file
save_score_burn.pkl                  ← in training as of 2026-06-17
     + BURN heuristic (commit 79db308; penalize 1–3 line clears)
     seeded from id=835
```

## Stage details

| Stage | Save file | Fitness | Key change | Gens | Best | Seed source |
|------:|-----------|---------|------------|-----:|------|-------------|
| 1 (root) | `save_lines_lookahead_fa.pkl` | lines | random init; frame-accurate lookahead, beam 10 | 0–4 | ≈230 lines* | — (random) |
| 2 | `save_lines_consistency.pkl` | lines | `--consistency` (worst-third) to raise the floor | 0–6 | ≈142 floor* | stage 1 |
| 3 | `save_score_tetris.pkl` | **score** | objective pivot: reward Tetrises | 0–5 | ≈586,191 | stage 2 (id 399) |
| 4 | `save_score_rightwell.pkl` | score | **right-edge well** heuristic | 0–15 | ≈695,998 | stage 3 (id 387) |
| 5 | `save_score_burn.pkl` | score | **burn** heuristic | (training) | — | stage 4 (id 835) |

All stages used `seeds_per_genome=5`, `seed_noise=0.3` (the parent is copied into 5
Gaussian-jittered seed genomes; the rest of the population is random around them).

\* See the fitness caveat below — these numbers are **not** comparable across the pivots.

## Two strategy pivots

1. **lines → consistency** (stage 1→2): stopped chasing the top-third ceiling and started
   optimizing the worst-third, to shrink variance / raise the floor.
2. **consistency → score** (stage 2→3): changed the objective to reward Tetrises, which
   motivated all the later score-based work (right-edge well, burn).

## Two grafted heuristics

Each was added as a new `Weights` field initialized to 0; because the GA enumerates
`Weights().__dict__.keys()` dynamically, the field evolves automatically and older
pickles still load (`scoring_v2` reads weights via `getattr(..., 0.0)`).

- **`right_well`** (`Board.right_well_ready`): rewards keeping the Tetris well on the right
  edge. Grew to **+0.69** in the champion. Lifted score fitness 586k → 696k (**+18.7%**).
- **`burn`** (`Evaluator._burn_value`): penalizes clearing 1–3 lines on a safe board, to
  stop the bot opening its well for cheap singles. Added at stage 5 (this is what stage 5
  is trying to exploit).

## The champion (genome 835) — weights, and what stage 4 changed

Diff of the champion vs its parent (id 387, the pre-right-well score genome):

| field | parent (387) | champ (835) | Δ |
|-------|-------------:|------------:|----:|
| holes | -0.9989 | 0.1558 | +1.1547 |
| depth_weighted_holes | -0.7349 | -1.3601 | -0.6252 |
| roughness | -0.3989 | -1.0022 | -0.6033 |
| **lines** | **0.5048** | **-0.8887** | **-1.3935** |
| relative_height | 0.4686 | 0.4457 | -0.0229 |
| absolute_height | -0.7464 | -0.6156 | +0.1308 |
| cumulative_height | -0.1365 | -0.1574 | -0.0209 |
| well_count | 1.2137 | 1.0910 | -0.1226 |
| well_cells | -0.9734 | -0.9165 | +0.0569 |
| deep_well_count | -0.2917 | -0.6180 | -0.3263 |
| total_cells | -0.7415 | -1.0763 | -0.3349 |
| total_weighted_cells | 0.0776 | 0.1012 | +0.0235 |
| row_transitions | -0.8171 | -0.4312 | +0.3860 |
| **right_well** | **0.0000** | **+0.6930** | **+0.6930** |
| burn | 0.0000 | 0.0000 | 0.0000 |
| move_cost | 0.2608 | 0.1262 | -0.1346 |

The two headline moves the right-edge-well run made:

- **`right_well` 0 → +0.69** — adopted the new heuristic strongly.
- **`lines` +0.50 → −0.89** — the GA *flipped the line-clear weight negative on its own*,
  i.e. it learned to **avoid** clearing lines and hoard for Tetrises. It also pushed
  `deep_well_count` more negative (−0.29 → −0.62), reinforcing "one well, on the right."
  But −0.89 proved too weak to beat survival pressure in practice (see below), which is
  exactly the gap the `burn` heuristic was added to close.

## Hardware reality check (champion, 5 games, FCEUX)

Run 2026-06-17 with `--emulator --diag` at level 19:

| Run | Lines | Pieces | 1× | 2× | 3× | 4× | Placement fidelity |
|----:|------:|-------:|---:|---:|---:|---:|-------------------:|
| 1 | 15 | 62 | 6 | 3 | 1 | 0 | 100% |
| 2 | 90 | 253 | 36 | 15 | 4 | 3 | 100% |
| 3 | 230 | 594 | 90 | 40 | 12 | 6 | 99% |
| 4 | 48 | 150 | 22 | 10 | 2 | 0 | 98% |
| 5 | 28 | 100 | 16 | 4 | 0 | 1 | 100% |

- **Lines:** mean 82, median 48, range 15–230 (std ≈ 78 — variance nearly equals the mean).
- **Control is solved:** 98–100% placement fidelity (~7 misses in ~1,150 pieces). The
  frame-accurate closed-loop steering is not the bottleneck.
- **Top-outs are mostly self-inflicted:** 3 of 5 games topped out with the final pieces
  landing 100% as planned — the bot built itself into an unwinnable board.
- **Not yet a Tetris bot:** 170 singles vs 10 Tetrises across all games; 63% of every
  line-clear was a single. The right-edge well works mechanically (10 clean Tetrises off
  the I-piece) but the bot lacked the discipline to hold it → the motivation for `burn`.

## Fitness numbers are NOT comparable across pivots

Different fitness methods measure different things, so reading the chain as one rising
number is wrong:

- `≈230` (stage 1) and `≈142` (stage 2) are **lines** — and even those differ
  (top-third-avg vs `--consistency` worst-third-avg).
- `586k` / `696k` (stages 3–4) are **score** (level-19 multiplier + Tetris bonuses).

The 142 → 586k jump is a **change of units**, not a 4000× gain. Only compare *within* a
fitness method: the meaningful lift is 586k → 696k (**+18.7%**) when `right_well` was added.

## Reproducing this map

Seed relationships are stored in each save's `command_args`; regenerate the chain with:

```python
import pickle, glob, os
for f in sorted(glob.glob("saves/*.pkl")):
    try:
        s = pickle.load(open(f, "rb"))
    except Exception as e:
        print(f"{os.path.basename(f)}: <unreadable: {e}>"); continue
    a = getattr(s, "command_args", {}) or {}
    print(os.path.basename(f),
          "gen", getattr(s, "current_generation", "?"),
          "| fitness", a.get("fitness_method"),
          "| seed", a.get("seed_file"))
```

Relevant commands used along the chain:

```bash
# stage 4 (right-edge well) — produced the champion id=835
uv run python train.py --fitness score --lookahead --beam-width 10 \
  --seed-file saves/save_score_tetris.pkl --save-file saves/save_score_rightwell.pkl

# stage 5 (burn) — current run, seeded from the champion
uv run python train.py --fitness score --lookahead --beam-width 10 \
  --seed-file saves/save_score_rightwell.pkl --save-file saves/save_score_burn.pkl
```
