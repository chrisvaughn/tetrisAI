# Genome Lineage

How the best-playing genomes were bred, recorded from each save file's stored
`command_args`. The June 2026 genomes form a chain: each run was **seeded** from the best
genome of the one before (`--seed-file`). The current best score genome does not descend
from them, see [From-scratch champion](#from-scratch-champion-2027-01-01).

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
  │  gen 0–15 · best ≈ 695,998 · genome id=835   ◄── right-well champion
  ▼  --seed-file
save_score_burn.pkl
  │  + BURN heuristic (commit 79db308; penalize 1–3 line clears)
  │  gen 0–21 · plateaued gens 18–21 · best ≈ 745,929 · genome id=1833   ◄── BURN CHAMPION
  │  hardware-tested: singles 63%→44% (burn worked), but ceiling fell 230→59
  │  (hoards itself into I-piece droughts) → motivated the danger-gate tweak
  ▼  --seed-file
save_score_burn_gate10.pkl
     burn danger-gate lowered 14→10 (commit 370165f) so it survival-clears earlier in
     droughts; seeded from id=1833 · stopped gen 11 (2026-06-21) · best ≈ 683,075 · id=762
     kept full burn discipline (burn −1.29, right_well +1.24); −8.4% vs seed in top-third
     score, but expected to survive droughts better (pending hardware test)
```

> A `--fitness score --consistency` branch off the burn champion was explored (2026-06-20)
> to raise the floor, but **reverted**: worst-third optimization reversed the burn
> discipline (flipped `burn` positive to survive droughts by clearing). We tuned the
> danger-gate instead, which keeps the discipline. That branch is intentionally not in the
> chain above.

## From-scratch champion (2027-01-01)

`save_score_scratch.pkl` started from random genomes, with no seed, and trained with the stronger
search (`--unseen-piece`, beam 10) on new games every generation. Fitness is the mean score
(`--fitness-fraction 1.0`) up to 230 lines, without a reaction delay. It ran all 100 generations.

Compared on the same 1,000 games (seeds from 900000), all with `--unseen-piece` and beam 10:

| Genome | Save file | Mean score | Worst third | Lines | Reach 230 |
|--------|-----------|-----------:|------------:|------:|----------:|
| 2479, `tetris` set to 0.75 (the old best) | `save_score_fix` | 673k ± 11k | 241k | 165 | 48% |
| 630, seeded from 2479, 10 generations only | `save_score_unseen` | 681k ± 11k | 263k | 172 | 54% |
| **4502** (generation 69) | `save_score_scratch` | **815k ± 8k** | 515k | 203 | 74% |
| 5619 (generation 81) | `save_score_scratch` | 811k ± 9k | 504k | 201 | 76% |
| 5556 (generation 80, best validated) | `save_score_scratch` | 805k ± 10k | 435k | 193 | 68% |

- Starting over beat the old best by 143k ± 14k (genome 4502). The seeded run had a tenth of the
  generations, so this does not show that seeding is worse.
- The three from-scratch genomes are tied: their differences are smaller than the error. The last 20
  generations brought no new high.

## Survival bonus (2027-01-02)

The main weights hand over at 222 lines, so `save_score_bonus.pkl` trained with games that stop there and a
bonus of 740,000 for each one that gets there (`--max-lines 222 --finish-bonus 740000`), with a reaction
delay of 4 frames. Half of the population was seeded from genomes 2941 and 5556 of `save_score_scratch`, 25 copies
each at noise 0.05. It was stopped at generation 32, 15 generations after the last new high.

Compared on the same 1,000 games (seeds from 1500000), with the delay. The total continues with genome 399
for at most 1,000 pieces after the switch:

| Genome | Save file | Reach 222 | Score up to 222 | Total |
|--------|-----------|----------:|----------------:|------:|
| 2941 (generation 54) | `save_score_scratch` | 57.8% | 666k ± 10k | 1,069k ± 22k |
| **1637** (generation 17) | `save_score_bonus` | **80.2%** | 693k ± 7k | **1,276k ± 18k** |

The run changed both the delay and the bonus, so this does not show how much each of them contributed.

## Level 29 (from 2027-01-01)

From 230 lines, pieces fall twice as fast and the score champions die quickly, so `run.py --switch-to`
changes to other weights at 222 lines. To choose what to train those from, 16 sets of weights
continued from the same 220 boards, which genome 5556 had at 222 lines, with a reaction delay of 4 frames and at most
6,000 pieces. Lines are counted from the switch:

| Genome | Save file | Games | Lines | Median | Score after the switch |
|--------|-----------|------:|------:|-------:|-----------------------:|
| **399** | `save_lines_consistency` | 300 | **896 ± 45** | 683 | 4.50M |
| 604 | `save_lines_lookahead3` | 300 | 688 ± 36 | 524 | 2.88M |
| 5133 | `save_lines_v2` | 300 | 244 ± 14 | 169 | 0.62M |
| 2479 | `save_score_fix` | 100 | 39 ± 4 | 23 | 0.18M |
| 5556 | `save_score_scratch` | 100 | 29 ± 2 | 22 | 0.15M |

- The best line-clearing genomes also score the most, because they live longer. So train for lines.
- The chance of dying per line hardly changes during a game, so shorter training games (1,000 pieces,
  about 400 lines) can still rank genomes.
- With the reaction delay, only 55% of genome 5556's games reach 222 lines.
- Seed noise matters: of 8 copies of genome 399, the default `--seed-noise 0.3` left none close to it, and
  0.1 left two (60 games each).

The run `save_level29.pkl` is seeded from genome 399 with 50 copies at noise 0.05 (started 2027-01-01). It did 10
generations on the Linux machine, then moved to the Mac.

## Stage details

| Stage | Save file | Fitness | Key change | Gens | Best | Seed source |
|------:|-----------|---------|------------|-----:|------|-------------|
| 1 (root) | `save_lines_lookahead_fa.pkl` | lines | random init; frame-accurate lookahead, beam 10 | 0–4 | ≈230 lines* | — (random) |
| 2 | `save_lines_consistency.pkl` | lines | `--consistency` (worst-third) to raise the floor | 0–6 | ≈142 floor* | stage 1 |
| 3 | `save_score_tetris.pkl` | **score** | objective pivot: reward Tetrises | 0–5 | ≈586,191 | stage 2 (id 399) |
| 4 | `save_score_rightwell.pkl` | score | **right-edge well** heuristic | 0–15 | ≈695,998 | stage 3 (id 387) |
| 5 | `save_score_burn.pkl` | score | **burn** heuristic | 0–21 | ≈745,929 | stage 4 (id 835) |
| 6 | `save_score_burn_gate10.pkl` | score | burn danger-gate 14→10 | 0–10 | ≈683,075 (id 762) | stage 5 (id 1833) |

All stages used `seeds_per_genome=5`, `seed_noise=0.3` (the parent is copied into 5
Gaussian-jittered seed genomes; the rest of the population is random around them).

\* See the fitness caveat below — these numbers are **not** comparable across the pivots.

## Training cost (games & generation time)

*Living ledger — update the gens/games rows as runs advance.*

**Games per generation = population × num_iterations = 100 × 100 = 10,000** — every genome is
re-evaluated every generation (no elite caching), so games = gens × 10,000.

| Stage | Save | Gens (started) | Games |
|------:|------|---------------:|------:|
| 1 | `save_lines_lookahead_fa` | 4 | 40,000 |
| 2 | `save_lines_consistency` | 6 | 60,000 |
| 3 | `save_score_tetris` | 5 | 50,000 |
| 4 | `save_score_rightwell` | 15 | 150,000 |
| 5 | `save_score_burn` | 23 | 230,000 |
| 6 | `save_score_burn_gate10` | 11 | 110,000 |
| | **Lineage subtotal** | | **≈640,000** |

Runs since December 2026 (finished generations). They also replay the top 5 of each generation on 500
validation games if they play new games every generation, up to 2,500 games more per generation.

| Save | Gens | Training games |
|------|-----:|------:|
| `save_score_scratch` (from-scratch champion) | 100 | 1,000,000 (+ up to 250,000 validation) |
| `save_score_bonus` (200 games per genome) | 32 | 640,000 (+ up to 160,000 validation) |
| `save_score_fix` | 50 | 500,000 |
| `save_score_rand1`, `save_score_rand2` | 50 each | 1,000,000 |
| `save_score_nes` | 46 | 460,000 |
| `save_score_fresh` | 30 | 300,000 |
| `save_score_unseen` (stopped early) | 10 | 100,000 |
| `save_score_mean` (stopped early) | 2 | 20,000 |
| **Subtotal** | | **≈4.0M** |
| `save_level29` | running | |

All training in the repo up to June 2026 — including non-lineage line-optimization runs
(`save_lines_lookahead2` @ 325 gens = 3.25M, `save_lines`, `save_lines_lookahead`, etc.) — came to
≈8.4M games. With the runs above, the total is **≈12.4M games**, not counting validation.
(Hardware/emulator games are ~a dozen — negligible against the in-sim millions.)

**Per-generation wall time, Rust evaluation** (score + `--unseen-piece --beam-width 10`, 8 workers,
strong genomes, including validation, 2027-01-01): **~5–7 min on the Mac**, ~50 min on the 8-vCPU Linux machine.

**Per-generation wall time, Python evaluation** (score + `--lookahead --beam-width 10`, measured 2026-06-18/20):

- early gens (random-heavy population, games top out fast): **~1 h/gen**
- converged gens (strong genomes survive to the ~230-line cap): **~3.3 h/gen** (burn run
  gens 11–19 measured 3.0–3.6 h each)
- so per-gen time *ramps within a run*; a full ~20-gen run averages **~2–2.5 h/gen** (~2 days)
- the gate-10 run (stage 6) ran **~3.7–4 h/gen** even mid-run — the lower danger-gate makes
  the bot survive droughts, so games run longer (to the line cap) and evaluate slower
- historical lines runs: per-gen time was never recorded (only final save mtimes survive)

## Two strategy pivots

1. **lines → consistency** (stage 1→2): stopped chasing the top-third ceiling and started
   optimizing the worst-third, to shrink variance / raise the floor.
2. **consistency → score** (stage 2→3): changed the objective to reward Tetrises, which
   motivated all the later score-based work (right-edge well, burn).

## Grafted heuristics

Each was added as a new `Weights` field initialized to 0; because the GA enumerates
`Weights().__dict__.keys()` dynamically, the field evolves automatically and older
pickles still load (`scoring_v2` reads weights via `getattr(..., 0.0)`).

- **`right_well`** (`Board.right_well_ready`): rewards keeping the Tetris well on the right
  edge. Grew to **+0.69** in the right-well champion. Lifted score fitness 586k → 696k (**+18.7%**).
- **`burn`** (`Evaluator._burn_value`): penalizes clearing 1–3 lines on a *safe* board (a
  height-gated penalty: no penalty above `_BURN_DANGER_HEIGHT`, so survival-clearing a tall
  board is free). Grew to **−0.91** in the burn champion and lifted fitness 696k → 746k
  (**+7.2%**). Confirmed on hardware (singles 63%→44%), but its strength made the bot hoard
  into droughts; **stage 6 lowered the gate 14→10** so it survival-clears ~4 rows sooner.

## Right-well champion (genome 835) — what stage 4 changed

Diff vs its parent (id 387, the pre-right-well score genome):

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

Two headline moves: **`right_well` 0 → +0.69** (adopted the new heuristic), and **`lines`
+0.50 → −0.89** — the GA flipped the line-clear weight negative on its own, learning to
hoard for Tetrises. But −0.89 was too weak to beat survival pressure in practice (see the
hardware test below), which is the gap `burn` was added to close.

## Burn champion (genome 1833) — what stage 5 changed

Diff vs its parent (id 835, the right-well champion):

| field | champ 835 | champ 1833 | Δ |
|-------|----------:|-----------:|----:|
| **burn** | **0.000** | **-0.906** | **-0.906** |
| **lines** | -0.889 | **-1.346** | -0.457 |
| right_well | +0.693 | +0.928 | +0.235 |
| deep_well_count | -0.618 | -0.876 | -0.258 |
| holes | +0.156 | -0.294 | -0.450 |
| row_transitions | -0.431 | -0.693 | -0.262 |
| total_cells | -1.076 | -1.353 | -0.277 |

Burn adopted the new penalty hard (**−0.91**) and *deepened every hoarding signal* —
`lines` to −1.35, `right_well` to +0.93, `deep_well` to −0.88. This is a fully committed
Tetris-hoarder, which is exactly what showed up on hardware (and why it needed the gate fix).

## Hardware reality checks (FCEUX, 5 games each, level 19, `--diag`)

**Right-well champion (835)** — 2026-06-17:

| metric | value |
|--------|------:|
| lines: mean / median / range | 82 / 48 / 15–230 (σ≈78) |
| single-clear share | 63% |
| Tetrises (across 5 games) | 10 |
| placement fidelity | 98–100% |

- Control is solved (~7 misses in ~1,150 pieces) — steering is not the bottleneck.
- **Not yet a Tetris bot:** 63% of clears were singles; it lacked discipline to hold the
  well → the motivation for `burn`.

**Burn champion (1833)** — 2026-06-20 (still at gate=14):

| metric | value | vs 835 |
|--------|------:|-------:|
| lines: mean / median / range | 44 / 51 / 13–59 (σ≈17) | lower ceiling, far tighter |
| single-clear share | **44%** | ✅ down from 63% |
| clear mix (1/2/3/4×) | 44/36/14/6% | ✅ bigger clears |
| Tetris share of lines | 12.8% | ✅ up from 9.7% |
| placement fidelity | 97–100% | holds |

- **`burn` worked:** singles fell 63%→44%, clears shifted to doubles/triples/Tetrises.
- **Cost:** ceiling collapsed 230→59 — it hoards into I-piece droughts instead of
  survival-clearing, because the danger-gate (height 14) opened too late. → stage 6.

## Fitness numbers are NOT comparable across pivots

Different fitness methods measure different things, so reading the chain as one rising
number is wrong:

- `≈230` (stage 1) and `≈142` (stage 2) are **lines** — and even those differ
  (top-third-avg vs `--consistency` worst-third-avg).
- `586k` / `696k` / `746k` (stages 3–6) are **score** (level-19 multiplier + Tetris bonuses).

The 142 → 586k jump is a **change of units**, not a 4000× gain. Only compare *within* a
fitness method: the meaningful score lifts are 586k → 696k (**+18.7%**, right-edge well) and
696k → 746k (**+7.2%**, burn).

### Piece generator change (2026-12-31)

All stages above were trained on piece sequences where each piece could be followed by only
4 of the 7 (see `docs/NES_TETRIS_AUDIT.md`). Runs started after the fix use realistic NES
sequences, so their fitness is not comparable with these numbers either.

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
# stage 4 (right-edge well) — produced right-well champion id=835
uv run python train.py --fitness score --lookahead --beam-width 10 \
  --seed-file saves/save_score_tetris.pkl --save-file saves/save_score_rightwell.pkl

# stage 5 (burn) — produced burn champion id=1833
uv run python train.py --fitness score --lookahead --beam-width 10 \
  --seed-file saves/save_score_rightwell.pkl --save-file saves/save_score_burn.pkl

# stage 6 (burn danger-gate 14->10) — current run, seeded from the burn champion
uv run python train.py --fitness score --lookahead --beam-width 10 \
  --seed-file saves/save_score_burn.pkl --save-file saves/save_score_burn_gate10.pkl
```
