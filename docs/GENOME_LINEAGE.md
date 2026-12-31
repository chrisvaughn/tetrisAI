# Genome Lineage

How the current best-playing genomes were bred. Each training run in `train.py` is
**seeded** from the best genome of a previous run (`--seed-file`), so the strong genomes
form a chain of descent rather than independent runs. This document traces that chain,
recorded from each save file's stored `command_args` (last verified 2026-06-20).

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

All training in the repo — including non-lineage line-optimization runs (`save_lines_lookahead2`
@ 325 gens = 3.25M, `save_lines`, `save_lines_lookahead`, etc.) — totals **≈8.4M games**.
(Hardware/emulator games are ~a dozen — negligible against the in-sim millions.)

**Per-generation wall time** (score + `--lookahead --beam-width 10`, measured 2026-06-18/20):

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
