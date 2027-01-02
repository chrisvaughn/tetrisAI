# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Tetris AI project implementing bot strategies using Genetic Algorithms (GA) with weighted evaluation functions. The project includes a complete Tetris game engine, bot framework, and GA-based training system for evolving optimal play strategies.

## Environment Setup

### Python Environment

```bash
# Setup with uv
uv venv --python 3.14
```

### Dependencies

```bash
# uv removes the extras that a sync leaves out, so name all that the machine needs every time.

# macOS: emulator support plus the Rust move evaluation
uv sync --extra macOS --extra fast

# Linux training environment (no emulator)
uv sync --extra fast
```

The Rust move evaluation (`fast`) makes training ~50x faster and needs a Rust toolchain; leave the
extra out to use the Python version. `train.py` prints `Move evaluation: Rust` or `Python` at startup.

## Running the Code

### Running Bots

**In-memory simulation (fast, for training/testing):**

```bash
uv run python run.py --bot-model WeightedBotLines
uv run python run.py --bot-model Random --seed 12345 --stats
```

**With emulator (plays actual NES Tetris via FCEUX):**

The only emulator backend is FCEUX, driven by a file-based IPC bridge (`fceux_bridge.lua`).
Playback is **closed-loop**: Python plans a placement and sends a steering *target*
(`send_target` → `steer:<frames_per_row>:<py>=<orient>/<px>,...`); the bridge reads the live
piece state from NES RAM each frame and steers the real piece to it, following the orientation
and column given for each row, so pieces can tuck under overhangs and rotate late.
This reacts like a human and is robust to vision/IPC
latency. The target is computed by `emulator/nes_targeting.py` from the chosen move; an
older open-loop `send_frame_sequence` (frame_seq) remains in the bridge but is unused.

```bash
uv run python run.py --emulator --bot-model WeightedBotLines --stats

# Skip automated menu navigation; start the game yourself, then press Enter
uv run python run.py --emulator --manual-start
```

**Using saved weights from training:**

```bash
uv run python run.py --bot-model WeightedBotScore --save-file saves/save_score.pkl --save-gen 50
```

**Common flags:**

- `--stats`: Print move statistics during gameplay
- `--speed <float>`: In-memory playback speed multiplier (1.0 = real NES frame rate, 0 = uncapped)
- `--drop`: Enable soft drop (emulator only)
- `--seed <int>`: Set RNG seed for reproducibility
- `--level <int>`: Starting level (default: 19)
- `--debug`: Detailed logging for emulator play, which also switches to the slower reference move evaluation.
  In-memory games ignore it
- `--lookahead`: Evaluate next piece for each candidate move (uses `lines_lookahead` weights by default)
- `--beam-width <int>`: Limit lookahead to top-N level-1 candidates (default: all)
- `--unseen-piece`: Also average over the piece after the next one, which the bot cannot see, weighted by
  its NES odds (implies `--lookahead`). Much stronger, about 5x slower. Use it with weights trained with it
- `--switch-to <save file|built-in weights>`: Change weights shortly before level 29, where surviving needs
  different play. `--switch-gen` picks the generation, `--switch-lines` the moment (default: 8 lines before level 29)
- `--scoring <v1|v2>`: Scoring system version (default: v2)

### Training Bots

**Genetic Algorithm training (WeightedBot):**

```bash
# Train for lines optimization
uv run python train.py --fitness lines --population 100 --generations 100

# Train for score optimization
uv run python train.py --fitness score --population 100 --generations 50 --save-file saves/custom_save.pkl

# Train with lookahead (slower but stronger)
uv run python train.py --fitness lines --lookahead --beam-width 10

# Strongest: also average over the unseen piece after the next
uv run python train.py --fitness score --beam-width 10 --unseen-piece

# Control parallelism
uv run python train.py --parallel-runners 8
uv run python train.py --no-parallel  # Disable parallel evaluation
```

**Key training flags:**

- `--max-lines <int>`: Stop each eval game after this many lines (default: 230); lower = faster iterations
- `--num-iterations <int>`: Games per genome for fitness averaging (default: 100)
- `--fitness-fraction <float>`: Top fraction of games used for fitness score (default: 0.33)
- `--seed-file <path>`: Seed population from best genome in a save file (repeatable)
- `--seed-builtin <lines|score>`: Seed population from built-in defined weights (repeatable)
- `--soft-drop-score`: With `--fitness score`, award NES soft-drop points (1 per row of each piece's final drop); default off so existing save files stay comparable
- `--start-file <path>`: Start every game from a saved board instead of an empty one (see below)
- `--reaction-frames <int>`: Frames a new piece falls before the first button press (default: 0). Use 4 for
  weights meant for the emulator at level 29, where it rules out many moves
- `--finish-bonus <int>`: With `--fitness score`, points added for each game that reaches `--max-lines`. For weights
  that hand over with `--switch-to`: stop at the switch (`--max-lines 222`) and add what the rest of the game is worth,
  so that surviving until then counts. Scores validated with different bonuses are not comparable

**Training for level 29:** `record_starts.py` plays games with a trained genome and saves the boards it has
at 222 lines. Training from those covers the last lines at level 19 speed and then level 29, which starts at
230. `--max-lines` and the fitness count from the saved board. Validated scores are only comparable between runs
with the same start file.

```bash
uv run python record_starts.py --save-file saves/save_score.pkl --beam-width 10 --unseen-piece \
  --output saves/starts_222.npz
uv run python train.py --fitness lines --consistency --fitness-fraction 0.5 --max-lines 0 \
  --beam-width 10 --unseen-piece --reaction-frames 4 --start-file saves/starts_222.npz \
  --save-file saves/save_level29.pkl
```

**Games:** every generation plays new games (the same ones for all its genomes), so genomes cannot
overfit to particular piece sequences. The top 5 of each generation are then replayed on 500 fixed
validation games, and the winner is stored in `best_for_each_generation` with its validation score
(`validated=` in the log). Parents are chosen by the training score only. Validation games are the same
in every run, so validated scores are comparable between runs with the same settings. Saves from before
this existed keep playing their own fixed games when resumed.

**Auto-resume:** Training automatically resumes from the save file if it already exists — no extra flag needed. The save file defaults to `saves/save_{fitness_method}.pkl` (the `saves/` directory is gitignored).

### Testing

```bash
# Run all tests
uv run pytest

# Run specific test file
uv run pytest tests/tetris/test_board.py

# Run with coverage
uv run pytest --cov=tetris --cov=bot
```

Rust unit tests live at the bottom of `rust/src/lib.rs`; run them with `cargo test` in `rust/`
(needs a Python with `libpython`, see `.github/workflows/main.yml`). They check single functions.
That Rust and Python choose identical moves is checked by `tests/bot/weighted_bot/test_fast_eval.py`,
which skips its Rust half if the module is not installed (see Dependencies, `pytest -rs` shows skips).

### Code Formatting

**After every code change, run:**

```bash
uv run ruff check --fix . && uv run ruff format .
```

CI runs the same checks without fixing: `uv run ruff check . && uv run ruff format . --check`.

## Architecture

### Core Game Engine (`tetris/`)

**Game Loop Flow:**

1. Game spawns new piece
2. Bot receives state update via `bot.update_state(game.state)`
3. Bot evaluates possible moves and returns best move
4. Move sequence is converted to actions and executed
5. Piece locks, lines clear, new piece spawns
6. Repeat until game over

**Key Classes:**

- **Game** (`game.py`): Main game controller with threading for continuous play
- **GameState** (`state.py`): Represents game state at any moment; cloneable for move simulation
- **Board** (`board.py`): 10x20 grid with line clearing and collision detection
- **Piece** (`pieces.py`): Tetromino pieces with rotation and movement logic

**NES Tetris PRNG:** `tetris/nes_rng.py` reproduces the NES piece generator (per-frame LFSR plus reroll), seeded for reproducible piece sequences. It is tested against an FCEUX recording.

### Bot System (`bot/`)

All bots inherit from `BaseBot`, which provides `update_state(state)`, and implement:

- `get_best_move(debug)`: Return `(best_move, time_taken, moves_considered)`, where `best_move` is a `BotMove`
- `evaluate_move(rotations, translation)`: Score individual moves

**BotMove Structure:**

- `rotations` (0-3): Net clockwise rotations (for the legacy `to_sequence()` and tie-breaks)
- `translation` (int): Net horizontal movement (negative=left, positive=right)
- `score`: Evaluation score
- `end_state`: Expected game state after move
- `lines_completed`: Lines cleared by this move
- `input_sequence`: Per-frame action plan from the placement search (one action per NES frame)
- `to_frame_sequence()`: Per-frame action tuples (incl. `noop` waits) — used by playback
- `to_sequence()`: Legacy net rotate-then-slide action list (no timing), used by the tools built on the
  threaded `Game`

**Bot Implementations:**

1. **WeightedBot** (`bot/weighted_bot/`):
   - Uses weighted evaluation functions (holes, height, lines, bumpiness, etc.)
   - Evaluates all possible moves by simulating end states
   - Weights evolved via GA in `train.py`
   - `parallel=True` only affects the reference path, see Parallel Evaluation
   - Evaluation functions in `evaluate.py`, predefined weights in `defined_weights.py`
   - `fast_eval.py`: bitmask search + v2 scoring used by `Evaluator.best_move()`. The original
     path (`search.py` + `scoring_v2()`) is the reference it is tested against, and still
     handles `--debug` on the emulator and `--scoring v1`
   - `rust/src/lib.rs`: port of `fast_eval.py`, used automatically when installed. After editing
     it, rerun the `uv sync` from Dependencies and run `cargo fmt && cargo clippy && cargo test` in `rust/`

2. **RandomBot** (`bot/random_bot/`):
   - Random move selection for baseline comparison

### Training System

**Genetic Algorithm** (`train.py`):

- Evolves weights for WeightedBot evaluation functions
- Fitness methods: "lines" (maximize lines cleared) or "score" (maximize points)
- Process: Initialize population → Evaluate → Select → Crossover/Mutate → Repeat
- Saves progress in pickle files (can resume with `resume=True`)
- Evaluation runs multiple games per genome and averages top 1/3 results
- Evolution logic in `bot/weighted_bot/evolution.py`: the top 20 genomes are the parents, the best two are
  kept unchanged, and the rest are crossed over from random parents and mutated. A stalled run restarts
  from its best genomes

### Recording & Visualization (`tetris/recorder.py`, `visualization/`)

- `tetris/recorder.py`: `GameRecorder` captures per-piece snapshots; `TrainingRecorder` manages recordings across a full GA run
- `train_with_recording.py`: Trains on one fixed set of games and saves recordings to disk. It has only some
  of `train.py`'s flags (no lookahead, seeding or `--max-lines`) and resumes only with `--resume`
- `visualization/replay_viewer.py`: Side-by-side replay viewer for comparing generations
- `visualize.py`: Plays the top genomes of a save file as live games, side by side

```bash
# Train with recording
uv run python train_with_recording.py --fitness lines --population 100 --generations 50

# View recordings after training
uv run python -m visualization.replay_viewer ./recordings --evolution --max-gen 50

# Watch the top genomes of a save file play
uv run python visualize.py --save-file saves/save_lines.pkl
```

### Validation (`validation/`)

`validation/metrics.py`: Analyzes recorded training runs: progress, convergence, and comparison across generations.

### Vision System (`vision/`)

**Detectorist** (`detect.py`):

- Computer vision for real emulator integration
- Detects board state, current piece, and next piece from screen captures
- Works with 256x240 NES resolution
- Emulator control via `emulator/` package (macOS-specific); FCEUX is the only supported emulator.
  Pass `FCEUX_OFFSETS` to `Detectorist`: without it, it uses `NESTOPIA_OFFSETS`, which only
  `vision_debug.py` and the tests need

**Debugging tools:**

- `vision_debug.py`: Live vision debugger — shows raw screen + detected board/piece side-by-side
  (`uv run python vision_debug.py --emulator-name FCEUX`)
- `fceux/`: Ground-truth validation toolkit. `tetris_logger.lua` runs in FCEUX and logs
  authoritative piece/board state to `tetris_log.jsonl`; `compare_log.py` replays that log
  against the Python engine to catch engine/vision discrepancies

## Development Notes

### Move Execution Pattern

Playback is frame-accurate. The bot returns a per-frame action plan and a shared
frame-stepper (`tetris/frame_player.py::step_piece`) applies it one NES frame at a time,
advancing gravity in lockstep with the model the placement search assumed. This is what
lets tucks/spins execute. In-memory playback (`run.py::run_in_memory`) is deterministic
(no real-time gravity thread). The FCEUX path turns the same plan into a steering target and
sends it with `send_target` (see Running Bots).

```python
bot.update_state(state)
best_move, _, _ = bot.get_best_move(debug=False)
for locked in step_piece(state, best_move.to_frame_sequence()):
    render(state)            # one frame rendered per step
    if locked:
        break
# state.board now equals best_move.end_state.board (before line clears)
```

The legacy threaded `Game` (`game.py`, "threading for continuous play") is still used by
`train_with_recording.py` and `visualize.py`. `train.py` plays its games with `simulate_game()`, which
has no threads or sleeps.

### Scoring a Single Move

`WeightedBot.evaluate_move()` scores one placement on a cloned state, leaving the game state unchanged:

```python
test_state = current_state.clone()
execute_move(test_state, rotations, translation)
score, _ = evaluator.scoring_func(test_state)
```

Choosing a move does not go through it: `Evaluator.best_move()` uses the Rust module or `fast_eval.py`,
and the reference path uses `search.py`.

### Parallel Evaluation

- Training runs one genome per worker process (`--parallel-runners`), in a pool that `GA` creates in
  `evolution.py`
- `get_pool()` in `bot/weighted_bot/evaluation_pool.py` is a second pool that scores the moves of one
  position in parallel. Only the reference path uses it

### Emulator Integration

With `--emulator` flag, the system:

1. Captures the FCEUX window with ScreenCaptureKit (`emulator/capture.py`), which hands over each picture as soon
   as it is shown. The terminal needs the Screen Recording permission
2. Uses the vision system to detect the board, current piece, preview, level and lines. The bot must decide from the
   screen only, so that it could also play a real NES; only the bridge's steering reads NES memory
3. Plans the placement when a new piece appears
4. Sends the steering target to the Lua bridge, which presses the buttons

### Scoring Versions

Two scoring systems available via `--scoring` flag:

- `v1`: Original scoring
- `v2`: Updated scoring system (default)

Used consistently across training and evaluation for fair comparison.

## Common Development Tasks

### Adding a New Bot Type

1. Create subclass of `BaseBot` in `bot/your_bot/`
2. Implement `get_best_move()` and `evaluate_move()` (`update_state()` is inherited)
3. Return `(best_move, time_taken, moves_considered)` from `get_best_move()`, with `best_move` a `BotMove`
4. Export the class from `bot/__init__.py` (required for `run.py` to import it)
5. Add to `run.py` bot selection logic in `get_bot()`
6. Test with `uv run python run.py --bot-model YourBot`

### Modifying Evaluation Functions

For WeightedBot, edit `bot/weighted_bot/evaluate.py`:

- Add new heuristic function
- Add corresponding weight to `Weights` dataclass
- Update `scoring_v2()` to incorporate new heuristic
- Mirror it in `fast_eval.py` (`_WEIGHT_ORDER` and `place_and_score()`) and in
  `rust/src/lib.rs`, the versions that training and playback actually use;
  `test_fast_eval.py` fails if any of them differ
- Retrain with GA to find optimal weight

### Training for Specific Metrics

The `--fitness` flag determines optimization target:

- `--fitness lines`: Maximize lines cleared (survival)
- `--fitness score`: Maximize game score (includes level multiplier)

Both use `GenomeFitness` in `train.py`, which plays several games per genome and averages the best
`--fitness-fraction` of them (default 0.33), or the worst with `--consistency`.

### Debugging Bot Decisions

Use `--stats` for a line per move. On the emulator, `--debug` adds detailed logging:

```bash
uv run python run.py --emulator --bot-model WeightedBotLines --stats --debug
```

This shows:

- Move selection time
- Number of moves considered
- Best move parameters
- Board state comparisons (if replanning occurs)
