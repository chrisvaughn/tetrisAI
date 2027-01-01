//! Rust port of `bot/weighted_bot/fast_eval.py`: placement search, v2 scoring and lookahead.
//!
//! Results must equal the Python version exactly, so floats are combined in the same order
//! and candidates are generated and sorted in the same order. See that file for the reasoning
//! behind the algorithm, and tests/bot/weighted_bot/test_fast_eval.py for the checks.

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::cmp::Ordering;

const ROWS: usize = 20;
const COLS: usize = 10;
const FULL_ROW: u32 = (1 << COLS) - 1;
const ALL_ROWS: u32 = (1 << ROWS) - 1;
const SPAWN_COLS: u32 = 0b1111000;
const SPAWN_X: i32 = 3;
const SPAWN_Y: i32 = -2;
/// x positions are stored as bits, offset so that they are never negative.
const X_OFF: i32 = 4;
const ANY_X: u32 = (1 << (COLS as i32 + 2 * X_OFF)) - 1;
/// Rows below the floor that a piece's cells can reach during a fit test.
const FLOOR: usize = 8;
const NO_NODE: u32 = u32::MAX;
const ACTIONS: [&str; 4] = ["move_left", "move_right", "rot_cw", "rot_ccw"];

type Cells = [(i32, i32); 4]; // (row, col)
type PyPiece = Vec<Vec<(i32, i32)>>; // cells per rotation, as passed from Python

/// Filled/empty changes along a row, counting the walls as filled.
fn row_transitions(r: u32) -> i32 {
    (((r ^ (r >> 1)) & (FULL_ROW >> 1)).count_ones() + (!r & 1) + ((!r >> (COLS - 1)) & 1)) as i32
}

/// Sum of the positions of the set bits.
fn sum_of_bits(mut mask: u32) -> i32 {
    let mut sum = 0;
    while mask != 0 {
        sum += mask.trailing_zeros() as i32;
        mask &= mask - 1;
    }
    sum
}

#[derive(Clone, Copy, Default)]
struct Column {
    peak: i32,
    holes: i32,
    weighted_holes: i32,
    cells: i32, // below the peak
    weighted_cells: i32,
}

impl Column {
    fn new(col: u32) -> Self {
        if col == 0 {
            return Column {
                peak: ROWS as i32,
                ..Default::default()
            };
        }
        let peak = col.trailing_zeros();
        let below = ALL_ROWS & !((2 << peak) - 1);
        let (cells, holes) = (col & below, !col & below);
        Column {
            peak: peak as i32,
            holes: holes.count_ones() as i32,
            weighted_holes: sum_of_bits(holes),
            cells: cells.count_ones() as i32,
            weighted_cells: sum_of_bits(cells),
        }
    }
}

#[derive(Clone, Copy)]
struct Board {
    rows: [u32; ROWS],
    cols: [u32; COLS],
    info: [Column; COLS],
    transitions: i32,
}

impl Board {
    fn new(rows: [u32; ROWS]) -> Self {
        let mut cols = [0; COLS];
        for (r, row) in rows.iter().enumerate() {
            for (c, col) in cols.iter_mut().enumerate() {
                *col |= ((row >> c) & 1) << r;
            }
        }
        let transitions = rows.iter().map(|&r| row_transitions(r)).sum();
        Board {
            rows,
            cols,
            info: cols.map(Column::new),
            transitions,
        }
    }
}

// Positions in _WEIGHT_ORDER.
const LINES: usize = 0;
const BURN: usize = 13;

struct Params {
    weights: [f64; 14],
    move_cost: f64,
    burn_danger_height: i32,
    frames_per_cell: u32,
    period: u32,
}

impl Params {
    /// Evaluator._burn_value, for the stack height after clearing.
    fn burn(&self, lines: i32, height: i32) -> f64 {
        let danger = self.burn_danger_height;
        if (1..4).contains(&lines) && height < danger {
            lines as f64 * ((danger - height) as f64 / danger as f64)
        } else {
            0.0
        }
    }
}

/// Lock `cells` at (x, y). Returns (v2 score without move_cost, lines cleared, resulting board).
fn place_and_score(board: &Board, cells: &Cells, x: i32, y: i32, params: &Params) -> (f64, i32, Board) {
    let mut b = *board;
    let (mut touched_rows, mut touched_cols) = (0u32, 0u32);
    for &(cy, cx) in cells {
        let r = y + cy;
        if r >= 0 {
            let (r, c) = (r as usize, (x + cx) as usize);
            b.rows[r] |= 1 << c;
            b.cols[c] |= 1 << r;
            touched_rows |= 1 << r;
            touched_cols |= 1 << c;
        }
    }
    while touched_rows != 0 {
        let r = touched_rows.trailing_zeros() as usize;
        b.transitions += row_transitions(b.rows[r]) - row_transitions(board.rows[r]);
        touched_rows &= touched_rows - 1;
    }
    while touched_cols != 0 {
        let c = touched_cols.trailing_zeros() as usize;
        b.info[c] = Column::new(b.cols[c]);
        touched_cols &= touched_cols - 1;
    }

    // Holes and cell counts are measured before full lines are cleared, everything else after.
    let mut total = Column::default();
    for i in &b.info {
        total.holes += i.holes;
        total.weighted_holes += i.weighted_holes;
        total.cells += i.cells;
        total.weighted_cells += i.weighted_cells;
    }

    let mut covered = total.holes;
    let lines = b.rows.iter().filter(|&&r| r == FULL_ROW).count();
    if lines > 0 {
        let mut rows = [0; ROWS];
        let kept = b.rows.iter().filter(|&&r| r != FULL_ROW);
        for (to, &row) in (lines..).zip(kept) {
            rows[to] = row;
        }
        b = Board::new(rows);
        covered = b.info.iter().map(|i| i.holes).sum();
    }

    let last = COLS - 1;
    let (mut top, mut bottom, mut others_bottom, mut peak_sum) = (ROWS as i32, 0, 0, 0);
    let (mut roughness, mut deep_wells, mut well_cells, mut left) = (0, 0, 0, 0);
    for c in 0..COLS {
        let peak = b.info[c].peak;
        top = top.min(peak);
        bottom = bottom.max(peak);
        if c < last {
            others_bottom = bottom;
        }
        peak_sum += peak;
        let drop_left = peak - left; // the walls count as peak row 0
        let drop_right = if c < last { peak - b.info[c + 1].peak } else { peak };
        if c > 0 {
            roughness += drop_left.abs();
        }
        let depth = drop_left.min(drop_right);
        if depth > 0 {
            well_cells += depth;
            if depth >= 3 && c < last {
                deep_wells += 1; // Board.deep_well_count skips the last column
            }
        }
        left = peak;
    }
    let height = ROWS as i32 - top;
    let right_well = (b.info[last].peak - others_bottom).clamp(0, 4);
    let lines = lines as i32;

    // Same order as _WEIGHT_ORDER.
    let values = [
        lines as f64,
        well_cells as f64,
        deep_wells as f64,
        total.holes as f64,
        total.weighted_holes as f64,
        ((ROWS * COLS) as i32 - peak_sum) as f64,
        roughness as f64,
        b.transitions as f64,
        (bottom - top) as f64,
        height as f64,
        total.cells as f64,
        total.weighted_cells as f64,
        right_well as f64,
        params.burn(lines, height),
    ];
    let mut score = 0.0;
    for (w, v) in params.weights.iter().zip(values) {
        score += w * v;
    }

    if covered > 0 {
        // With no covered cell, nothing can be sealed off from the top.
        let mut unreachable = 0;
        let mut reachable = FULL_ROW;
        for row in &b.rows[top as usize..] {
            let empty = row ^ FULL_ROW;
            reachable &= empty;
            loop {
                let spread = (reachable | (reachable << 1) | (reachable >> 1)) & empty;
                if spread == reachable {
                    break;
                }
                reachable = spread;
            }
            unreachable += (empty ^ reachable).count_ones();
        }
        if unreachable > 0 {
            score -= (1000 * unreachable) as f64;
        }
    }
    let spawn_blocked = (b.rows[0] & SPAWN_COLS).count_ones() + (b.rows[1] & SPAWN_COLS).count_ones();
    if spawn_blocked > 0 {
        score -= (1000 * spawn_blocked) as f64;
    }
    (score, lines, b)
}

/// A piece position within one frame of the search.
#[derive(Clone, Copy)]
struct Entry {
    rot: u8,
    x: u8, // offset by X_OFF
    node: u32,
    presses: u16,
    last_input_y: i32,
}

/// One button press, linked to the press before it.
struct Node {
    parent: u32,
    frame: u32,
    action: u8,
}

#[derive(Clone, Copy)]
struct Lock {
    rot: usize,
    x: i32,
    y: i32,
    node: u32,
    presses: u16,
    last_input_y: i32,
    frames: u32,
}

/// Buffers reused between searches.
#[derive(Default)]
struct Search {
    layer: Vec<Entry>,
    next: Vec<Entry>,
    nodes: Vec<Node>,
    locks: Vec<Lock>,
}

impl Search {
    /// Fills `self.locks` with every reachable lock position, in the reference order.
    /// Button presses are only recorded if `record`; the lookahead never needs them.
    fn run(&mut self, rows: &[u32; ROWS], cells: &[Cells], start: (usize, i32, i32), params: &Params, record: bool) {
        let n_rot = cells.len();
        let mut empty = [0u32; ROWS + FLOOR];
        for (e, row) in empty.iter_mut().zip(rows) {
            *e = (row ^ FULL_ROW) << X_OFF;
        }
        // Per rotation, the mask of x positions where the piece fits with its corner at `y`.
        let fits = |y: i32| {
            let mut masks = [0u32; 4];
            for (mask, shape) in masks.iter_mut().zip(cells) {
                *mask = shape
                    .iter()
                    .filter(|(cy, _)| y + cy >= 0)
                    .fold(ANY_X, |m, &(cy, cx)| m & (empty[(y + cy) as usize] >> cx));
            }
            masks
        };

        self.nodes.clear();
        self.locks.clear();
        self.layer.clear();
        let (rot, x, mut y) = start;
        self.layer.push(Entry {
            rot: rot as u8,
            x: (x + X_OFF) as u8,
            node: NO_NODE,
            presses: 0,
            last_input_y: y,
        });
        let mut fit = fits(y);
        let mut frame = 0;
        while !self.layer.is_empty() {
            if frame % params.period == 0 {
                self.next.clear();
                let mut seen = [0u32; 4];
                for &e in &self.layer {
                    let (r, bit) = (e.rot as usize, 1u32 << e.x);
                    if seen[r] & bit == 0 {
                        seen[r] |= bit;
                        self.next.push(e);
                    }
                    let (cw, ccw) = ((r + 1) % n_rot, (r + n_rot - 1) % n_rot);
                    let moves = [
                        (r, bit >> 1, e.x.wrapping_sub(1)),
                        (r, bit << 1, e.x + 1),
                        (cw, bit, e.x),
                        (ccw, bit, e.x),
                    ];
                    for (action, (rot, bit, x)) in moves.into_iter().enumerate() {
                        if fit[rot] & !seen[rot] & bit == 0 {
                            continue;
                        }
                        seen[rot] |= bit;
                        let mut node = NO_NODE;
                        if record {
                            node = self.nodes.len() as u32;
                            self.nodes.push(Node {
                                parent: e.node,
                                frame,
                                action: action as u8,
                            });
                        }
                        self.next.push(Entry {
                            rot: rot as u8,
                            x,
                            node,
                            presses: e.presses + 1,
                            last_input_y: y,
                        });
                    }
                }
                std::mem::swap(&mut self.layer, &mut self.next);
            }
            frame += 1;
            if frame % params.frames_per_cell == 0 {
                let below = fits(y + 1);
                let locks = &mut self.locks;
                self.layer.retain(|e| {
                    let falls = (below[e.rot as usize] >> e.x) & 1 == 1;
                    if !falls {
                        locks.push(Lock {
                            rot: e.rot as usize,
                            x: e.x as i32 - X_OFF,
                            y,
                            node: e.node,
                            presses: e.presses,
                            last_input_y: e.last_input_y,
                            frames: frame,
                        });
                    }
                    falls
                });
                y += 1;
                fit = below;
            }
        }
    }

    fn inputs(&self, lock: &Lock) -> Vec<&'static str> {
        let mut inputs = vec!["noop"; lock.frames as usize];
        let mut node = lock.node;
        while node != NO_NODE {
            let n = &self.nodes[node as usize];
            inputs[n.frame as usize] = ACTIONS[n.action as usize];
            node = n.parent;
        }
        inputs
    }
}

struct Candidate {
    score: f64,
    lines: i32,
    board: Board,
    lock: Lock,
}

fn descending(a: f64, b: f64) -> Ordering {
    b.partial_cmp(&a).unwrap_or(Ordering::Equal)
}

fn parse_piece(rotations: PyPiece) -> PyResult<Vec<Cells>> {
    if rotations.is_empty() || rotations.len() > 4 {
        return Err(PyValueError::new_err("a piece needs 1 to 4 rotations"));
    }
    rotations
        .into_iter()
        .map(|r| {
            if r.iter().any(|&(cy, cx)| !(0..5).contains(&cy) || !(0..5).contains(&cx)) {
                return Err(PyValueError::new_err("piece cells must lie in a 5x5 shape"));
            }
            r.try_into()
                .map_err(|_| PyValueError::new_err("a piece needs exactly 4 cells"))
        })
        .collect()
}

/// (score, lines, rot, x, y, presses, last_input_y, inputs per frame)
type Ranked = (f64, i32, usize, i32, i32, u16, i32, Vec<&'static str>);

/// The best `limit` moves (default: all) for a piece, best first, and how many were considered.
///
/// `rows` are masks with bit c set iff column c is filled. A piece is its (row, col) cells per
/// rotation. `start` is (rotation, x, y). `following` is the next piece and its spawn rotation,
/// or None to score without lookahead.
#[pyfunction]
#[pyo3(signature = (rows, piece, start, following, weights, move_cost, frames_per_cell, period, lookahead, beam_width, burn_danger_height, limit=None))]
#[allow(clippy::too_many_arguments)]
fn rank_moves(
    rows: [u32; ROWS],
    piece: PyPiece,
    start: (usize, i32, i32),
    following: Option<(PyPiece, usize)>,
    weights: [f64; 14],
    move_cost: f64,
    frames_per_cell: u32,
    period: u32,
    lookahead: bool,
    beam_width: Option<usize>,
    burn_danger_height: i32,
    limit: Option<usize>,
) -> PyResult<(Vec<Ranked>, usize)> {
    let piece = parse_piece(piece)?;
    let (start_rot, start_x, start_y) = start;
    if start_rot >= piece.len() || !(-X_OFF..COLS as i32).contains(&start_x) || !(-4..ROWS as i32).contains(&start_y) {
        return Err(PyValueError::new_err("start position is off the board"));
    }
    if frames_per_cell == 0 || period == 0 || rows.iter().any(|&r| r > FULL_ROW) {
        return Err(PyValueError::new_err("invalid timing or board"));
    }
    let params = Params {
        weights,
        move_cost,
        burn_danger_height,
        frames_per_cell,
        period,
    };
    let board = Board::new(rows);

    let mut search = Search::default();
    search.run(&board.rows, &piece, start, &params, true);
    let mut candidates = Vec::with_capacity(search.locks.len());
    for &lock in &search.locks {
        let cells = &piece[lock.rot];
        // Only a bad start position can lead here. Cells above the board are never bounds-checked.
        let outside = |&(cy, cx): &(i32, i32)| {
            let (r, c) = (lock.y + cy, lock.x + cx);
            r >= ROWS as i32 || (r >= 0 && !(0..COLS as i32).contains(&c))
        };
        if cells.iter().any(outside) {
            return Err(PyValueError::new_err("piece starts outside the board"));
        }
        let (score, lines, after) = place_and_score(&board, cells, lock.x, lock.y, &params);
        candidates.push(Candidate {
            score: score + params.move_cost * lock.presses as f64,
            lines,
            board: after,
            lock,
        });
    }

    if lookahead {
        candidates.sort_by(|a, b| descending(a.score, b.score)); // stable, like Python's sort
        if let Some(width) = beam_width.filter(|&w| w > 0) {
            candidates.truncate(width);
        }
        if let Some((next_piece, next_rot)) = following {
            let next_piece = parse_piece(next_piece)?;
            let spawn = next_piece
                .get(next_rot)
                .ok_or_else(|| PyValueError::new_err("bad spawn rotation"))?;
            let mut next_search = Search::default();
            for candidate in &mut candidates {
                let after = &candidate.board;
                let game_over = spawn.iter().any(|&(cy, cx)| {
                    cy + SPAWN_Y >= 0 && (after.rows[(cy + SPAWN_Y) as usize] >> (cx + SPAWN_X)) & 1 == 1
                });
                if game_over {
                    continue; // keep the first-level score
                }
                next_search.run(&after.rows, &next_piece, (next_rot, SPAWN_X, SPAWN_Y), &params, false);
                let best = next_search
                    .locks
                    .iter()
                    .map(|l| {
                        place_and_score(after, &next_piece[l.rot], l.x, l.y, &params).0
                            + params.move_cost * l.presses as f64
                    })
                    .fold(f64::NEG_INFINITY, f64::max);
                if best > f64::NEG_INFINITY {
                    // Terms the final board no longer shows, see Evaluator._event_score.
                    let peak = after.info.iter().map(|i| i.peak).min().unwrap_or(0);
                    let events = params.weights[LINES] * candidate.lines as f64
                        + params.weights[BURN] * params.burn(candidate.lines, ROWS as i32 - peak)
                        + params.move_cost * candidate.lock.presses as f64;
                    candidate.score = events + best;
                }
            }
        }
    }

    let n_rot = piece.len();
    let tie_break = |c: &Candidate| ((c.lock.x - start_x).abs(), (c.lock.rot + n_rot - start_rot) % n_rot);
    candidates.sort_by(|a, b| {
        (b.lines == 4)
            .cmp(&(a.lines == 4))
            .then(descending(a.score, b.score))
            .then(b.lines.cmp(&a.lines))
            .then(tie_break(a).cmp(&tie_break(b)))
    });
    let ranked = candidates
        .iter()
        .take(limit.unwrap_or(usize::MAX))
        .map(|c| {
            let l = &c.lock;
            (
                c.score,
                c.lines,
                l.rot,
                l.x,
                l.y,
                l.presses,
                l.last_input_y,
                search.inputs(l),
            )
        })
        .collect();
    Ok((ranked, candidates.len()))
}

#[pymodule]
fn tetris_fast(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(rank_moves, m)?)
}

// Checks of single functions. That whole moves match the Python versions is tested from
// Python, in tests/bot/weighted_bot/test_fast_eval.py.
#[cfg(test)]
mod tests {
    use super::*;

    /// The I piece standing upright.
    const UPRIGHT_I: Cells = [(0, 0), (1, 0), (2, 0), (3, 0)];
    const LAST_COL: u32 = 1 << (COLS - 1);

    /// A board with the given rows at the bottom ('#' is filled) and nothing above.
    fn board(bottom_rows: &[&str]) -> Board {
        let mut rows = [0; ROWS];
        for (row, text) in rows[ROWS - bottom_rows.len()..].iter_mut().zip(bottom_rows) {
            assert_eq!(text.len(), COLS);
            for (c, cell) in text.chars().enumerate() {
                if cell == '#' {
                    *row |= 1 << c;
                }
            }
        }
        Board::new(rows)
    }

    /// Params where only the weight at `index` counts.
    fn only(index: usize) -> Params {
        let mut weights = [0.0; 14];
        weights[index] = 1.0;
        Params {
            weights,
            move_cost: 0.0,
            burn_danger_height: 10,
            frames_per_cell: 2,
            period: 1,
        }
    }

    #[test]
    fn row_transitions_counts_changes_between_the_walls() {
        assert_eq!(row_transitions(0), 2); // one at each wall
        assert_eq!(row_transitions(FULL_ROW), 0);
        for row in 0..=FULL_ROW {
            let mut cells = vec![true];
            cells.extend((0..COLS).map(|c| (row >> c) & 1 == 1));
            cells.push(true);
            let changes = cells.windows(2).filter(|pair| pair[0] != pair[1]).count();
            assert_eq!(row_transitions(row), changes as i32, "row {row:010b}");
        }
    }

    #[test]
    fn sum_of_bits_adds_bit_positions() {
        assert_eq!(sum_of_bits(0), 0);
        assert_eq!(sum_of_bits(0b1), 0);
        assert_eq!(sum_of_bits(0b101010), 1 + 3 + 5);
        assert_eq!(sum_of_bits(ALL_ROWS), (0..20).sum::<i32>());
    }

    #[test]
    fn empty_column_peaks_at_the_floor() {
        let c = Column::new(0);
        assert_eq!((c.peak, c.holes, c.cells), (ROWS as i32, 0, 0));
    }

    #[test]
    fn full_column_has_no_holes() {
        let c = Column::new(ALL_ROWS);
        assert_eq!((c.peak, c.holes, c.weighted_holes), (0, 0, 0));
        assert_eq!((c.cells, c.weighted_cells), (19, (1..20).sum::<i32>()));
    }

    #[test]
    fn column_measures_holes_and_cells_below_the_peak() {
        // Filled at rows 15, 17 and 19, so rows 16 and 18 are holes.
        let c = Column::new(1 << 15 | 1 << 17 | 1 << 19);
        assert_eq!((c.peak, c.holes, c.weighted_holes), (15, 2, 16 + 18));
        assert_eq!((c.cells, c.weighted_cells), (2, 17 + 19));
    }

    #[test]
    fn new_board_has_matching_row_and_column_masks() {
        let b = board(&["#.........", "##.......#"]);
        for r in 0..ROWS {
            for c in 0..COLS {
                assert_eq!((b.rows[r] >> c) & 1, (b.cols[c] >> r) & 1, "row {r}, column {c}");
            }
        }
        assert_eq!(b.cols[0], 1 << 18 | 1 << 19);
        assert_eq!((b.info[0].peak, b.info[1].peak, b.info[2].peak), (18, 19, 20));
        assert_eq!(b.transitions, 20 * 2); // each of these rows has two, like an empty one
    }

    #[test]
    fn placing_a_piece_clears_full_lines_and_keeps_the_original() {
        for n in 0..=4 {
            let before = board(&vec!["#########."; n]);
            let rows = before.rows;
            let (score, lines, after) = place_and_score(&before, &UPRIGHT_I, 9, 16, &only(LINES));

            assert_eq!(lines, n as i32);
            assert_eq!(score, n as f64);
            assert_eq!(before.rows, rows, "the board passed in must not change");

            // What is left of the piece drops to the floor.
            let mut expected = [0; ROWS];
            expected[16 + n..].fill(LAST_COL);
            assert_eq!(after.rows, expected);
        }
    }

    #[test]
    fn lines_above_a_cleared_one_move_down() {
        let before = board(&["#.........", "#########.", "##........"]);
        let (_, lines, after) = place_and_score(&before, &UPRIGHT_I, 9, 16, &only(LINES));
        assert_eq!(lines, 1);
        assert_eq!(after.rows, board(&[".........#", "#........#", "##.......#"]).rows);
    }

    #[test]
    fn updated_board_equals_one_built_from_scratch() {
        for before in [board(&["#.#.#.#.#.", "##.####..#"]), board(&["#########."])] {
            for x in [1, 4, 9] {
                let (_, _, after) = place_and_score(&before, &UPRIGHT_I, x, 14, &only(LINES));
                let fresh = Board::new(after.rows);
                assert_eq!(after.cols, fresh.cols);
                assert_eq!(after.transitions, fresh.transitions);
                let info = |b: &Board| {
                    b.info
                        .map(|i| (i.peak, i.holes, i.weighted_holes, i.cells, i.weighted_cells))
                };
                assert_eq!(info(&after), info(&fresh));
            }
        }
    }

    #[test]
    fn cells_above_the_board_are_dropped() {
        let (_, _, after) = place_and_score(&board(&[]), &UPRIGHT_I, 0, -2, &only(LINES));
        assert_eq!(after.cols[0], 0b11);
    }

    #[test]
    fn burn_counts_one_to_three_lines_and_fades_with_height() {
        let params = only(BURN); // danger height 10
        for (lines, height, expected) in [
            (0, 0, 0.0),
            (1, 0, 1.0),
            (2, 0, 2.0),
            (3, 0, 3.0),
            (4, 0, 0.0), // a tetris is never a burn
            (2, 5, 1.0), // halfway to the danger height
            (2, 10, 0.0),
            (2, 15, 0.0),
        ] {
            assert_eq!(params.burn(lines, height), expected, "{lines} lines at height {height}");
        }
    }

    #[test]
    fn burn_weight_applies_to_the_height_after_clearing() {
        let before = board(&["#########."]);
        let (score, _, _) = place_and_score(&before, &UPRIGHT_I, 9, 16, &only(BURN));
        assert_eq!(score, 0.7); // one line, 3 rows left of 10
    }
}
