"""Runs the real fceux_bridge.lua against a small model of the NES (no emulator needed).

The model has the timing measured on FCEUX: buttons set before a frame move the piece in the
frame after it, and each frame shifts, then rotates, then drops the piece.
"""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from lupa import lua51

from bot.weighted_bot.search import apply_placement, find_all_placements
from emulator.nes_targeting import piece_to_nes, target_for
from tetris import Board, GameState, Tetrominoes
from tetris.constants import REACTION_FRAMES_FCEUX

BRIDGE = Path(__file__).parents[2] / "emulator" / "fceux_bridge.lua"
CMD_FILE = "/tmp/fceux_tetris_cmd"
FALLING, LOCKED = 1, 8
ACTIONS = {"left": "move_left", "right": "move_right", "A": "rot_cw", "B": "rot_ccw"}


class BridgeHarness:
    """The bridge with its files, the NES memory and the joypad replaced."""

    def __init__(self):
        self.lua = lua51.LuaRuntime()
        self.command = None
        self.ram = {0x0048: LOCKED, 0x0042: 0, 0x0060: 5, 0x0061: 18, 0x00BF: 0, 0x0064: 19}
        self.buttons = set()
        self.errors = []
        g = self.lua.globals()
        g.read_ram = lambda address: self.ram[address]
        g.set_buttons = lambda names: setattr(self, "buttons", set(names.split()))
        g.take_command = self._take_command
        g.print = lambda *args: self.errors.append(args) if "error" in str(args) else None
        self.lua.execute("""
            memory = { readbyte = function(a) return read_ram(a) end }
            joypad = { set = function(_, t)
                local names = {}
                for name in pairs(t) do names[#names + 1] = name end
                set_buttons(table.concat(names, " "))
            end }
            emu = { registerbefore = function(f) before = f end, registerafter = function(f) after = f end }
            local sink = { write = function() end, close = function() end }
            io = { open = function(path, mode)
                if mode ~= "r" then return sink end
                local line = take_command(path)
                return line and { read = function() return line end, close = function() end }
            end }
            os = { remove = function() end, rename = function() end }
        """)
        self.lua.execute(BRIDGE.read_text())
        # The first command switches the bridge to steering; it is for no piece.
        self.command = "steer:2:99=0/5"
        for _ in range(3):
            g.before()
            g.after()

    def _take_command(self, path):
        if path != CMD_FILE:
            return None
        line, self.command = self.command, None
        return line

    def drop(self, state, waypoints, arrives):
        """Steer state's piece until it locks, sending the target once it has been visible for
        `arrives` frames. Returns the buttons pressed."""
        bridge, frames_per_row = self.lua.globals(), state.frames_per_cell
        log = []
        before_last, last = set(), set()  # buttons of the previous two frames
        frame, falling = 0, True
        while True:
            self.ram[0x0048] = FALLING if falling else LOCKED
            self.ram[0x0042], self.ram[0x0060], self.ram[0x0061] = piece_to_nes(state.current_piece)
            if frame == arrives:
                targets = ",".join(f"{py}={oid}/{px}" for py, oid, px in waypoints)
                self.command = f"steer:{frames_per_row}:{targets}"
            bridge.after()
            assert not self.errors
            if not falling:
                return log

            bridge.before()
            for button in sorted(last - before_last, key=("left", "right", "A", "B").index):
                getattr(state, ACTIONS[button])()
                log.append(button)
            before_last, last = last, self.buttons
            frame += 1
            if frame % frames_per_row == 0:
                falling = state.move_down()


def make_state(piece_name, board, frames_per_cell):
    gs = GameState()
    gs.board = Board(board=board.copy())
    gs.current_piece = next(p for p in Tetrominoes if p.name == piece_name).clone()
    gs.current_piece.set_position(6, 1)
    gs.current_piece.current_shape_idx = gs.current_piece.default_shape_idx
    gs.frames_per_cell = frames_per_cell
    gs.reaction_frames = REACTION_FRAMES_FCEUX
    return gs


def overhang_board(seed):
    """Uneven columns with some cells missing under the surface, so pieces can slide and turn into gaps."""
    rng = np.random.default_rng(seed)
    board = np.zeros((20, 10), dtype=int)
    for col, height in enumerate(rng.integers(2, 8, size=10)):
        board[20 - height :, col] = 1
        if height > 3:
            board[20 - height + 1 : 20 - height + 1 + rng.integers(0, 4), col] = 0
    return board


def planned_board(state, placement):
    state = state.clone()
    apply_placement(state, placement)
    return state.board.board != 0


def play_all(frames_per_cell, arrives):
    """Steers every placement on a few boards: lists of (landed as planned, waypoints, buttons)."""
    bridge = BridgeHarness()
    results = []
    for seed in range(4):
        board = overhang_board(seed)
        for name in "tjlszio":
            state = make_state(name, board, frames_per_cell)
            for placement in find_all_placements(state):
                waypoints = target_for(SimpleNamespace(input_sequence=placement.inputs), state)
                played = state.clone()
                buttons = bridge.drop(played, waypoints, arrives)
                landed = np.array_equal(played.board.board != 0, planned_board(state, placement))
                results.append((landed, waypoints, buttons))
    return results


@pytest.mark.parametrize(
    ("frames_per_cell", "arrives", "late_landed"),
    # At level 29 a target that arrives on frame 4 is a row too late for a few of the moves.
    [(2, 3, 1.0), (2, 4, 1.0), (1, 3, 1.0), (1, 4, 0.9)],
)
def test_pieces_land_as_planned(frames_per_cell, arrives, late_landed):
    results = play_all(frames_per_cell, arrives)
    straight = [landed for landed, waypoints, _ in results if len(waypoints) == 1]
    late = [landed for landed, waypoints, _ in results if len(waypoints) > 1]
    late_rotations = [waypoints for _, waypoints, _ in results if len({oid for _, oid, _ in waypoints}) > 1]
    assert len(late_rotations) > 20  # the boards do ask for them
    assert all(straight)
    assert np.mean(late) >= late_landed


def test_turns_counter_clockwise_when_that_is_shorter():
    bridge = BridgeHarness()
    state = make_state("t", np.zeros((20, 10), dtype=int), 2)
    assert bridge.drop(state, [(99, 1, 5)], arrives=3) == ["B"]
