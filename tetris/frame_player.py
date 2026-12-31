"""Deterministic frame-by-frame playback of a placement plan.

`step_piece` advances a piece through a per-frame action plan
(`Move.to_frame_sequence()` / `BotMove.to_frame_sequence()`), mirroring exactly the
gravity/input ordering the placement search assumed in `bot/weighted_bot/search.py`:
each frame the player's action is applied first, then gravity advances, and the piece
locks on the frame where it can no longer fall. Playing a plan through this stepper
therefore reproduces the same locked board the search recorded as the move's end_state.
"""

from .state import GameState


def step_piece(state: GameState, frame_seq):
    """Drive `state.current_piece` one frame at a time through `frame_seq`.

    Yields `locked` (bool) after each frame so callers can render mid-flight. Stops as
    soon as the piece locks. `frame_seq` is a list of one-tuples, e.g. `[("rot_cw",),
    ("noop",), ("move_left",), ...]` — one entry per NES frame.

    `GameState.move_down()` places the piece on the board when it can't fall further,
    which is the lock signal.
    """
    fpc = state.frames_per_cell if state.frames_per_cell > 0 else 1
    gravity_ctr = 0

    for (action,) in frame_seq:
        if action != "noop":
            getattr(state, action)()  # legal by construction (the search validated it)
        gravity_ctr += 1
        locked = False
        if gravity_ctr == fpc:
            if not state.move_down():  # couldn't fall -> piece is placed -> locked
                locked = True
            gravity_ctr = 0
        yield locked
        if locked:
            return

    # Defensive: a well-formed search plan always ends on the lock frame above, so this
    # only runs for degenerate input (empty plan / frames_per_cell == 0). Settle the
    # piece now; the final move_down() that returns False places it on the board.
    while state.move_down():
        pass
    yield True
