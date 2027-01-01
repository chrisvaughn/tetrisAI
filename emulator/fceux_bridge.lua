-- FCEUX Lua bridge for TetrisAI bot
-- Reads commands from CMD_FILE each frame and drives joypad state.
--
-- Command format (written to CMD_FILE by Python):
--   press:<buttons>:<hold_frames>:<gap_frames>
--   press_seq:<step>|<step>|...:<hold_frames>:<gap_frames>
--   frame_seq:<frame>|<frame>|...
--   steer:<frames_per_row>:<py0>=<orient0>/<px0>,<py1>=<orient1>/<px1>,...
--   hold:<button>
--   release:<button>
--
-- steer = closed-loop reactive control (Phase 3). The bridge reads the live piece
-- state from NES RAM each frame and steers the real piece to a target: it turns the
-- piece to the waypoint's orientation and moves its pivot to the waypoint's column. The
-- waypoint is the first whose py >= the row the piece will be in when the button press
-- takes effect, so a piece can slide or rotate at the height where it fits. This is
-- robust to Python/vision/IPC latency because the loop reacts to the actual piece every
-- frame inside the emulator. A steer command buffers a target ("pending"); the bridge
-- promotes it to active the moment a piece is controllable, and stops when it locks.
--
-- Buttons are comma-separated NES names: A, B, start, select, up, down, left, right
-- For press_seq, each <step> is itself a comma-separated set of buttons to
-- press simultaneously; steps are executed back-to-back (hold+gap each) with
-- a single ack after the final step's gap completes. This lets Python send a
-- whole piece's keypress sequence as one blocking IPC round trip instead of
-- one per keypress.
-- For frame_seq, each <frame> is exactly ONE NES frame's button set (possibly
-- empty for a noop); empty fields between '|' are preserved. The bridge applies
-- one frame per entry with no hold/gap padding, so it replays a frame-accurate
-- placement plan verbatim. Single ack after the last frame.
-- After each command is consumed, acks by creating ACK_FILE.
--
-- State machine per frame (via emu.registerbefore):
--   idle      → read CMD_FILE → pressing / frameplay
--   pressing  → count down hold_frames → waiting
--   waiting   → count down gap_frames → idle (write ack), or advance to the
--               next queued step (press_seq) without acking
--   frameplay → apply one queued frame per NES frame → idle (write ack) after last
--   hold/release commands are processed in idle state with immediate ack

local CMD_FILE = "/tmp/fceux_tetris_cmd"
local ACK_FILE = "/tmp/fceux_tetris_ack"
local LEVEL_FILE = "/tmp/fceux_tetris_level" -- current level, rewritten when it changes
local DEBUG_FILE = "/tmp/fceux_tetris_debug.log"
local STEER_DEBUG = false -- set true to trace steering to DEBUG_FILE (per-frame piece state)

local function debug_log(msg)
    if not STEER_DEBUG then
        return
    end
    local f = io.open(DEBUG_FILE, "a")
    if f then
        f:write(msg .. "\n")
        f:close()
    end
end

local state = "idle"
local press_keys = {}
local hold_keys = {}
local press_frames_left = 0
local gap_frames_left = 0

-- press_seq queue: list of button-sets (tables), executed one per
-- pressing/waiting cycle using seq_hold_frames/seq_gap_frames.
local press_queue = {}
local press_queue_idx = 0
local seq_hold_frames = 0
local seq_gap_frames = 0

-- frame_seq queue: list of button-sets (tables), one applied per NES frame.
local frame_queue = {}
local frame_idx = 0

-- steer (closed-loop) state.
local RAM_PLAY_STATE = 0x0048 -- play state (controllable falling piece reads as 1, not 10)
local RAM_PIECE_X = 0x0060 -- current piece pivot column
local RAM_PIECE_Y = 0x0061 -- current piece pivot row
local RAM_ORIENT = 0x0042 -- orientation id (0-18; 0x13=19 sentinel)
local RAM_NEXT = 0x00BF -- next-piece id (changes when a piece locks)
local RAM_LEVEL = 0x0064 -- level number (raw byte, not BCD)
local PLAY_CONTROLLABLE = 1 -- $0048 value while the piece is falling/controllable
local MOVE_PERIOD = 1 -- release frames between taps (press 1 + release 1 = 1 move / 2 frames)
local prev_play = PLAY_CONTROLLABLE -- previous frame's play state, for spawn detection
local prev_py = 99 -- previous frame's pivot row, for spawn (py-reset) detection

local pending_waypoints = {} -- buffered [{py_end, orient, px}, ...]
local pending_frames_per_row = 1
local pending_set = false
local cur_waypoints = {} -- active waypoints
local cur_frames_per_row = 1 -- fall speed
local frames_in_row = 0 -- frames the piece has been seen in its current row
local steering = false -- currently steering a controllable piece
local cooldown = 0 -- frames to wait (release) before the next tap
local steer_dbg_frame = 0 -- counts steer frames for capped debug logging
-- Buttons to apply next frame. RAM reads only return valid values in registerafter (the
-- logger reads there too); joypad.set only takes effect in registerbefore. So we DECIDE in
-- registerafter (steer_decide) and APPLY in registerbefore (on_frame) — a 1-frame pipeline.
local steer_buttons = {}

local function write_ack()
    local f = io.open(ACK_FILE, "w")
    if f then
        f:write("ok\n")
        f:close()
    end
end

local function parse_buttons(s)
    local t = {}
    for btn in s:gmatch("[^,]+") do
        t[btn] = true
    end
    return t
end

-- Split on '|' KEEPING empty fields (a frame with no buttons is a noop frame).
local function split_frames(s)
    local frames = {}
    local start = 1
    while true do
        local sep = s:find("|", start, true)
        if sep then
            frames[#frames + 1] = parse_buttons(s:sub(start, sep - 1))
            start = sep + 1
        else
            frames[#frames + 1] = parse_buttons(s:sub(start))
            break
        end
    end
    return frames
end

local function build_buttons()
    local buttons = {}
    for k, _ in pairs(hold_keys) do
        buttons[k] = true
    end
    if state == "pressing" then
        for k, _ in pairs(press_keys) do
            buttons[k] = true
        end
    elseif state == "frameplay" then
        local set = frame_queue[frame_idx]
        if set then
            for k, _ in pairs(set) do
                buttons[k] = true
            end
        end
    end
    return buttons
end

local function read_command()
    local f = io.open(CMD_FILE, "r")
    if not f then return nil end
    local line = f:read("*l")
    f:close()
    os.remove(CMD_FILE)
    return line
end

local function process_command(line)
    -- split on ':'
    local parts = {}
    for p in line:gmatch("[^:]+") do
        parts[#parts + 1] = p
    end
    local cmd = parts[1]

    if cmd == "ping" then
        write_ack()

    elseif cmd == "press" then
        press_keys = parse_buttons(parts[2] or "")
        press_frames_left = tonumber(parts[3]) or 2
        gap_frames_left = tonumber(parts[4]) or 1
        state = "pressing"
        -- ack comes after gap completes

    elseif cmd == "press_seq" then
        press_queue = {}
        for step in (parts[2] or ""):gmatch("[^|]+") do
            press_queue[#press_queue + 1] = parse_buttons(step)
        end
        seq_hold_frames = tonumber(parts[3]) or 2
        seq_gap_frames = tonumber(parts[4]) or 1
        if #press_queue == 0 then
            write_ack()
        else
            press_queue_idx = 1
            press_keys = press_queue[press_queue_idx]
            press_frames_left = seq_hold_frames
            gap_frames_left = seq_gap_frames
            state = "pressing"
            -- ack comes after the final step's gap completes
        end

    elseif cmd == "frame_seq" then
        frame_queue = split_frames(parts[2] or "")
        if #frame_queue == 0 then
            write_ack()
        else
            frame_idx = 1
            state = "frameplay"
            -- ack comes after the last frame is applied
        end

    elseif cmd == "steer" then
        pending_frames_per_row = tonumber(parts[2]) or 1
        pending_waypoints = {}
        if parts[3] then
            for pair in parts[3]:gmatch("[^,]+") do
                local py, oid, px = pair:match("(%-?%d+)=(%d+)/(%-?%d+)")
                if py then
                    pending_waypoints[#pending_waypoints + 1] = { tonumber(py), tonumber(oid), tonumber(px) }
                end
            end
        end
        pending_set = true
        state = "steer"
        debug_log("steer cmd: n_wps=" .. #pending_waypoints)
        write_ack() -- ack = "target buffered" (steering runs autonomously; lock is detected via RAM)

    elseif cmd == "hold" then
        if parts[2] then
            hold_keys[parts[2]] = true
        end
        write_ack()

    elseif cmd == "release" then
        if parts[2] then
            hold_keys[parts[2]] = nil
        end
        write_ack()
    end
end

-- Orientation 17 and 19 are both "I vertical" (NES uses the 0x13 sentinel after some
-- rotations); treat them as equivalent so steering doesn't chase a phantom mismatch.
local function orient_matches(oid, target)
    if oid == target then return true end
    local i_vert = (oid == 17 or oid == 19) and (target == 17 or target == 19)
    return i_vert
end

-- Turning clockwise (A) goes to the next id. T, J and L have four orientations, starting at these
-- ids; the others have two at most, where A does everything.
local FIRST_ORIENT = { 0, 4, 13 }

-- The button for the shortest turn.
local function rotate_button(oid, target)
    for _, first in ipairs(FIRST_ORIENT) do
        if oid >= first and oid < first + 4 and (target - oid) % 4 == 3 then return "B" end
    end
    return "A"
end

local function waypoint_for_row(py)
    for _, wp in ipairs(cur_waypoints) do
        if wp[1] >= py then return wp end
    end
    return cur_waypoints[#cur_waypoints]
end

-- Runs in registerafter: RAM holds valid end-of-frame values here. Reads the live piece,
-- decides this piece's input, and stores it in steer_buttons for the next registerbefore.
local function steer_decide()
    if state ~= "steer" then
        return
    end
    -- New steer commands may arrive while we're steering (e.g. the next piece's target).
    local line = read_command()
    if line then process_command(line) end

    local buttons = {}
    for k, _ in pairs(hold_keys) do
        buttons[k] = true
    end

    local play = memory.readbyte(RAM_PLAY_STATE)
    local oid = memory.readbyte(RAM_ORIENT)
    local px = memory.readbyte(RAM_PIECE_X)
    local py = memory.readbyte(RAM_PIECE_Y)
    local nxt = memory.readbyte(RAM_NEXT)

    steer_dbg_frame = steer_dbg_frame + 1
    if steer_dbg_frame <= 200 then
        debug_log(
            "f="
                .. steer_dbg_frame
                .. " play="
                .. play
                .. " oid="
                .. oid
                .. " px="
                .. px
                .. " py="
                .. py
                .. " next="
                .. nxt
                .. " steering="
                .. tostring(steering)
        )
    end

    local controllable = (play == PLAY_CONTROLLABLE)

    -- New piece: the pivot row resets to the spawn area (py drops sharply). Stop steering so
    -- the next target gets adopted for the new piece. Robust to same-type next pieces.
    if py + 2 < prev_py then
        steering = false
    end
    frames_in_row = (py == prev_py) and frames_in_row + 1 or 1
    prev_py = py

    -- Python sees a piece only after it appears, so a target that is already waiting then was
    -- meant for the previous piece, which landed before it arrived.
    if controllable and prev_play ~= PLAY_CONTROLLABLE then
        steering = false
        pending_set = false
        frames_in_row = 1
    end
    prev_play = play

    if controllable then
        -- Adopt a buffered target when a controllable piece appears and we aren't steering one.
        if (not steering) and pending_set then
            cur_waypoints = pending_waypoints
            cur_frames_per_row = pending_frames_per_row
            steering = true
            pending_set = false
            cooldown = 0
            debug_log("adopt n_wps=" .. #cur_waypoints .. " at py=" .. py)
        end
        if steering then
            if cooldown > 0 then
                cooldown = cooldown - 1
            else
                -- Rotate AND translate in the same tap (NES processes A + direction
                -- together) so a piece needing both converges ~2x faster — critical for
                -- reaching far columns on a tall stack. Any transient pivot offset while
                -- mid-rotation self-corrects once rotation completes and we keep tracking
                -- the target column. No oscillation: we only ever tap toward the target.
                --
                -- A press decided now moves the piece in two frames' time. If the piece falls
                -- on the next frame, that is one row further down.
                local falls_next = frames_in_row >= cur_frames_per_row
                local wp = waypoint_for_row(falls_next and py + 1 or py)
                local tpx = wp and wp[3]
                local acted = false
                if wp and not orient_matches(oid, wp[2]) then
                    buttons[rotate_button(oid, wp[2])] = true
                    acted = true
                end
                if tpx and px < tpx then
                    buttons["right"] = true
                    acted = true
                elseif tpx and px > tpx then
                    buttons["left"] = true
                    acted = true
                end
                if acted then
                    cooldown = MOVE_PERIOD
                end
                -- aligned (orientation + column): no input, let gravity drop the piece
            end
        end
    end

    steer_buttons = buttons -- applied next frame in registerbefore
end

local function on_frame_inner()
    if state == "steer" then
        -- Apply the input decided last frame in steer_decide (registerafter).
        joypad.set(1, steer_buttons)
        return
    end

    if state == "pressing" then
        press_frames_left = press_frames_left - 1
        if press_frames_left <= 0 then
            press_keys = {}
            state = "waiting"
        end

    elseif state == "waiting" then
        gap_frames_left = gap_frames_left - 1
        if gap_frames_left <= 0 then
            if press_queue_idx > 0 and press_queue_idx < #press_queue then
                press_queue_idx = press_queue_idx + 1
                press_keys = press_queue[press_queue_idx]
                press_frames_left = seq_hold_frames
                gap_frames_left = seq_gap_frames
                state = "pressing"
            else
                press_queue = {}
                press_queue_idx = 0
                state = "idle"
                write_ack()
            end
        end

    elseif state == "frameplay" then
        -- The current frame's buttons were applied last build_buttons(); advance.
        frame_idx = frame_idx + 1
        if frame_idx > #frame_queue then
            frame_queue = {}
            frame_idx = 0
            state = "idle"
            write_ack()
        end

    elseif state == "idle" then
        local line = read_command()
        if line then
            process_command(line)
        end
    end

    joypad.set(1, build_buttons())
end

local function on_frame()
    local ok, err = pcall(on_frame_inner)
    if not ok then
        print("TetrisAI bridge error: " .. tostring(err))
        debug_log("ERROR: " .. tostring(err))
        if state == "steer" then
            -- Keep steering across a transient error; just drop this frame's tap.
            cooldown = 0
        else
            -- reset to idle so we can keep going
            state = "idle"
            press_keys = {}
            press_queue = {}
            press_queue_idx = 0
            frame_queue = {}
            frame_idx = 0
            write_ack()
        end
    end
end

local reported_level = nil

-- Python plans with the fall speed of this level.
local function report_level()
    local level = memory.readbyte(RAM_LEVEL)
    if level == reported_level then return end
    local f = io.open(LEVEL_FILE .. ".tmp", "w")
    if not f then return end
    f:write(level .. "\n")
    f:close()
    os.rename(LEVEL_FILE .. ".tmp", LEVEL_FILE)
    reported_level = level
end

local function on_frame_after()
    pcall(report_level)
    local ok, err = pcall(steer_decide)
    if not ok then
        print("TetrisAI bridge error (after): " .. tostring(err))
        debug_log("ERROR(after): " .. tostring(err))
        cooldown = 0
    end
end

-- Fresh debug log each load.
local _df = io.open(DEBUG_FILE, "w")
if _df then
    _df:close()
end

emu.registerbefore(on_frame) -- apply inputs (joypad.set works here)
emu.registerafter(on_frame_after) -- read RAM + decide steering (valid values here)
print("TetrisAI FCEUX bridge loaded. Waiting for commands on " .. CMD_FILE)
