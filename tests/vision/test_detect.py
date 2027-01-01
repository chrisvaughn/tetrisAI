import os

import cv2
import numpy as np
import pytest

from tetris import Board, GameState, Tetrominoes
from vision import FCEUX_OFFSETS, Detectorist, detect

cur_dir = os.path.dirname(os.path.abspath(__file__))
image_path = os.path.join(cur_dir, "images")

detect_results = {
    "image1.png": {
        "next_piece": "l",
        "current_piece": "t",
        "board": np.zeros((20, 10), dtype=int),
    },
    "image2.png": {
        "next_piece": "s",
        "current_piece": "t",
        "board": np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 1, 1, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
            ]
        ),
    },
    "image3.png": {
        "next_piece": "t",
        "current_piece": "i",
        "board": np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 1, 0, 1, 0, 0, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            ]
        ),
    },
    "image4.png": {
        "next_piece": "z",
        "current_piece": "t",
        "board": np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [1, 1, 0, 0, 0, 0, 0, 0, 1, 0],
                [1, 1, 1, 0, 1, 0, 0, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
                [1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            ]
        ),
    },
    # "image5.png": {
    #     "next_piece": "t",
    #     "current_piece": "i",
    # },
    "image6.png": {
        "next_piece": "l",
        "current_piece": "o",
    },
    # "image7.png": {
    #     "next_piece": "s",
    #     "current_piece": "j",
    # },
    # "image8.png": {
    #     "next_piece": "z",
    #     "current_piece": "t",
    #     "board": np.zeros((20, 10), dtype=int),
    # },
    "image9.png": {
        "next_piece": "i",
        "current_piece": "s",
    },
    "image10.png": {
        "next_piece": "t",
        "current_piece": "j",
        "board": np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 0, 1, 1, 1, 1, 1],
            ]
        ),
    },
    # "image11.png": {
    #     "next_piece": "z",
    #     "current_piece": "t",
    #     "board": np.zeros((20, 10), dtype=int),
    # },
    "image12.png": {
        "next_piece": "i",
        "current_piece": "s",
    },
    "image13.png": {
        "next_piece": "t",
        "current_piece": "j",
        "board": np.array(
            [
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
                [0, 0, 1, 1, 1, 0, 0, 1, 0, 0],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [0, 1, 1, 1, 1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 0, 1, 1, 1, 1, 1],
            ]
        ),
    },
    "image14.png": {
        "next_piece": "o",
        "current_piece": "s",
        "board": np.zeros((20, 10), dtype=int),
    },
    "image15.png": {
        "next_piece": "j",
        "current_piece": "z",
    },
}


def test_detectorist():
    for image, tc in detect_results.items():
        print(f"Image: {image}")
        img = cv2.imread(os.path.join(image_path, image), cv2.IMREAD_GRAYSCALE)
        if img.shape[0] > 240:
            img = cv2.resize(img, (256, 240), interpolation=cv2.INTER_AREA)

        data = np.asarray(img)
        d = Detectorist()
        d.update(data)
        assert d.current_piece.name == tc["current_piece"]
        d.detect_next_piece()
        assert d.next_piece.name == tc["next_piece"]
        if "board" in tc:
            assert np.array_equal(tc["board"], d.board.board)


def _screen_showing(text, region):
    """A black screen with a number in the game's font."""
    image = np.zeros((240, 256), dtype=np.uint8)
    y0, _, x0, _ = region
    for i, digit in enumerate(text):
        image[y0 : y0 + 8, x0 + 8 * i : x0 + 8 * i + 8] = detect._DIGITS[int(digit)]
    return image


def _detector(image, offsets=FCEUX_OFFSETS):
    detector = Detectorist(offsets)
    detector.image = image
    return detector


def _captures(screen):
    """The screen as FCEUX captures show it: scaled to the window and back, which blurs and shifts it."""
    yield screen
    for width, height in [(503, 430), (512, 448), (400, 360), (300, 270)]:
        for shift in (-0.5, 0, 0.5):
            moved = cv2.warpAffine(screen, np.float32([[1, 0, shift], [0, 1, shift]]), (256, 240))
            window = cv2.resize(moved, (width, height), interpolation=cv2.INTER_LINEAR)
            yield cv2.resize(window, (256, 240), interpolation=cv2.INTER_AREA)


def test_level_and_lines_on_screenshots():
    expected = {3: (0, 1), 4: (0, 1), 5: (0, 1), 6: (1, 13), 7: (1, 14), 9: (0, 3), 10: (1, 12), 12: (0, 3)}
    expected |= {13: (1, 12), 15: (0, 3)}
    for i in range(1, 16):
        image = cv2.cvtColor(cv2.imread(os.path.join(image_path, f"image{i}.png")), cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, (256, 240), interpolation=cv2.INTER_AREA)
        detector = _detector(image, detect.NESTOPIA_OFFSETS)
        assert (detector.detect_level(), detector.detect_lines()) == expected.get(i, (0, 0)), i
    gameplay = os.path.join(cur_dir, "..", "..", "emulator", "templates", "gameplay.png")
    detector = _detector(cv2.imread(gameplay, cv2.IMREAD_GRAYSCALE))
    assert (detector.detect_level(), detector.detect_lines()) == (0, 0)


@pytest.mark.parametrize("level", range(30))
def test_level_survives_window_scaling(level):
    for capture in _captures(_screen_showing(f"{level:02d}", FCEUX_OFFSETS["level"])):
        assert _detector(capture).detect_level() == level


@pytest.mark.parametrize("lines", [0, 9, 68, 139, 222, 257, 346, 888, 909])
def test_lines_survive_window_scaling(lines):
    for capture in _captures(_screen_showing(f"{lines:03d}", FCEUX_OFFSETS["lines"])):
        assert _detector(capture).detect_lines() == lines


def test_numbers_are_none_when_unreadable():
    noise = np.random.default_rng(1).integers(0, 255, (240, 256), dtype=np.uint8)
    for image in (np.zeros((240, 256), dtype=np.uint8), noise):
        assert _detector(image).detect_level() is None
        assert _detector(image).detect_lines() is None


@pytest.mark.parametrize(
    ("readings", "counted"),
    [
        ([0, 1, 1, 5], [0, 1, 1, 5]),
        ([0, None, 2], [0, 0, 2]),
        ([118, 119, 119], [0, 119, 119]),  # a doubtful reading counts once the next one agrees
        ([0, 2, 222, 3, 3], [0, 2, 2, 3, 3]),  # misread once
        ([0, 4, None, None, None, 12, 12], [0, 4, 4, 4, 4, 4, 12]),  # unreadable for a while
        ([4, 2, 4], [4, 4, 4]),  # never goes down
    ],
)
def test_line_counter(readings, counted):
    counter = detect.LineCounter()
    assert [counter.update(reading) for reading in readings] == counted


def test_numbers_are_read_again_only_when_they_change(monkeypatch):
    read = []
    original = detect._read_digit
    monkeypatch.setattr(detect, "_read_digit", lambda image: read.append(1) or original(image))
    detector = _detector(_screen_showing("19", FCEUX_OFFSETS["level"]))
    assert [detector.detect_level(), detector.detect_level()] == [19, 19]
    assert len(read) == 2  # two digits, once
    detector.image = _screen_showing("20", FCEUX_OFFSETS["level"])
    assert detector.detect_level() == 20


def _screen_with(board, piece=None):
    image = np.zeros((240, 256), dtype=np.uint8)
    cells = list(zip(*np.nonzero(board)))
    if piece is not None:
        x, y = piece.zero_based_corner_xy
        cells += [(y + cy, x + cx) for cy, cx in piece.cell_tuples]
    top, _, left, _ = FCEUX_OFFSETS["board"]
    for row, col in cells:
        image[top + 8 * row : top + 8 * row + 7, left + 8 * col : left + 8 * col + 7] = 180
    return image


@pytest.mark.parametrize("frames_per_row", [1, 2, 3, 6])
@pytest.mark.parametrize("height", [0, 8, 12])
def test_new_piece_is_found_on_its_first_picture(frames_per_row, height):
    """Every frame the bot learns of a piece later is a frame less to move it."""
    board = np.zeros((20, 10), dtype=int)
    board[20 - height :, :9] = 1
    board[20 - height :, 2] = 0  # a second gap, so that no line is full
    state = GameState()
    state.board = Board(board.copy())
    detector, seen = Detectorist(FCEUX_OFFSETS), GameState()
    detector.update(_screen_with(state.board.board))

    def new_piece(image):
        detector.update(image)
        seen.update(detector.board, detector.current_piece, None)
        return seen.new_piece()

    for i, spawned in enumerate(Tetrominoes):
        piece = spawned.clone()
        piece.set_position(6, 1)
        before = state.board.board.copy()
        state.update(state.board, piece, None)
        assert new_piece(_screen_with(before, piece)), spawned.name
        assert detector.current_piece.name == spawned.name
        assert np.array_equal(detector.board.board, before)
        # Spread the pieces out, so that the stack stays below the top.
        for _ in range(4):
            state.move_left() if i % 3 == 0 else state.move_right() if i % 3 == 1 else None
        while True:
            for _ in range(frames_per_row):
                assert not new_piece(_screen_with(state.board.board, piece))
            if not state.move_down():
                break
        for _ in range(10):  # the pause before the next piece
            assert not new_piece(_screen_with(state.board.board))
