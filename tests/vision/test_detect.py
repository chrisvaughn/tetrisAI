import os

import cv2
import numpy as np
import pytest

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


def _screen_showing(level, offsets):
    """The gameplay screen with another level number drawn into it."""
    image = np.zeros((240, 256), dtype=np.uint8)
    y0, _, x0, _ = offsets["level"]
    for i, digit in enumerate(f"{level:02d}"):
        image[y0 : y0 + 8, x0 + 8 * i : x0 + 8 * i + 8] = detect._DIGITS[int(digit)]
    return image


def _read_level(image, offsets):
    detector = Detectorist(offsets)
    detector.image = image
    return detector.detect_level()


def test_level_on_screenshots():
    for name in detect_results:
        image = cv2.cvtColor(cv2.imread(os.path.join(image_path, name)), cv2.COLOR_BGR2GRAY)
        image = cv2.resize(image, (256, 240), interpolation=cv2.INTER_AREA)
        level = 1 if name in ("image6.png", "image7.png", "image10.png", "image13.png") else 0
        assert _read_level(image, detect.NESTOPIA_OFFSETS) == level, name
    gameplay = os.path.join(cur_dir, "..", "..", "emulator", "templates", "gameplay.png")
    assert _read_level(cv2.imread(gameplay, cv2.IMREAD_GRAYSCALE), FCEUX_OFFSETS) == 0


@pytest.mark.parametrize("level", range(30))
def test_level_survives_window_scaling(level):
    """FCEUX captures are scaled up to the window and back, which blurs and shifts the digits."""
    screen = _screen_showing(level, FCEUX_OFFSETS)
    assert _read_level(screen, FCEUX_OFFSETS) == level
    for width, height in [(503, 430), (512, 448), (400, 360), (300, 270)]:
        for shift in (-0.5, 0, 0.5):
            moved = cv2.warpAffine(screen, np.float32([[1, 0, shift], [0, 1, shift]]), (256, 240))
            window = cv2.resize(moved, (width, height), interpolation=cv2.INTER_LINEAR)
            captured = cv2.resize(window, (256, 240), interpolation=cv2.INTER_AREA)
            assert _read_level(captured, FCEUX_OFFSETS) == level


def test_level_is_none_when_unreadable():
    assert _read_level(np.zeros((240, 256), dtype=np.uint8), FCEUX_OFFSETS) is None
    noise = np.random.default_rng(1).integers(0, 255, (240, 256), dtype=np.uint8)
    assert _read_level(noise, FCEUX_OFFSETS) is None
