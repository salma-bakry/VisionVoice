import cv2
import numpy as np


def normalize_char(img, size=32, pad=2):

    # Part 1 — Find the character
    _, ink = cv2.threshold(
        img, 0, 255,
        cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )

    ys, xs = np.nonzero(ink)

    if len(xs) == 0:
        return np.full((size, size), 255, dtype=np.uint8)

    # Part 2 — Crop extra white space
    crop = img[
        ys.min():ys.max() + 1,
        xs.min():xs.max() + 1
    ]

    h, w = crop.shape

    # Part 3 — Place character in a white square
    side = max(h, w)

    square = np.full(
        (side, side), 255, dtype=np.uint8
    )

    top = (side - h) // 2
    left = (side - w) // 2

    square[top:top + h, left:left + w] = crop

    # Part 4 — Resize and add padding
    inner = size - 2 * pad

    small = cv2.resize(
        square, (inner, inner),
        interpolation=cv2.INTER_AREA
    )

    return cv2.copyMakeBorder(
        small,
        pad, pad, pad, pad,
        cv2.BORDER_CONSTANT,
        value=255
    )