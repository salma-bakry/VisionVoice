
import cv2
import numpy as np


def find_text_region(image):
    """Find the text area in a binary image."""
    if image is None:
        raise ValueError("Input image is empty.")

    if len(image.shape) == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Ensure black text on white background.
    if np.mean(image) < 127:
        image = cv2.bitwise_not(image)

    points = cv2.findNonZero(255 - image)

    if points is None:
        return image, (0, 0, 0, 0)

    x, y, w, h = cv2.boundingRect(points)
    return image[y:y+h, x:x+w], (x, y, w, h)


def split_lines(image):
    """Separate text lines using horizontal projection."""
    projection = np.sum(image < 128, axis=1)

    lines = []
    active = np.where(projection > 0)[0]

    if len(active) == 0:
        return lines

    start = previous = active[0]

    for position in active[1:]:
        if position > previous + 1:
            lines.append((start, previous + 1))
            start = position

        previous = position

    lines.append((start, previous + 1))
    return lines


def split_characters(line_image, x_offset=0, y_offset=0):
    """Separate characters using vertical projection."""
    projection = np.sum(line_image < 128, axis=0)

    active = np.where(projection > 0)[0]
    if len(active) == 0:
        return []

    groups = []
    start = previous = active[0]

    for position in active[1:]:
        if position > previous + 1:
            groups.append((start, previous + 1))
            start = position

        previous = position

    groups.append((start, previous + 1))

    characters = []

    for x1, x2 in groups:
        crop_area = line_image[:, x1:x2]
        points = cv2.findNonZero(255 - crop_area)

        if points is None:
            continue

        _, y, w, h = cv2.boundingRect(points)
        crop = crop_area[y:y+h, :].copy()

        if crop.size == 0:
            continue

        characters.append({
            "crop": crop,
            "box": (
                int(x_offset + x1),
                int(y_offset + y),
                int(w),
                int(h)
            )
        })

    return characters


def segment(image):
    """
    Segment printed text into character images.

    Returns a list of dictionaries:
    {
        "crop": character image,
        "box": (x, y, width, height)
    }
    """
    text_image, (region_x, region_y, _, _) = (
        find_text_region(image)
    )

    lines = split_lines(text_image)
    characters = []

    for start, end in lines:
        line = text_image[start:end, :]

        line_characters = split_characters(
            line,
            x_offset=region_x,
            y_offset=region_y + start
        )

        characters.extend(line_characters)

    return characters
