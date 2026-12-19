
import cv2
import numpy as np


def grayscale(image):
    """Convert an image to grayscale."""
    if image is None:
        raise ValueError("Could not read the image.")

    if len(image.shape) == 2:
        return image.copy()

    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


def denoise(image, method="none"):
    """Optionally reduce image noise."""
    if method == "none":
        return image.copy()
    elif method == "gaussian":
        return cv2.GaussianBlur(image, (3, 3), 0)
    elif method == "median":
        return cv2.medianBlur(image, 3)
    else:
        raise ValueError("Unknown denoising method.")


def threshold_image(image):
    """Create black text on a white background."""
    _, binary = cv2.threshold(
        image, 0, 255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # Invert if the background is black.
    corners = [
        binary[0, 0], binary[0, -1],
        binary[-1, 0], binary[-1, -1]
    ]

    if np.mean(corners) < 127:
        binary = cv2.bitwise_not(binary)

    return binary


def deskew(image):
    """Correct slight rotation in a binary image."""
    inverted = cv2.bitwise_not(image)
    coordinates = np.column_stack(np.where(inverted > 0))

    if len(coordinates) < 5:
        return image.copy()

    angle = cv2.minAreaRect(
        coordinates.astype(np.float32)
    )[-1]

    if angle < -45:
        angle = -(90 + angle)
    else:
        angle = -angle

    if abs(angle) < 0.5:
        return image.copy()

    height, width = image.shape
    center = (width // 2, height // 2)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)

    return cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255
    )


def morphology(image):
    """Close small gaps in text."""
    inverted = cv2.bitwise_not(image)

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (2, 2)
    )

    cleaned = cv2.morphologyEx(
        inverted, cv2.MORPH_CLOSE, kernel
    )

    return cv2.bitwise_not(cleaned)


def preprocess(image, denoising="none"):
    """Run the preprocessing pipeline."""
    gray = grayscale(image)
    clean = denoise(gray, method=denoising)
    binary = threshold_image(clean)
    straight = deskew(binary)
    final = morphology(straight)

    return {
        "grayscale": gray,
        "denoised": clean,
        "thresholded": binary,
        "deskewed": straight,
        "final": final
    }
