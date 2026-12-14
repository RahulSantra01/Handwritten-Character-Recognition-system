import cv2
import numpy as np

def prepare_document(image):
    """Convert a document image to a clean binary image with white ink on black."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    blur = cv2.GaussianBlur(gray, (3, 3), 0)
    # Otsu gives black writing on a white page in most scanned documents.
    _, binary = cv2.threshold(
        blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
    )
    return binary

def find_character_boxes(binary):
    """Find external character-like components and return left-to-right boxes."""
    contours, _ = cv2.findContours(
        binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    boxes = []
    image_area = binary.shape[0] * binary.shape[1]
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = w * h
        if area >= max(8, image_area * 0.00002) and h >= 5 and w >= 2:
            boxes.append((x, y, w, h))
    return sorted(boxes, key=lambda box: box[0])

def normalize_character(binary_roi):
    """Fit one segmented character into a 28x28 EMNIST-style input image."""
    h, w = binary_roi.shape
    if h == 0 or w == 0:
        raise ValueError("Empty character segment")
    scale = 20.0 / max(h, w)
    new_w = max(1, min(20, int(round(w * scale))))
    new_h = max(1, min(20, int(round(h * scale))))
    resized = cv2.resize(binary_roi, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((28, 28), dtype=np.uint8)
    x = (28 - new_w) // 2
    y = (28 - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas
