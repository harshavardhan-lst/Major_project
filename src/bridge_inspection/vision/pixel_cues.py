"""Independent CPU image cues. These masks describe appearance, never structural condition."""
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

CUES = {
    "crack": "narrow dark ridges",
    "corrosion": "orange-brown colour contrast",
    "exposed_reinforcement": "repeated parallel edges",
    "spalling": "rough texture beside smoother surface",
}


def _lines(gray):
    # Closing minus image isolates dark valleys. Require two brighter flanks
    # to reject simple light-to-shadow steps and most silhouette edges.
    closed = ndi.grey_closing(gray, size=7) - gray
    y, x = gray.shape
    padded = np.pad(gray, 4, mode="reflect")
    paired = np.zeros_like(gray)
    for dy, dx in ((0, 4), (4, 0), (3, 3), (3, -3)):
        a = padded[4+dy:4+dy+y, 4+dx:4+dx+x]
        b = padded[4-dy:4-dy+y, 4-dx:4-dx+x]
        paired = np.maximum(paired, np.minimum(a, b) - gray)
    ridge = (closed > 18) & (paired > 14)
    labels, count = ndi.label(ndi.binary_closing(ridge), structure=np.ones((3, 3)))
    keep = np.zeros(count + 1, dtype=bool)
    for i, slices in enumerate(ndi.find_objects(labels), 1):
        height, width = (s.stop - s.start for s in slices)
        if max(height, width) < 24:
            continue
        points = np.argwhere(labels[slices] == i)
        minor, major = np.linalg.eigvalsh(np.cov(points.T))
        keep[i] = major > 10 * max(minor, 1)
    return keep[labels] & ridge


def _parallel(gray):
    # Require a long edge of constant polarity and two nearby parallel edges.
    gradient = ndi.sobel(gray, axis=1) / 8
    pos = ndi.uniform_filter1d((gradient > 14).astype("f"), 39, axis=0)
    neg = ndi.uniform_filter1d((gradient < -14).astype("f"), 39, axis=0)
    strong = np.maximum(pos, neg) > .54
    centers = strong & ~ndi.minimum_filter1d(strong, 3, axis=1)
    starts = centers & ~np.roll(strong, 1, axis=1)
    count = ndi.uniform_filter1d(starts.astype("f"), 61, axis=1, mode="constant") * 61
    return strong & (count >= 2.9)


def masks(image):
    rgb = image.convert("RGB")
    rgb.thumbnail((640, 640), Image.Resampling.LANCZOS)
    r, g, b = np.asarray(rgb, dtype="f").transpose(2, 0, 1)
    gray = .299*r + .587*g + .114*b
    warm = (r-g > 13) & (g-b > 4) & (r > 1.35*b) & (gray > 32) & (gray < 200)
    excess = r-b
    rust = ndi.binary_opening(warm & (excess - ndi.uniform_filter(excess, 65) > 10))
    detail = np.abs(gray - ndi.gaussian_filter(gray, 1.5))
    texture = ndi.uniform_filter(detail, 15)
    rough = (texture > 10) & (ndi.minimum_filter(texture, 41) < 4)
    return {"crack": _lines(gray), "corrosion": rust,
            "spalling": rough, "exposed_reinforcement": _parallel(gray) | _parallel(gray.T).T}


def summarize(mask):
    """A fixed grid makes spatial tests reproducible regardless of image resolution."""
    h, w = mask.shape
    density = ndi.uniform_filter(mask.astype("f"), 23, mode="constant")
    if density.max() < .045:
        return None
    y, x = np.unravel_index(density.argmax(), mask.shape)
    region = ("upper", "middle", "lower")[3*y//h] + " " + ("left", "center", "right")[3*x//w]
    return {"region": region, "peak_xy": [int(x), int(y)], "frame_wh": [w, h]}


def measure(image):
    return {name: summarize(mask) for name, mask in masks(image).items()}
