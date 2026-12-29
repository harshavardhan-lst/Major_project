"""Image-space diagnostics only. No physical measurements or grading rules."""

from itertools import combinations

import numpy as np
from PIL import Image
from scipy import ndimage


def _count(mask: np.ndarray) -> int:
    """Use native integers so the entire diagnostic payload is JSON-safe."""
    return int(np.count_nonzero(mask))


def image_statistics(photo: Image.Image) -> dict:
    """Native-resolution luminance before resizing. No visibility thresholds."""
    gray = np.asarray(photo.convert("L"))
    laplacian = ndimage.laplace(gray, output=np.int16, mode="reflect")
    return {
        "mean_luminance": float(gray.mean()),
        "black_fraction": _count(gray == 0) / gray.size,
        "white_fraction": _count(gray == 255) / gray.size,
        "laplacian_variance": float(laplacian.var(dtype=np.float32)),
    }


def _crack_skeleton(mask: np.ndarray) -> dict:
    """Morphological skeleton using a cross element, with background outside the frame.

    A pixel survives in the skeleton if its city-block ball isn't contained
    in a larger one. This is a local maximum including ties among four neighbors.
    """
    distance = ndimage.distance_transform_cdt(np.pad(mask, 1), metric="taxicab")
    maximum = ndimage.maximum_filter(distance, footprint=ndimage.generate_binary_structure(2, 1))
    skeleton = mask & (distance == maximum)[1:-1, 1:-1]
    pixels = _count(skeleton)
    neighbors = ndimage.convolve(skeleton.astype(np.uint8), np.ones((3, 3)), mode="constant")
    return {
        "method": "morphological_cross",
        "pixels": pixels,
        # The center pixel itself contributes one to this neighborhood sum.
        "endpoint_pixels": _count(skeleton & (neighbors == 2)),
    }


def mask_features(mask: np.ndarray, *, crack: bool = False) -> dict:
    """Eight-connected components and fraction of occupied cells on a 4x4 grid."""
    pixels = _count(mask)
    rows, cols = (min(4, length) for length in mask.shape)
    result = {
        "pixels": pixels, "fraction": pixels / mask.size,
        "components": 0, "largest_share": None,
        "grid_rows": rows, "grid_columns": cols, "dispersion": None,
    }
    if pixels:
        labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
        largest = int(np.bincount(labels.ravel())[1:].max())
        occupied = sum(
            bool(cell.any())
            for band in np.array_split(mask, rows)
            for cell in np.array_split(band, cols, axis=1)
        )
        result.update(components=int(count), largest_share=largest / pixels,
                      dispersion=occupied / (rows * cols))
    if crack:
        result["skeleton"] = _crack_skeleton(mask) if pixels else None
    return result


def combined_features(masks: dict[str, np.ndarray], shape: tuple[int, int],
                      *, verified_component: np.ndarray | None = None) -> dict:
    """Union and overlap for the retained channels only, all in the same frame."""
    layers = np.zeros(shape, dtype=np.uint8)
    for mask in masks.values():
        if mask.shape != shape or mask.dtype != np.bool_:
            raise ValueError("Expected an aligned binary damage mask")
        layers += mask
    union = _count(layers)
    coverage = None
    if verified_component is not None:
        if verified_component.shape != shape or verified_component.dtype != np.bool_:
            raise ValueError("Expected an aligned binary component mask")
        area = _count(verified_component)
        if area:
            coverage = _count(layers[verified_component]) / area

    pairs = []
    for (a, left), (b, right) in combinations(masks.items(), 2):
        intersection = _count(left & right)
        either = _count(left | right)
        pairs.append({"classes": [a, b], "intersection_pixels": intersection,
                      "union_pixels": either, "iou": intersection / either if either else None})
    total = int(layers.sum())
    return {
        "union_pixels": union, "frame_fraction": union / layers.size,
        "class_pixel_sum": total, "excess_pixels": total - union,
        "shared_pixels": _count(layers >= 2),
        "triple_pixels": _count(layers >= 3),
        "quadruple_pixels": _count(layers == 4),
        "pairwise_overlap": pairs, "component_coverage": coverage,
    }
