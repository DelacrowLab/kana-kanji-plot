import numpy as np


def winding_mask(contours, size, scale):
    """Scan-convert a complete SVG glyph with the nonzero fill rule."""
    delta = np.zeros((size, size + 1), dtype=np.int16)
    for contour in contours:
        points = np.asarray(contour) * scale
        if len(points) < 2:
            continue
        a, b = points[:-1], points[1:]
        # A scanline crosses an edge at its pixel center, including the lower
        # coordinate and excluding the upper one to count shared vertices once.
        rows = np.clip(np.ceil(points[:, 1] - .5), 0, size).astype(int)
        first_row = np.minimum(rows[:-1], rows[1:])
        counts = np.abs(np.diff(rows))
        edge = np.repeat(np.arange(len(counts)), counts)
        offsets = np.cumsum(counts) - counts
        y = np.arange(len(edge)) + (first_row - offsets)[edge]
        start, end = a[edge], b[edge]
        x = start[:, 0] + (y + .5 - start[:, 1]) * (end[:, 0] - start[:, 0]) / (end[:, 1] - start[:, 1])
        column = np.clip(np.ceil(x - .5), 0, size).astype(int)
        # Overlapping edges may contribute more than once to the same pixel.
        np.add.at(delta, (y, column), np.where(start[:, 1] < end[:, 1], 1, -1))
    return np.cumsum(delta[:, :size], axis=1) != 0
