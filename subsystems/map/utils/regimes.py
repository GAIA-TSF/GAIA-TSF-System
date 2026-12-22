"""Deformation regimes: pixels grouped by their historical deformation rate.

The rate of a pixel is the least-squares slope of its target series against
time over a chosen index range (the training period in the experiments), so
the grouping never sees later data. Pixels are grouped by quantiles of the
absolute rate (terciles by default). The groups are relative regimes, not
physical stability or safety categories.

Spatial stratification: single-pixel rates are noisy, so per-pixel quantiles
give a salt-and-pepper map. ``smooth_rate`` replaces each rate by the median
of the eligible pixels within a disk (the regime of a pixel is then the
regime of its neighbourhood), and ``merge_small_regions`` relabels connected
regions smaller than a minimum mapping unit to the most common neighbouring
regime. Both are optional (radius 0, min_region_pixels 0 = per pixel).
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np


DAYS_PER_YEAR = 365.25


def pixel_rates(
    stack: np.ndarray, dates: tuple[str, ...], start: int, end: int
) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares slope per pixel over acquisitions ``[start, end)``.

    Returns ``(rate, valid_fraction)`` with shape ``(height, width)``: the
    slope in target units per year (NaN with fewer than two valid values) and
    the fraction of the acquisitions in the range that are valid.
    """
    if not 0 <= start < end <= stack.shape[0]:
        raise ValueError('Regime period is outside the dataset range.')
    values = stack[start:end].astype(np.float64)
    days = (
        np.asarray(dates[start:end], dtype='datetime64[D]')
        - np.datetime64(dates[start], 'D')
    ).astype(np.float64)
    valid = np.isfinite(values)
    count = valid.sum(axis=0)
    t = np.where(valid, days[:, None, None], 0.0)
    v = np.where(valid, values, 0.0)
    with np.errstate(invalid='ignore', divide='ignore'):
        mean_t = t.sum(axis=0) / count
        mean_v = v.sum(axis=0) / count
        dt = np.where(valid, days[:, None, None] - mean_t, 0.0)
        slope = (dt * (v - mean_v)).sum(axis=0) / (dt**2).sum(axis=0)
    slope[(count < 2) | ~np.isfinite(slope)] = np.nan
    return slope * DAYS_PER_YEAR, count / float(end - start)


def smooth_rate(rate: np.ndarray, eligible: np.ndarray, radius: int) -> np.ndarray:
    """Median of the eligible rates within a disk of ``radius`` pixels.

    Only eligible pixels contribute and only eligible pixels get a value
    (NaN elsewhere), so the mask edge does not pull in outside values.
    """
    radius = int(radius)
    if radius < 0:
        raise ValueError('Regime smoothing radius must be >= 0.')
    values = np.where(eligible, rate, np.nan).astype(np.float64)
    if radius == 0:
        return values
    offsets = [
        (dy, dx)
        for dy in range(-radius, radius + 1)
        for dx in range(-radius, radius + 1)
        if dy * dy + dx * dx <= radius * radius
    ]
    padded = np.pad(values, radius, constant_values=np.nan)
    height, width = values.shape
    window = np.stack(
        [
            padded[radius + dy : radius + dy + height, radius + dx : radius + dx + width]
            for dy, dx in offsets
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)  # all-NaN windows
        smoothed = np.nanmedian(window, axis=0)
    return np.where(eligible, smoothed, np.nan)


def merge_small_regions(
    group: np.ndarray, min_pixels: int, max_iterations: int = 20
) -> np.ndarray:
    """Relabel 8-connected regions below ``min_pixels`` to the neighbour majority.

    ``group`` is 0 outside and 1..k inside. Regions with no labelled
    neighbour (isolated patches of the mask) keep their label. Repeats until
    no region changes, smallest regions first.
    """
    from scipy import ndimage

    group = group.copy()
    if int(min_pixels) <= 1:
        return group
    structure = np.ones((3, 3), dtype=bool)
    for _ in range(max_iterations):
        changed = False
        regions = []
        for label in np.unique(group[group > 0]):
            components, count = ndimage.label(group == label, structure=structure)
            sizes = np.bincount(components.ravel())
            regions.extend(
                (int(sizes[index]), components == index)
                for index in range(1, count + 1)
                if sizes[index] < min_pixels
            )
        for _, region in sorted(regions, key=lambda item: item[0]):
            ring = ndimage.binary_dilation(region, structure=structure) & ~region
            neighbours = group[ring]
            neighbours = neighbours[neighbours > 0]
            own = group[region][0]
            neighbours = neighbours[neighbours != own]
            if neighbours.size == 0:
                continue
            group[region] = np.bincount(neighbours).argmax()
            changed = True
        if not changed:
            break
    return group


def assign_regimes(
    rate: np.ndarray,
    valid_fraction: np.ndarray,
    mask: np.ndarray,
    min_valid_fraction: float = 0.8,
    quantiles: tuple[float, ...] = (1 / 3, 2 / 3),
    smoothing_radius: int = 0,
    min_region_pixels: int = 0,
) -> tuple[np.ndarray, dict[str, Any], np.ndarray]:
    """Group eligible mask pixels by quantiles of ``|rate|``.

    With ``smoothing_radius`` > 0 the classified rate is the neighbourhood
    median (``smooth_rate``); with ``min_region_pixels`` > 1 regions smaller
    than that are merged into their neighbours (``merge_small_regions``).

    Returns ``(group, summary, classified_rate)``: ``group`` is 0 for pixels
    without a regime (outside the mask, too few valid values) and
    1..len(quantiles)+1 for G1 (lowest |rate|) upwards. ``summary`` holds
    the thresholds and counts; ``classified_rate`` is the (smoothed) rate the
    thresholds were applied to.
    """
    edges = [float(q) for q in quantiles]
    if any(not 0.0 < q < 1.0 for q in edges) or edges != sorted(set(edges)):
        raise ValueError('Regime quantiles must increase strictly within (0, 1).')
    eligible = (
        np.asarray(mask, dtype=bool)
        & np.isfinite(rate)
        & (valid_fraction >= float(min_valid_fraction))
    )
    if not np.any(eligible):
        raise ValueError('No pixel is eligible for a deformation regime.')
    classified = smooth_rate(rate, eligible, smoothing_radius)
    magnitude = np.abs(classified)
    thresholds = np.quantile(magnitude[eligible], edges)
    group = np.zeros(rate.shape, dtype=np.int8)
    group[eligible] = 1 + np.searchsorted(thresholds, magnitude[eligible], side='right')
    group = merge_small_regions(group, int(min_region_pixels))
    names = [f'G{index}' for index in range(1, len(edges) + 2)]

    def describe(index: int) -> dict[str, Any]:
        inside = group == index
        if not np.any(inside):
            return {'pixels': 0, 'regions': 0}
        from scipy import ndimage

        return {
            'pixels': int(inside.sum()),
            'regions': int(ndimage.label(inside, structure=np.ones((3, 3)))[1]),
            'abs_rate_range': [
                float(magnitude[inside].min()),
                float(magnitude[inside].max()),
            ],
            'median_rate': float(np.median(classified[inside])),
            'median_pixel_rate': float(np.median(rate[inside])),
        }

    summary = {
        'statistic': (
            'absolute least-squares rate'
            + (
                f', median within {int(smoothing_radius)} px'
                if int(smoothing_radius) > 0
                else ''
            )
        ),
        'min_valid_fraction': float(min_valid_fraction),
        'quantiles': edges,
        'smoothing_radius_pixels': int(smoothing_radius),
        'min_region_pixels': int(min_region_pixels),
        'thresholds': thresholds.tolist(),
        'eligible_pixels': int(eligible.sum()),
        'excluded_mask_pixels': int(np.asarray(mask, dtype=bool).sum() - eligible.sum()),
        'groups': {name: describe(index) for index, name in enumerate(names, 1)},
    }
    return group, summary, classified
