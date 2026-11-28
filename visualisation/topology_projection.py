"""Display European topology maps in the equal-area CRS of the CEP expansion grid."""

import numpy as np
from pyproj import Transformer
from pyproj.enums import TransformDirection
from shapely.geometry import box

MAP_CRS = "EPSG:3035"
PROJECTION = Transformer.from_crs("EPSG:4326", MAP_CRS, always_xy=True)


def map_bounds(bbox):
    """Enclose the full geographic window, including its curved parallels."""
    west, east, south, north = bbox
    return PROJECTION.transform_bounds(west, south, east, north, densify_pts=101)


def geographic_cover(bounds):
    """Include the land in all four corners of a rectangular projected viewport."""
    return box(*PROJECTION.transform_bounds(*bounds, direction=TransformDirection.INVERSE,
                                            densify_pts=101)).buffer(1).envelope


def set_map_extent(ax, bounds):
    left, bottom, right, top = bounds
    ax.set(xlim=(left, right), ylim=(bottom, top), aspect="equal")


def projected_segments(edges):
    ends = [np.column_stack(PROJECTION.transform(edges[f"lon_{end}"].to_numpy(),
                                                 edges[f"lat_{end}"].to_numpy()))
            for end in ("from", "to")]
    return np.stack(ends, axis=1)
