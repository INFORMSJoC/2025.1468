"""Great-circle distances for the St. Paul examples."""

import math

import numpy as np


def haversine_distance_m(point_a, point_b):
    lat1, lon1 = map(math.radians, point_a)
    lat2, lon2 = map(math.radians, point_b)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    sin_dlat = math.sin(dlat / 2.0)
    sin_dlon = math.sin(dlon / 2.0)
    hav = sin_dlat * sin_dlat + math.cos(lat1) * math.cos(lat2) * sin_dlon * sin_dlon
    return 2.0 * 6371008.8 * math.asin(min(1.0, math.sqrt(hav)))


def get_distance(tract_points, unit_points):
    """Return the distance in meters from each tract to each unit."""
    return np.array(
        [
            [haversine_distance_m(tract_point, unit_point) for unit_point in unit_points]
            for tract_point in tract_points
        ],
        dtype=float,
    )
