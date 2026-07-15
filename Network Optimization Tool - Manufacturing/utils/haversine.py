"""
haversine.py
------------
Calculates the real-world distance between two lat/lon points on Earth's surface.

Why this matters:
  A naive model treats coordinates as a flat grid (Euclidean distance).
  That's fine for a small region, but India spans ~3,000km north-to-south.
  At that scale, the Earth's curvature matters — the Haversine formula
  accounts for it, giving distances accurate to within ~0.5%.

Used by:
  - The Weiszfeld algorithm to weight demand points by true distance
  - The results table to report total weighted distance in km
"""

import math


EARTH_RADIUS_KM    = 6371.0
CIRCUITY_FACTOR    = 1.3    # straight-line → road distance correction for India
AVG_SPEED_KM_DAY   = 450.0  # average road freight speed in India (km per day)
MIN_DISTANCE_KM    = 0.1    # floor to avoid divide-by-zero (Fix 4.1)
MIN_TRANSIT_DAYS   = 0.5    # half-day minimum dispatch overhead (Fix 1.6)


def haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Returns the great-circle distance in kilometres between two points
    specified by (latitude, longitude) in decimal degrees.
    """
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])

    dlat = lat2 - lat1
    dlon = lon2 - lon1

    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    c = 2 * math.asin(math.sqrt(a))

    return EARTH_RADIUS_KM * c


def road_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Estimated road distance in kilometres between two points.

    Applies a circuity factor of 1.3 to the great-circle (haversine) distance
    to account for road curves, detours, and terrain — standard practice in
    Indian logistics network design.

    Floored at MIN_DISTANCE_KM (0.1 km) to avoid divide-by-zero in
    iterative algorithms (Weiszfeld) and zero-distance edge cases.
    """
    raw = haversine(lat1, lon1, lat2, lon2) * CIRCUITY_FACTOR
    return max(raw, MIN_DISTANCE_KM)


def transit_days(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Estimated transit time in days between two points.

    Divides road distance by average freight speed (450 km/day),
    then floors at MIN_TRANSIT_DAYS (0.5d) to reflect real-world
    dispatch overhead — even a same-city lane needs at least half a
    day for pickup, sorting, and last-mile delivery.
    """
    raw = road_distance(lat1, lon1, lat2, lon2) / AVG_SPEED_KM_DAY
    return max(raw, MIN_TRANSIT_DAYS)


def total_weighted_distance(
    cog_lat: float,
    cog_lon: float,
    demand_points: list[dict],
) -> float:
    """
    Computes the total weighted distance from a CoG point to all demand points.
    This is the objective function the CoG model minimises.
    """
    total = 0.0
    for dp in demand_points:
        dist = road_distance(cog_lat, cog_lon, dp["lat"], dp["lon"])
        total += dp["demand"] * dist
    return round(total, 2)
