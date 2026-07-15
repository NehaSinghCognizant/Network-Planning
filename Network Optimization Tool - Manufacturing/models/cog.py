import math
import numpy as np
from sklearn.cluster import KMeans
from utils.haversine import haversine, road_distance, total_weighted_distance, MIN_DISTANCE_KM

MAX_ITERATIONS        = 200
CONVERGENCE_THRESHOLD = 0.001   # degrees — roughly 100 metres


# ─────────────────────────────────────────────────────────────────────────────
# K SELECTION — ELBOW SCAN (Fix 2.2 + 2.6)
# ─────────────────────────────────────────────────────────────────────────────

def k_scan(demand_points, max_k: int | None = None):
    """
    Run CoG for K = 1 … min(max_k, num_cities) and return the
    total weighted distance for each K, plus an elbow recommendation.

    Elbow detection (Fix 2.2):
        - The elbow is the K where the marginal gain from adding one more
          DC drops most sharply (largest second-derivative spike).
        - If the curve is roughly linear (no clear elbow), elbow_k is
          returned as None and elbow_confidence as "low".
        - Confidence is reported as low/medium/high based on the ratio of
          the spike to the mean improvement.

    Performance (Fix 2.6):
        - Uses n_init=3 inside the scan (vs 10) for speed.
        - The recommended K can be re-run with n_init=10 by the caller.
    """
    n      = len(demand_points)
    max_k  = min(max_k, n) if max_k is not None else n
    max_k  = max(1, max_k)
    results   = []
    prev_dist = None

    for k in range(1, max_k + 1):
        result = multi_facility_cog(demand_points, k, n_init=3)   # Fix 2.6
        dist   = result["total_weighted_distance_km"]

        improvement_pct = (
            round((prev_dist - dist) / prev_dist * 100, 1)
            if prev_dist is not None and prev_dist > 0 else None
        )

        results.append({
            "k":                          k,
            "total_weighted_distance_km": round(dist, 1),
            "improvement_pct":            improvement_pct,
        })
        prev_dist = dist

    # ── Elbow detection — confidence-aware (Fix 2.2) ─────────────────────
    improvements = [
        results[i]["total_weighted_distance_km"] - results[i + 1]["total_weighted_distance_km"]
        for i in range(len(results) - 1)
    ]

    elbow_k = 1
    elbow_confidence = "low"

    if len(improvements) == 0:
        elbow_k = 1
    elif len(improvements) == 1:
        elbow_k = 2 if improvements[0] > 0 else 1
        elbow_confidence = "medium"
    else:
        second_deriv = [
            improvements[i] - improvements[i + 1]
            for i in range(len(improvements) - 1)
        ]

        mean_drop = sum(abs(d) for d in improvements) / len(improvements)
        spike     = max(second_deriv) if second_deriv else 0
        # Confidence: how much bigger is the largest slowdown vs avg gain?
        elbow_strength = spike / max(mean_drop, 0.01)

        if elbow_strength < 1.5:
            elbow_k = None
            elbow_confidence = "low"
        else:
            elbow_idx = second_deriv.index(max(second_deriv))
            elbow_k   = elbow_idx + 2
            # C-2 Fix: if last improvement is the largest, the curve is
            # still dropping steeply at max_k — no elbow within range.
            if improvements[-1] >= max(improvements):
                elbow_k = None
                elbow_confidence = "low"
            else:
                elbow_confidence = "high" if elbow_strength > 3 else "medium"

    return {
        "scan":             results,
        "elbow_k":          elbow_k,
        "elbow_confidence": elbow_confidence,
        "max_k":            max_k,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE-FACILITY CoG — DEMAND-WEIGHTED CENTROID
# ─────────────────────────────────────────────────────────────────────────────

def simple_cog(demand_points):
    """
    Demand-weighted arithmetic mean of (lat, lon).

    Used as a fast, deterministic seed for the Weiszfeld iteration.
    NOTE (Fix 2.5): this is NOT the geometric median — it's the centroid
    in naive lat/lon space and does not minimise any specific distance
    metric on Earth's surface. The true CoG (minimum total weighted
    great-circle distance) is found by Weiszfeld iteration starting
    from this seed.
    """
    total_w = 0.0
    wlat    = 0.0
    wlon    = 0.0

    for dp in demand_points:
        w     = dp["demand"]
        wlat += dp["lat"] * w
        wlon += dp["lon"] * w
        total_w += w

    if total_w == 0:
        raise ValueError("Total demand is zero — cannot compute CoG.")

    lat = wlat / total_w
    lon = wlon / total_w

    return {
        "lat":                        round(lat, 6),
        "lon":                        round(lon, 6),
        "total_weighted_distance_km": total_weighted_distance(lat, lon, demand_points),
        "method":                     "weighted_centroid_seed",
        "iterations":                 1,
        "converged":                  True,
    }


# ─────────────────────────────────────────────────────────────────────────────
# SINGLE-FACILITY CoG — WEISZFELD ALGORITHM
# ─────────────────────────────────────────────────────────────────────────────

def weiszfeld_cog(demand_points, initial_lat=None, initial_lon=None):
    """
    Iteratively refine a CoG location to minimise total weighted distance
    (sum of demand_i × road_distance_i). Distance floor is centralized in
    haversine.road_distance (Fix 4.1).
    """
    if initial_lat is None or initial_lon is None:
        seed   = simple_cog(demand_points)
        x, y   = seed["lat"], seed["lon"]
    else:
        x, y   = initial_lat, initial_lon

    converged  = False
    iterations = 0

    for i in range(MAX_ITERATIONS):
        iterations = i + 1
        num_lat    = 0.0
        num_lon    = 0.0
        denom      = 0.0

        for dp in demand_points:
            dist_km = road_distance(x, y, dp["lat"], dp["lon"])  # already floored
            w        = dp["demand"] / dist_km
            num_lat += dp["lat"] * w
            num_lon += dp["lon"] * w
            denom   += w

        if denom == 0:
            break

        nx, ny = num_lat / denom, num_lon / denom

        if math.sqrt((nx - x) ** 2 + (ny - y) ** 2) < CONVERGENCE_THRESHOLD:
            x, y      = nx, ny
            converged = True
            break

        x, y = nx, ny

    return {
        "lat":                        round(x, 6),
        "lon":                        round(y, 6),
        "total_weighted_distance_km": total_weighted_distance(x, y, demand_points),
        "iterations":                 iterations,
        "converged":                  converged,
        "method":                     "weiszfeld",
    }


# ─────────────────────────────────────────────────────────────────────────────
# MULTI-FACILITY CoG — K-MEANS INIT + WEISZFELD PER CLUSTER
# ─────────────────────────────────────────────────────────────────────────────

def multi_facility_cog(demand_points, k, n_init=10):
    """
    Find k optimal DC locations minimising total weighted distance.

    Algorithm:
        1. K-Means (demand-weighted) to partition cities into k clusters.
        2. Weiszfeld within each cluster to find the true CoG.
    """
    if k < 1:
        raise ValueError("Number of DCs must be at least 1.")
    if k > len(demand_points):
        raise ValueError(
            f"Number of DCs ({k}) cannot exceed the number of "
            f"unique destination cities ({len(demand_points)})."
        )

    if k == 1:
        result   = weiszfeld_cog(demand_points)
        facility = {
            **result,
            "cluster_id":             0,
            "demand_points_served":   len(demand_points),
            "cluster_demand":         round(sum(dp["demand"] for dp in demand_points), 0),
            "cluster_original_demand":round(sum(
                dp.get("original_demand", dp["demand"]) for dp in demand_points
            ), 0),
        }
        assignments = [
            {
                **dp,
                "cluster_id":   0,
                "facility_lat": result["lat"],
                "facility_lon": result["lon"],
                "distance_km":  round(
                    road_distance(result["lat"], result["lon"], dp["lat"], dp["lon"]), 1
                ),
            }
            for dp in demand_points
        ]
        return {
            "facilities":                  [facility],
            "assignments":                 assignments,
            "total_weighted_distance_km":  result["total_weighted_distance_km"],
            "k":                           1,
        }

    coords  = np.array([[dp["lat"], dp["lon"]] for dp in demand_points])
    weights = np.array([dp["demand"]            for dp in demand_points])

    # C-1 Fix: Project lat/lon to equirectangular Cartesian so K-Means
    # Euclidean distance ≈ true surface distance. Without this, longitude
    # distances are over-weighted at higher latitudes.
    mean_lat_rad = math.radians(np.average(coords[:, 0], weights=weights))
    cos_mean_lat = math.cos(mean_lat_rad)
    coords_proj  = np.column_stack([
        coords[:, 0],                     # lat stays as-is
        coords[:, 1] * cos_mean_lat,      # lon compressed by cos(lat)
    ])

    km = KMeans(n_clusters=k, n_init=n_init, random_state=42)
    km.fit(coords_proj, sample_weight=weights)
    labels = km.labels_

    facilities  = []
    assignments = []
    grand_total = 0.0

    for cid in range(k):
        cdps = [dp for dp, lbl in zip(demand_points, labels) if lbl == cid]
        if not cdps:
            continue

        cog = weiszfeld_cog(cdps)

        facilities.append({
            "cluster_id":              cid,
            "lat":                     cog["lat"],
            "lon":                     cog["lon"],
            "total_weighted_distance_km": cog["total_weighted_distance_km"],
            "iterations":              cog["iterations"],
            "converged":               cog["converged"],
            "demand_points_served":    len(cdps),
            "cluster_demand":          round(sum(dp["demand"] for dp in cdps), 0),
            "cluster_original_demand": round(sum(
                dp.get("original_demand", dp["demand"]) for dp in cdps
            ), 0),
        })

        grand_total += cog["total_weighted_distance_km"]

        for dp in cdps:
            assignments.append({
                **dp,
                "cluster_id":   cid,
                "facility_lat": cog["lat"],
                "facility_lon": cog["lon"],
                "distance_km":  round(
                    road_distance(cog["lat"], cog["lon"], dp["lat"], dp["lon"]), 1
                ),
            })

    return {
        "facilities":                 facilities,
        "assignments":                assignments,
        "total_weighted_distance_km": round(grand_total, 2),
        "k":                          k,
    }
