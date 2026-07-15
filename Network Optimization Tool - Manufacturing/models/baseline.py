import numpy as np
import pandas as pd
from utils.haversine import road_distance, transit_days
from utils.cost_utils import build_rate_index, get_rate, get_transit, annualize, annualization_factor, MODE_ROAD, MODE_AIR

def compute_baseline(
    raw_orders:       pd.DataFrame,
    aggregated_zones: pd.DataFrame,
    existing_dcs:     pd.DataFrame,
    rate_card:        dict,
    days_in_data:     int,
) -> dict:
    if existing_dcs.empty: 
        raise ValueError("Baseline requires at least one existing supplier or manufacturing site.")

    ann_factor = annualization_factor(days_in_data)
    warnings_out = []

    raw_orders = raw_orders.copy()  # FIX: avoid mutating the caller's DataFrame

    dc_lookup = existing_dcs.set_index("node_name").to_dict("index")
    zone_lookup = aggregated_zones.set_index("zone").to_dict("index")
    rate_idx = build_rate_index(rate_card, list(dc_lookup.keys()))

    # B-1 Fix: Build nearest-facility lookup for unknown site fallback
    dc_coords_list = [(name, float(row["latitude"]), float(row["longitude"])) for name, row in dc_lookup.items()]
    
    def _find_nearest_dc(lat, lon, node_type_filter=None):
        best_name, best_dist = None, float("inf")
        for name, dlat, dlon in dc_coords_list:
            if node_type_filter and dc_lookup[name].get("node_type", "rdc") != node_type_filter:
                continue
            d = road_distance(lat, lon, dlat, dlon)
            if d < best_dist:
                best_dist, best_name = d, name
        return best_name

    if "source_rdc" in raw_orders.columns:
        raw_orders["_last_mile_dc"] = raw_orders["source_rdc"].where(
            raw_orders["source_rdc"].notna(), raw_orders["source_dc"]
        )
    else:
        raw_orders["_last_mile_dc"] = raw_orders["source_dc"]

    # B-1: Reassign orders with unknown sites to nearest existing manufacturing site
    reassigned_orders = 0
    for idx in raw_orders.index:
        lm_dc = raw_orders.loc[idx, "_last_mile_dc"]
        if lm_dc not in dc_lookup:
            z_name = raw_orders.loc[idx, "zone"]
            if z_name in zone_lookup:
                nearest = _find_nearest_dc(float(zone_lookup[z_name]["latitude"]), float(zone_lookup[z_name]["longitude"]), "rdc")
                if nearest:
                    raw_orders.loc[idx, "_last_mile_dc"] = nearest
                    reassigned_orders += 1
    if reassigned_orders > 0:
        warnings_out.append(f"{reassigned_orders} orders had unknown sites and were reassigned to nearest existing manufacturing site.")

    # Median RM supply rate fallback for missing Supplier→MfgSite lanes
    _road_rates = list(rate_idx.get("road_rates", {}).values())
    _median_road_rate = float(np.median(_road_rates)) if _road_rates else 0.0

    # Group by key components to map exact baseline behavior
    by_zone = raw_orders.groupby(["zone", "_last_mile_dc", "source_dc", "mode"], dropna=False).agg(
        orders=("order_id", "count"),
        quantity=("quantity", "sum"),
        weight_kg=("weight_kg", "sum")
    ).reset_index()

    zone_dc_rows = []
    total_outbound = 0.0
    total_inbound = 0.0
    total_handling = 0.0

    # Track units per manufacturing site for utilization calculation
    dc_units_period = {}
    # Track units sourced per supplier
    units_by_cdc = {}

    for _, row in by_zone.iterrows():
        z_name = row["zone"]
        rdc_name = row["_last_mile_dc"]
        cdc_name = row["source_dc"]
        mode = row["mode"]
        weight = float(row["weight_kg"])
        n_orders = int(row["orders"])
        n_quantity = float(row["quantity"])
        
        # BOM multiplier — scales inbound RM weight by bill-of-materials factor
        bom_mult = float(aggregated_zones[aggregated_zones["zone"] == z_name]["bom_weight_multiplier"].iloc[0]) if "bom_weight_multiplier" in aggregated_zones.columns else 1.0

        if rdc_name in dc_lookup and z_name in zone_lookup:
            lm_rate, _ = get_rate(rate_idx, rdc_name, z_name, mode)
            
            # Multimodal RM supply: check both road and air for Supplier→MfgSite, pick cheapest
            best_rep_rate = None
            if cdc_name in dc_lookup:
                for rep_mode in [MODE_ROAD, MODE_AIR]:
                    r, _ = get_rate(rate_idx, cdc_name, rdc_name, rep_mode)
                    if r is not None and (best_rep_rate is None or r < best_rep_rate):
                        best_rep_rate = r
                # Median fallback if no Supplier→MfgSite rate card lane
                if best_rep_rate is None:
                    best_rep_rate = _median_road_rate
            rep_rate = best_rep_rate or 0.0
            
            out_c = (lm_rate or 0) * weight
            in_c = rep_rate * (weight * bom_mult)
            
            total_outbound += out_c * ann_factor
            total_inbound += in_c * ann_factor

            # Calculate processing/handling costs at both supplier and mfg site
            rdc_v_cost = float(dc_lookup[rdc_name].get("variable_cost_per_unit", 0)) * n_orders * ann_factor
            cdc_v_cost = float(dc_lookup[cdc_name].get("variable_cost_per_unit", 0)) * n_orders * ann_factor if cdc_name in dc_lookup else 0.0
            total_handling += (rdc_v_cost + cdc_v_cost)

            z_lat = float(zone_lookup[z_name]["latitude"])
            z_lon = float(zone_lookup[z_name]["longitude"])
            dc_lat = float(dc_lookup[rdc_name]["latitude"])
            dc_lon = float(dc_lookup[rdc_name]["longitude"])
            
            dist_km = road_distance(z_lat, z_lon, dc_lat, dc_lon)
            trans_d = transit_days(z_lat, z_lon, dc_lat, dc_lon)

            zone_dc_rows.append({
                "zone": z_name, "assigned_dc": rdc_name, "source_cdc": cdc_name, "mode": mode,
                "orders_served": n_orders, "total_orders": n_orders,
                "weight_served_kg": weight, "transport_cost": (out_c + in_c) * ann_factor,
                "latitude": z_lat, "longitude": z_lon,
                "dc_latitude": dc_lat, "dc_longitude": dc_lon,
                "distance_km": dist_km, "transit_days": trans_d
            })

            # Track per-site units for utilization
            dc_units_period[rdc_name] = dc_units_period.get(rdc_name, 0) + n_quantity
            if cdc_name:
                units_by_cdc[cdc_name] = units_by_cdc.get(cdc_name, 0) + n_quantity

    # Pull annual fixed facility operating costs (rent, staff, utilities)
    total_fixed = sum(float(row.get("fixed_cost_annual", 0)) for _, row in existing_dcs.iterrows())

    # Facility results with utilization calculation
    dc_results = []
    for dc_name, dc_row in dc_lookup.items():
        node_type = dc_row.get("node_type", "rdc")
        daily_cap = float(dc_row.get("throughput_capacity_daily", 0))
        period_cap = daily_cap * days_in_data
        
        if node_type == "cdc":
            units_routed_period = units_by_cdc.get(dc_name, 0)
        else:
            units_routed_period = dc_units_period.get(dc_name, 0)
        
        utilization_pct = (
            round(units_routed_period / period_cap * 100, 1)
            if period_cap > 0 else 0.0
        )

        dc_results.append({
            "node_name": dc_name,
            "node_type": node_type,
            "latitude": float(dc_row["latitude"]),
            "longitude": float(dc_row["longitude"]),
            "throughput_capacity_daily": int(daily_cap),
            "orders_routed": int(units_routed_period),
            "utilization_pct": utilization_pct,
            "overutilized": utilization_pct > 100,
        })

    replenishment_flows = []
    if "source_rdc" in raw_orders.columns:
        cdc_rdc_agg = raw_orders[raw_orders["source_rdc"].notna()].groupby(["source_dc", "source_rdc"]).agg(orders=("order_id","count"), weight_kg=("weight_kg","sum")).reset_index()
        for _, r in cdc_rdc_agg.iterrows():
            c_name = str(r["source_dc"])
            r_name = str(r["source_rdc"])
            if c_name in dc_lookup and r_name in dc_lookup:
                replenishment_flows.append({
                    "cdc": c_name, "rdc": r_name,
                    "orders": int(r["orders"]), "weight_kg": float(r["weight_kg"]),
                    "cdc_lat": float(dc_lookup[c_name]["latitude"]),
                    "cdc_lon": float(dc_lookup[c_name]["longitude"]),
                    "rdc_lat": float(dc_lookup[r_name]["latitude"]),
                    "rdc_lon": float(dc_lookup[r_name]["longitude"])
                })

    # Use canonical order count from aggregated zones (consistent with flow/network optimizers)
    canonical_period_orders = int(aggregated_zones["total_orders"].sum())
    total_orders_routed = sum(r["orders_served"] for r in zone_dc_rows)
    air_orders = sum(r["orders_served"] for r in zone_dc_rows if r.get("mode") == "air")
    air_pct = (air_orders / total_orders_routed * 100.0) if total_orders_routed > 0 else 0.0

    total_cost = total_outbound + total_inbound + total_handling + total_fixed
    annual_orders = int(canonical_period_orders * ann_factor)

    network_summary = {
        "total_annual_cost": round(total_cost, 2),
        "total_transport_cost": round(total_outbound + total_inbound, 2),
        "total_inbound_transport": round(total_inbound, 2),
        "total_outbound_transport": round(total_outbound, 2),
        "total_variable_cost": round(total_handling, 2),
        "total_fixed_cost": round(total_fixed, 2),
        "total_orders": annual_orders,
        "cost_per_order": round(total_cost / annual_orders, 2) if annual_orders > 0 else 0,
        "air_share_orders_pct": round(air_pct, 1),
        "dc_count": len(dc_results),
        "zone_count": len(zone_lookup),
        "max_observed_utilization_pct": max(
            (d["utilization_pct"] for d in dc_results), default=0.0
        ),
        "warnings": warnings_out,
    }

    return {
        "zone_dc_rows": zone_dc_rows, 
        "dcs": dc_results, 
        "replenishment_flows": replenishment_flows,
        "days_in_data": days_in_data,
        "territory": {}, 
        "network_summary": network_summary, 
        "warnings": warnings_out
    }
