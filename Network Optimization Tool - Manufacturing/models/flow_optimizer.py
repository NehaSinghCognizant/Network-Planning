import numpy as np
import pandas as pd
from pulp import LpProblem, LpMinimize, LpVariable, LpContinuous, lpSum, value, LpStatus, PULP_CBC_CMD
from utils.haversine import road_distance, transit_days as calc_transit_days
from utils.cost_utils import build_rate_index, get_rate, get_transit, lane_modes_available, annualize, annualization_factor, annual_holding_cost, check_uom_consistency, DEFAULT_MAX_UTILIZATION_PCT, MODE_ROAD, MODE_AIR

def optimize_flow(aggregated_zones: pd.DataFrame, existing_dcs: pd.DataFrame, rate_card: dict, days_in_data: int, max_transit_days: float = 3.0, max_utilization_pct: float = DEFAULT_MAX_UTILIZATION_PCT, inventory: dict = None, sku_zone_demand: dict = None) -> dict:
    return optimize_flow_multiechelon(aggregated_zones=aggregated_zones, existing_dcs=existing_dcs, rate_card=rate_card, days_in_data=days_in_data, max_transit_days=max_transit_days, max_utilization_pct=max_utilization_pct, allow_cdc_direct=False, inventory=inventory, sku_zone_demand=sku_zone_demand)

def optimize_flow_multiechelon(aggregated_zones: pd.DataFrame, existing_dcs: pd.DataFrame, rate_card: dict, days_in_data: int, max_transit_days: float = 5.0, max_utilization_pct: float = DEFAULT_MAX_UTILIZATION_PCT, allow_cdc_direct: bool = False, inventory: dict = None, sku_zone_demand: dict = None) -> dict:
    ann = annualization_factor(days_in_data)
    rate_idx = build_rate_index(rate_card, existing_dcs["node_name"].tolist())

    cdcs = existing_dcs[existing_dcs["node_type"] == "cdc"].reset_index(drop=True)
    rdcs = existing_dcs[existing_dcs["node_type"] == "rdc"].reset_index(drop=True)
    flexi = existing_dcs[existing_dcs["node_type"] == "flexi"].reset_index(drop=True)

    if cdcs.empty: return {"status": "Infeasible", "infeasibility": "No Supplier / raw-material source nodes found.", "warnings": []}
    if rdcs.empty and flexi.empty: return {"status": "Infeasible", "infeasibility": "No Manufacturing Sites or production facilities found.", "warnings": []}

    zones = aggregated_zones["zone"].tolist()
    n_zones = len(zones)
    orders = aggregated_zones["total_orders"].values.astype(float)
    units = aggregated_zones["total_units"].values.astype(float) if "total_units" in aggregated_zones.columns else orders.copy()
    weights = aggregated_zones["total_weight_kg"].values.astype(float)
    volumes = aggregated_zones["total_volume_m3"].values.astype(float)

    zone_coords = aggregated_zones[["latitude", "longitude"]].values
    cdc_coords = cdcs[["latitude", "longitude"]].values
    all_rdc_df = pd.concat([rdcs, flexi], ignore_index=True) if not flexi.empty else rdcs.copy()
    all_rdc_coords = all_rdc_df[["latitude", "longitude"]].values if len(all_rdc_df) > 0 else np.zeros((0,2))

    util_factor = max(0.0, max_utilization_pct) / 100.0
    prob = LpProblem("MultiEchelon_Flow", LpMinimize)

    cdc_names = cdcs["node_name"].tolist()
    rdc_names = all_rdc_df["node_name"].tolist()
    n_rdcs = len(rdc_names)
    n_cdcs = len(cdc_names)

    # Flexi storage variables
    s = {}
    flexi_offset = len(rdcs)  # FIX B12: flexi nodes start at this offset in all_rdc_df
    for fi in range(len(flexi)):
        ri = flexi_offset + fi
        s[ri] = LpVariable(f"s_flexi_{ri}", lowBound=0, cat=LpContinuous)

    # Precompute lane data
    zone_rdc_lanes = {}
    for zi in range(n_zones):
        for ri, rdc_name in enumerate(rdc_names):
            dist_km = road_distance(float(zone_coords[zi][0]), float(zone_coords[zi][1]), float(all_rdc_coords[ri][0]), float(all_rdc_coords[ri][1]))
            usable = lane_modes_available(rate_idx, rdc_name, zones[zi])
            for m in usable:
                rate, _ = get_rate(rate_idx, rdc_name, zones[zi], m)
                transit, _ = get_transit(rate_idx, rdc_name, zones[zi], max(dist_km/450.0, 0.5), m)
                if transit and transit <= max_transit_days:
                    zone_rdc_lanes.setdefault((zi, ri), []).append((m, rate, transit))

    # CDC-RDC replenishment rates (pick cheapest mode per lane)
    cdc_rdc_rates = {}
    cdc_rdc_modes = {}
    _road_rate_vals = list(rate_idx.get("road_rates", {}).values())
    _median_replen_rate = float(np.median(_road_rate_vals)) if _road_rate_vals else 0.0

    for ri, rdc_name in enumerate(rdc_names):
        for ci, cdc_name in enumerate(cdc_names):
            best_rate, best_mode = None, None
            for mode in [MODE_ROAD, MODE_AIR]:
                rate, _ = get_rate(rate_idx, cdc_name, rdc_name, mode)
                if rate is not None and (best_rate is None or rate < best_rate):
                    best_rate, best_mode = rate, mode
            if best_rate is not None:
                cdc_rdc_rates[(ri, ci)] = float(best_rate)
                cdc_rdc_modes[(ri, ci)] = best_mode
            elif _median_replen_rate > 0:
                cdc_rdc_rates[(ri, ci)] = _median_replen_rate
                cdc_rdc_modes[(ri, ci)] = MODE_ROAD

    # FIX B1: Use combined decision variable x[(zi, ri, ci, m)] to avoid
    # the quadratic term problem from the old x*f formulation.
    # x[(zi, ri, ci, m)] = fraction of zone zi demand served by RDC ri,
    # sourced from CDC ci, delivered via outbound mode m.
    x = {}
    any_usable = False
    for zi in range(n_zones):
        for ri, rdc_name in enumerate(rdc_names):
            if (zi, ri) not in zone_rdc_lanes:
                continue
            for m, rate, transit in zone_rdc_lanes[(zi, ri)]:
                for ci in range(n_cdcs):
                    if (ri, ci) in cdc_rdc_rates:
                        x[(zi, ri, ci, m)] = LpVariable(f"x_{zi}_{ri}_{ci}_{m}", 0, 1, LpContinuous)
                        any_usable = True

    if not any_usable:
        return {"status": "Infeasible", "infeasibility": "No demand zones with usable freight lanes in rate card.", "warnings": []}

    # Objective: minimize total cost (outbound transport + inbound RM transport + handling)
    obj_terms = []
    for (zi, ri, ci, m), var in x.items():
        bom_mult = float(aggregated_zones.iloc[zi].get("bom_weight_multiplier", 1.0))

        # Outbound: FG delivery rate × FG weight
        lm_rate = next((r for mode, r, t in zone_rdc_lanes.get((zi, ri), []) if mode == m), 0)
        outbound = float(weights[zi]) * float(lm_rate) * var

        # Inbound: RM supply rate × (FG weight × BOM multiplier) — now LINEAR
        rep_rate = cdc_rdc_rates.get((ri, ci), 0.0)
        inbound = float(weights[zi]) * bom_mult * float(rep_rate) * var

        # Handling at both MfgSite and Supplier
        rdc_var_cost = float(all_rdc_df.iloc[ri]["variable_cost_per_unit"])
        cdc_var_cost = float(cdcs.iloc[ci]["variable_cost_per_unit"])
        handling = float(orders[zi]) * (rdc_var_cost + cdc_var_cost) * var

        obj_terms.append(outbound + inbound + handling)

    # Fixed costs (always incurred for existing facilities)
    for ci in range(n_cdcs):
        obj_terms.append(float(cdcs.iloc[ci]["fixed_cost_annual"]) / ann)
    for ri in range(n_rdcs):
        rdc_row = all_rdc_df.iloc[ri]
        is_flexi = rdc_row.get("node_type", "rdc") == "flexi"
        if not is_flexi:
            obj_terms.append(float(rdc_row.get("fixed_cost_annual", 0)) / ann)
        elif ri in s:
            flexi_rate = float(rdc_row.get("flexi_rate_per_m3", 0))
            obj_terms.append(flexi_rate * days_in_data * s[ri])

    prob += lpSum(obj_terms)

    # Constraint: each zone's demand is fully assigned
    for zi in range(n_zones):
        z_vars = [var for (z, r, c, m), var in x.items() if z == zi]
        if z_vars:
            prob += lpSum(z_vars) == 1.0

    # Constraint: RDC throughput capacity (units, not order count)
    for ri in range(n_rdcs):
        cap = float(all_rdc_df.iloc[ri].get("throughput_capacity_daily", 0)) * days_in_data * util_factor
        r_vars = [float(units[zi]) * var for (zi, r, c, m), var in x.items() if r == ri]
        if r_vars:
            prob += lpSum(r_vars) <= cap

    # FIX B2: CDC capacity constraint — uses units × BOM multiplier
    for ci in range(n_cdcs):
        cap = float(cdcs.iloc[ci].get("throughput_capacity_daily", 0)) * days_in_data * util_factor
        bom_qty_mult = lambda zi: float(aggregated_zones.iloc[zi].get("bom_qty_multiplier", 1.0))
        c_vars = [float(units[zi]) * bom_qty_mult(zi) * var
                  for (zi, r, c, m), var in x.items() if c == ci]
        if c_vars:
            prob += lpSum(c_vars) <= cap

    prob.solve(PULP_CBC_CMD(msg=0))
    if LpStatus[prob.status] != "Optimal":
        return {"status": "Infeasible", "infeasibility": "Network constraints could not be satisfied — check capacity vs demand.", "warnings": []}

    # ── Extract results ──────────────────────────────────────────────────
    zone_dc_rows = []
    total_inbound = 0.0
    total_outbound = 0.0
    total_handling = 0.0
    total_fixed = (sum(float(cdcs.iloc[ci]["fixed_cost_annual"]) for ci in range(n_cdcs))
                   + sum(float(all_rdc_df.iloc[ri].get("fixed_cost_annual", 0))
                         for ri in range(n_rdcs)
                         if all_rdc_df.iloc[ri].get("node_type", "rdc") != "flexi"))

    replenishment_flows = []
    cdc_rdc_agg = {}  # for aggregating replenishment flows

    for (zi, ri, ci, m), var in x.items():
        frac = value(var) or 0.0
        if frac < 0.001:
            continue

        bom_mult = float(aggregated_zones.iloc[zi].get("bom_weight_multiplier", 1.0))

        lm_rate = next((r for mode, r, t in zone_rdc_lanes.get((zi, ri), []) if mode == m), 0.0)
        rep_rate = cdc_rdc_rates.get((ri, ci), 0.0)
        transit = next((t for mode, r, t in zone_rdc_lanes.get((zi, ri), []) if mode == m), 0)

        out_c = lm_rate * float(weights[zi]) * frac * ann
        in_c = rep_rate * (float(weights[zi]) * bom_mult) * frac * ann
        mfg_hand_c = float(orders[zi]) * float(all_rdc_df.iloc[ri]["variable_cost_per_unit"]) * frac * ann
        sup_hand_c = float(orders[zi]) * float(cdcs.iloc[ci]["variable_cost_per_unit"]) * frac * ann
        hand_c = mfg_hand_c + sup_hand_c

        total_outbound += out_c
        total_inbound += in_c
        total_handling += hand_c

        z_lat = float(zone_coords[zi][0])
        z_lon = float(zone_coords[zi][1])
        rdc_lat = float(all_rdc_coords[ri][0])
        rdc_lon = float(all_rdc_coords[ri][1])
        dist_km = road_distance(z_lat, z_lon, rdc_lat, rdc_lon)

        zone_dc_rows.append({
            "zone": zones[zi], "assigned_dc": rdc_names[ri],
            "source_cdc": cdc_names[ci],
            "mode": m, "fraction": round(frac, 4),
            "orders_served": round(float(orders[zi]) * frac, 0),
            "units_served": round(float(units[zi]) * frac, 0),
            "total_orders": float(orders[zi]),
            "weight_served_kg": round(float(weights[zi]) * frac, 1),
            "transit_days": transit,
            "within_sla": transit <= max_transit_days,
            "transport_cost": out_c + in_c,
            "latitude": z_lat, "longitude": z_lon,
            "dc_latitude": rdc_lat, "dc_longitude": rdc_lon,
            "distance_km": dist_km
        })

        # Aggregate replenishment flows
        rep_key = (ci, ri)
        if rep_key not in cdc_rdc_agg:
            cdc_rdc_agg[rep_key] = {"orders": 0, "weight": 0.0}
        cdc_rdc_agg[rep_key]["orders"] += float(orders[zi]) * frac
        cdc_rdc_agg[rep_key]["weight"] += float(weights[zi]) * bom_mult * frac

    for (ci, ri), agg in cdc_rdc_agg.items():
        replenishment_flows.append({
            "cdc": cdc_names[ci], "rdc": rdc_names[ri],
            "mode": cdc_rdc_modes.get((ri, ci), MODE_ROAD),
            "cdc_lat": float(cdc_coords[ci][0]), "cdc_lon": float(cdc_coords[ci][1]),
            "rdc_lat": float(all_rdc_coords[ri][0]), "rdc_lon": float(all_rdc_coords[ri][1]),
            "orders": round(agg["orders"], 0), "weight_kg": round(agg["weight"], 1)
        })

    # ── Facility results with utilization ─────────────────────────────────
    rdc_units_period = {}
    cdc_units_period = {}
    for r in zone_dc_rows:
        dc = r["assigned_dc"]
        rdc_units_period[dc] = rdc_units_period.get(dc, 0) + (r.get("units_served", 0) or r["orders_served"])
        cdc = r.get("source_cdc")
        if cdc:
            cdc_units_period[cdc] = cdc_units_period.get(cdc, 0) + (r.get("units_served", 0) or r["orders_served"])

    dc_results = []
    for ri, rdc_name in enumerate(rdc_names):
        daily_cap = float(all_rdc_df.iloc[ri].get("throughput_capacity_daily", 0))
        period_cap = daily_cap * days_in_data
        units_routed = rdc_units_period.get(rdc_name, 0)
        util = round(units_routed / period_cap * 100, 1) if period_cap > 0 else 0.0
        dc_results.append({
            "node_name": rdc_name, "node_type": all_rdc_df.iloc[ri].get("node_type", "rdc"),
            "latitude": float(all_rdc_coords[ri][0]), "longitude": float(all_rdc_coords[ri][1]),
            "throughput_capacity_daily": int(daily_cap),
            "orders_routed": int(units_routed),
            "utilization_pct": util, "overutilized": util > 100
        })
    for ci, cdc_name in enumerate(cdc_names):
        daily_cap = float(cdcs.iloc[ci].get("throughput_capacity_daily", 0))
        period_cap = daily_cap * days_in_data
        units_sourced = cdc_units_period.get(cdc_name, 0)
        util = round(units_sourced / period_cap * 100, 1) if period_cap > 0 else 0.0
        dc_results.append({
            "node_name": cdc_name, "node_type": "cdc",
            "latitude": float(cdc_coords[ci][0]), "longitude": float(cdc_coords[ci][1]),
            "throughput_capacity_daily": int(daily_cap),
            "orders_routed": int(units_sourced),
            "utilization_pct": util, "overutilized": util > 100
        })

    # Use canonical order count from aggregated zones (consistent across all modules)
    canonical_period_orders = int(aggregated_zones["total_orders"].sum())
    total_orders_routed = sum(r["orders_served"] for r in zone_dc_rows)
    air_orders = sum(r["orders_served"] for r in zone_dc_rows if r.get("mode") == "air")
    air_pct = (air_orders / max(total_orders_routed, 1) * 100.0)
    total_cost = total_inbound + total_outbound + total_handling + total_fixed
    annual_orders = int(canonical_period_orders * ann)

    network_summary = {
        "total_annual_cost": round(total_cost, 2),
        "total_transport_cost": round(total_inbound + total_outbound, 2),
        "total_inbound_transport": round(total_inbound, 2),
        "total_outbound_transport": round(total_outbound, 2),
        "total_variable_cost": round(total_handling, 2),
        "total_fixed_cost": round(total_fixed, 2),
        "total_orders": annual_orders,
        "cost_per_order": round(total_cost / annual_orders, 2) if annual_orders > 0 else 0,
        "air_share_orders_pct": round(air_pct, 1),
        "dc_count": len(dc_results),
        "zone_count": n_zones,
        "max_observed_utilization_pct": max((d["utilization_pct"] for d in dc_results), default=0.0),
    }

    return {
        "status": "Optimal",
        "zone_dc_rows": zone_dc_rows,
        "dcs": dc_results,
        "replenishment_flows": replenishment_flows,
        "days_in_data": days_in_data,
        "network_summary": network_summary,
        "service_level": {},
        "territory": {},
        "warnings": []
    }
