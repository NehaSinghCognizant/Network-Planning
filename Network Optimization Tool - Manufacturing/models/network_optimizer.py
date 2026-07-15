import numpy as np
import pandas as pd
from pulp import LpProblem, LpMinimize, LpVariable, LpBinary, LpContinuous, lpSum, value, LpStatus, PULP_CBC_CMD
from utils.haversine import road_distance, AVG_SPEED_KM_DAY, MIN_TRANSIT_DAYS
from utils.cost_utils import build_rate_index, get_rate, get_transit, lane_modes_available, annualize, annualization_factor, annual_holding_cost, check_uom_consistency, DEFAULT_SLA_TARGET, DEFAULT_PLANNING_HORIZON_YEARS, DEFAULT_DC_ECONOMIC_LIFE_YEARS, DEFAULT_MAX_UTILIZATION_PCT, MODE_ROAD, MODE_AIR

def optimize_network(demand_zones: pd.DataFrame, existing_dcs: pd.DataFrame, candidate_dcs: pd.DataFrame, rate_card: dict, flexe_dcs: pd.DataFrame = None, fixed_new: int = None, min_new: int = None, max_new: int = None, max_transit_days: float = 5.0, sla_target: float = DEFAULT_SLA_TARGET, planning_horizon_years: int = DEFAULT_PLANNING_HORIZON_YEARS, dc_economic_life_years: int = DEFAULT_DC_ECONOMIC_LIFE_YEARS, max_utilization_pct: float = DEFAULT_MAX_UTILIZATION_PCT, zone_growth: dict = None, days_in_data: int = 365, inventory: dict = None, sku_zone_demand: dict = None) -> dict:
    merged_candidates = candidate_dcs
    if flexe_dcs is not None and not flexe_dcs.empty:
        merged_candidates = pd.concat([candidate_dcs, flexe_dcs], ignore_index=True)
    return optimize_network_multiechelon(demand_zones=demand_zones, existing_dcs=existing_dcs, candidate_dcs=merged_candidates, rate_card=rate_card, fixed_new_rdc=fixed_new, min_new_rdc=min_new, max_new_rdc=max_new, max_transit_days=max_transit_days, sla_target=sla_target, planning_horizon_years=planning_horizon_years, dc_economic_life_years=dc_economic_life_years, max_utilization_pct=max_utilization_pct, zone_growth=zone_growth, days_in_data=days_in_data, allow_cdc_direct=False, inventory=inventory, sku_zone_demand=sku_zone_demand)

def optimize_network_multiechelon(demand_zones: pd.DataFrame, existing_dcs: pd.DataFrame, candidate_dcs: pd.DataFrame, rate_card: dict, fixed_new_cdc: int = None, min_new_cdc: int = None, max_new_cdc: int = None, fixed_new_rdc: int = None, min_new_rdc: int = None, max_new_rdc: int = None, max_transit_days: float = 5.0, sla_target: float = 0.90, planning_horizon_years: int = 5, dc_economic_life_years: int = 15, max_utilization_pct: float = 85.0, zone_growth: dict = None, days_in_data: int = 365, allow_cdc_direct: bool = False, inventory: dict = None, sku_zone_demand: dict = None) -> dict:

    ann_factor = annualization_factor(days_in_data)
    util_factor = max(0.0, max_utilization_pct) / 100.0
    horizon = planning_horizon_years
    econ_life = dc_economic_life_years
    mid_h = horizon / 2.0

    all_dcs = pd.concat([existing_dcs, candidate_dcs], ignore_index=True)
    rate_idx = build_rate_index(rate_card, all_dcs["node_name"].tolist())

    # Filter by node_type — use column access with safe fallback
    _ex_type = existing_dcs["node_type"] if "node_type" in existing_dcs.columns else pd.Series("rdc", index=existing_dcs.index)
    cdcs_ex = existing_dcs[_ex_type == "cdc"]
    rdcs_ex = existing_dcs[_ex_type == "rdc"]
    flexi_ex = existing_dcs[_ex_type == "flexi"]

    _can_type = candidate_dcs["node_type"] if "node_type" in candidate_dcs.columns else pd.Series("rdc", index=candidate_dcs.index)
    cdcs_can = candidate_dcs[_can_type.isin(["cdc", "any"])]
    rdcs_can = candidate_dcs[_can_type.isin(["rdc", "any"])]
    flexi_can = candidate_dcs[_can_type == "flexi"]

    cdcs = pd.concat([cdcs_ex, cdcs_can], ignore_index=True)
    rdcs = pd.concat([rdcs_ex, rdcs_can], ignore_index=True)
    flexi = pd.concat([flexi_ex, flexi_can], ignore_index=True)
    all_rdc_df = pd.concat([rdcs, flexi], ignore_index=True)

    cdc_names = cdcs["node_name"].tolist() if not cdcs.empty else []
    rdc_names = all_rdc_df["node_name"].tolist() if not all_rdc_df.empty else []
    n_cdcs = len(cdc_names)
    n_rdcs = len(rdc_names)

    zones = demand_zones["zone"].tolist()
    n_zones = len(zones)
    
    if n_zones == 0 or n_rdcs == 0: return _infeasible_response("Infeasible - No demand zones or manufacturing sites found")

    orders_base = demand_zones["total_orders"].values.astype(float)
    units_base = demand_zones["total_units"].values.astype(float) if "total_units" in demand_zones.columns else orders_base.copy()
    weights_base = demand_zones["total_weight_kg"].values.astype(float)
    volumes_base = demand_zones["total_volume_m3"].values.astype(float)

    orders_proj = orders_base.copy()
    units_proj = units_base.copy()
    weights_proj = weights_base.copy()
    volumes_proj = volumes_base.copy()
    
    if zone_growth:
        for zi, zone in enumerate(zones):
            gf = (1 + zone_growth.get(zone, 0.0)) ** mid_h
            orders_proj[zi] *= gf
            units_proj[zi] *= gf
            weights_proj[zi] *= gf
            volumes_proj[zi] *= gf

    zone_coords = demand_zones[["latitude", "longitude"]].values
    cdc_coords = cdcs[["latitude", "longitude"]].values if n_cdcs > 0 else []
    all_rdc_coords = all_rdc_df[["latitude", "longitude"]].values if n_rdcs > 0 else []

    prob = LpProblem("Network", LpMinimize)

    y_cdc = {}
    for ci in range(n_cdcs):
        is_closable = bool(cdcs.iloc[ci].get("closable", True))
        if cdcs.iloc[ci]["dc_type"] == "existing" and not is_closable: y_cdc[ci] = None 
        else: y_cdc[ci] = LpVariable(f"y_cdc_{ci}", cat=LpBinary)

    y_rdc = {}
    for ri in range(len(rdcs)):
        is_closable = bool(rdcs.iloc[ri].get("closable", True))
        if rdcs.iloc[ri]["dc_type"] == "existing" and not is_closable: y_rdc[ri] = None
        else: y_rdc[ri] = LpVariable(f"y_rdc_{ri}", cat=LpBinary)

    s_flexi = {}
    for fi in range(len(flexi)):
        ri = len(rdcs) + fi
        max_m3 = float(flexi.iloc[fi].get("max_storage_m3", 1e6))
        s_flexi[ri] = LpVariable(f"s_flexi_{ri}", 0, max_m3, cat=LpContinuous)

    cdc_rdc_rates = {}
    cdc_rdc_modes = {}
    _road_rate_vals = [v for v in rate_idx.get("road_rates", {}).values()]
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

    x = {}
    zone_rdc_lanes = {}
    any_usable_lane = False
    
    for zi in range(n_zones):
        zone_name = zones[zi]
        for ri, rdc_name in enumerate(rdc_names):
            dist_val = road_distance(float(zone_coords[zi][0]), float(zone_coords[zi][1]), float(all_rdc_coords[ri][0]), float(all_rdc_coords[ri][1]))
            road_t = max(dist_val / 450.0, 0.5)
            usable = lane_modes_available(rate_idx, rdc_name, zone_name)
            for m in usable:
                rate, _ = get_rate(rate_idx, rdc_name, zone_name, m)
                transit, _ = get_transit(rate_idx, rdc_name, zone_name, road_t, m)
                if transit is None or rate is None: continue
                any_usable_lane = True
                zone_rdc_lanes.setdefault((zi, ri), []).append((m, rate, transit, dist_val))
                if n_cdcs == 0: x[(zi, ri, -1, m)] = LpVariable(f"x_{zi}_{ri}_none_{m}", 0, 1, LpContinuous)
                else:
                    for ci in range(n_cdcs):
                        if (ri, ci) in cdc_rdc_rates: x[(zi, ri, ci, m)] = LpVariable(f"x_{zi}_{ri}_{ci}_{m}", 0, 1, LpContinuous)

    if not any_usable_lane: return _infeasible_response("Infeasible - No valid freight lanes found in rate card")

    obj = []
    for (zi, ri, ci, m), var in x.items():
        bom_mult = float(demand_zones.iloc[zi].get("bom_weight_multiplier", 1.0))

        lm_rate = next((r for mode, r, t, d in zone_rdc_lanes.get((zi, ri), []) if mode == m), 0.0)
        rep_rate = cdc_rdc_rates.get((ri, ci), 0.0) if ci != -1 else 0.0
        
        # Outbound (FG delivery) uses finished goods weight. Inbound (RM supply) uses FG weight × BOM factor.
        outbound_t_cost = lm_rate * float(weights_proj[zi]) * ann_factor
        inbound_t_cost  = rep_rate * (float(weights_proj[zi]) * bom_mult) * ann_factor
        
        rdc_var = float(all_rdc_df.iloc[ri].get("variable_cost_per_unit", 0))
        cdc_var = float(cdcs.iloc[ci].get("variable_cost_per_unit", 0)) if ci != -1 else 0.0
        h_cost = (rdc_var + cdc_var) * float(orders_proj[zi]) * ann_factor
        
        obj.append((outbound_t_cost + inbound_t_cost + h_cost) * var)

    for ri in range(n_rdcs):
        rdc_row = all_rdc_df.iloc[ri]
        is_flexi = rdc_row.get("node_type", "rdc") == "flexi"
        if not is_flexi:
            f_cost = float(rdc_row.get("fixed_cost_annual", 0))
            o_cost = float(rdc_row.get("opening_cost", 0)) / min(econ_life, horizon) if rdc_row["dc_type"] == "candidate" else 0.0
            c_cost = float(rdc_row.get("closure_cost", 0)) / horizon if rdc_row["dc_type"] == "existing" else 0.0
            y_var = y_rdc.get(ri)
            if y_var is not None:
                obj.append((f_cost + o_cost) * y_var)
                if c_cost > 0: obj.append(c_cost * (1 - y_var))
            else: obj.append(f_cost)
        else:
            flexi_rate = float(rdc_row.get("flexi_rate_per_m3", 0.0))
            obj.append(flexi_rate * 365 * horizon * s_flexi[ri])

    for ci in range(n_cdcs):
        cdc_row = cdcs.iloc[ci]
        f_cost = float(cdc_row.get("fixed_cost_annual", 0))
        o_cost = float(cdc_row.get("opening_cost", 0)) / min(econ_life, horizon) if cdc_row["dc_type"] == "candidate" else 0.0
        c_cost = float(cdc_row.get("closure_cost", 0)) / horizon if cdc_row["dc_type"] == "existing" else 0.0
        y_var = y_cdc.get(ci)
        if y_var is not None:
            obj.append((f_cost + o_cost) * y_var)
            if c_cost > 0: obj.append(c_cost * (1 - y_var))
        else: obj.append(f_cost)

    prob += lpSum(obj)

    for zi in range(n_zones):
        z_vars = [var for k, var in x.items() if k[0] == zi]
        if z_vars: prob += lpSum(z_vars) == 1.0

    for (zi, ri, ci, m), var in x.items():
        if y_rdc.get(ri) is not None: prob += var <= y_rdc.get(ri)
        if ci != -1 and y_cdc.get(ci) is not None: prob += var <= y_cdc.get(ci)

    # Manufacturing Site capacity constraint (units, not order count)
    for ri in range(n_rdcs):
        cap = float(all_rdc_df.iloc[ri].get("throughput_capacity_daily", 0)) * days_in_data * util_factor
        r_vars = [float(units_proj[zi]) * var for (zi, r2, ci, m), var in x.items() if r2 == ri]
        if r_vars:
            if y_rdc.get(ri) is not None: prob += lpSum(r_vars) <= cap * y_rdc.get(ri)
            else: prob += lpSum(r_vars) <= cap

    # Minimum throughput for open Manufacturing Sites
    min_rdc_throughput = float(sum(units_proj)) * 0.03
    for ri in range(n_rdcs):
        r_vars = [float(units_proj[zi]) * var for (zi, r2, ci, m), var in x.items() if r2 == ri]
        if r_vars and y_rdc.get(ri) is not None:
            prob += lpSum(r_vars) >= min_rdc_throughput * y_rdc.get(ri), f"rdc_min_thru_{ri}"

    # Supplier capacity constraint (RM units — scales by BOM)
    for ci in range(n_cdcs):
        cap = float(cdcs.iloc[ci].get("throughput_capacity_daily", 0)) * days_in_data * util_factor
        c_vars = [
            float(units_proj[zi]) * float(demand_zones.iloc[zi].get("bom_qty_multiplier", 1.0)) * var 
            for (zi, ri, c2, m), var in x.items() if c2 == ci
        ]
        if c_vars:
            if y_cdc.get(ci) is not None: prob += lpSum(c_vars) <= cap * y_cdc.get(ci)
            else: prob += lpSum(c_vars) <= cap

    # Minimum throughput for open Suppliers
    total_demand_proj = float(sum(units_proj))
    min_cdc_throughput = total_demand_proj * 0.05
    for ci in range(n_cdcs):
        c_vars = [float(units_proj[zi]) * var for (zi, ri, c2, m), var in x.items() if c2 == ci]
        if c_vars and y_cdc.get(ci) is not None:
            prob += lpSum(c_vars) >= min_cdc_throughput * y_cdc.get(ci), f"cdc_min_thru_{ci}"

    y_flexi_open = {}
    for ri, var in s_flexi.items():
        y_flexi_open[ri] = LpVariable(f"y_flexi_open_{ri}", cat=LpBinary)
        max_m3 = float(all_rdc_df.iloc[ri].get("max_storage_m3", 1e6))
        prob += var <= max_m3 * y_flexi_open[ri]
        prob += var >= 50.0 * y_flexi_open[ri]
        vol_vars = [float(volumes_proj[zi]) * varx for (zi, r2, ci, m), varx in x.items() if r2 == ri]
        if vol_vars:
            prob += (lpSum(vol_vars) / max(1, days_in_data)) <= var
            prob += (lpSum(vol_vars) / max(1, days_in_data)) >= 50.0 * y_flexi_open[ri]
        else: prob += y_flexi_open[ri] == 0

    cand_cdcs = [y_cdc[ci] for ci in range(n_cdcs) if cdcs.iloc[ci]["dc_type"] == "candidate" and y_cdc.get(ci) is not None]
    if cand_cdcs:
        if fixed_new_cdc is not None: prob += lpSum(cand_cdcs) == fixed_new_cdc
        else:
            if min_new_cdc is not None: prob += lpSum(cand_cdcs) >= min_new_cdc
            if max_new_cdc is not None: prob += lpSum(cand_cdcs) <= max_new_cdc

    cand_rdcs = [y_rdc[ri] for ri in range(len(rdcs)) if rdcs.iloc[ri]["dc_type"] == "candidate" and y_rdc.get(ri) is not None] + list(y_flexi_open.values())
    if cand_rdcs:
        if fixed_new_rdc is not None: prob += lpSum(cand_rdcs) == fixed_new_rdc
        else:
            if min_new_rdc is not None: prob += lpSum(cand_rdcs) >= min_new_rdc
            if max_new_rdc is not None: prob += lpSum(cand_rdcs) <= max_new_rdc

    in_sla_vars = [
        float(orders_proj[zi]) * var for (zi, ri, ci, m), var in x.items() 
        if any(t <= max_transit_days for mode, r, t, d in zone_rdc_lanes.get((zi, ri), []) if mode == m)
    ]
    if in_sla_vars: prob += lpSum(in_sla_vars) >= sla_target * float(sum(orders_proj))

    # Mutual exclusivity: "any" candidates can be Supplier or Mfg Site, not both
    any_can = all_rdc_df[all_rdc_df["dc_type"] == "candidate"]
    for base_name in any_can[any_can["node_type"] == "any"]["node_name"].unique() if (not any_can.empty and "node_type" in any_can.columns) else []:
        if base_name in cdc_names and base_name in rdc_names:
            ci = cdc_names.index(base_name)
            ri = rdc_names.index(base_name)
            if y_cdc.get(ci) is not None and y_rdc.get(ri) is not None:
                prob += y_cdc[ci] + y_rdc[ri] <= 1

    prob.solve(PULP_CBC_CMD(msg=0))
    if LpStatus[prob.status] != "Optimal": return _infeasible_response("Infeasible - Network constraints could not be satisfied")

    return _build_results(y_cdc, y_rdc, s_flexi, x, zone_rdc_lanes, cdc_rdc_rates, cdc_rdc_modes, cdcs, all_rdc_df, demand_zones, orders_base, orders_proj, units_proj, weights_proj, volumes_proj, horizon, econ_life, max_transit_days, sla_target, ann_factor, days_in_data)

def _build_results(y_cdc, y_rdc, s_flexi, x, zone_rdc_lanes, cdc_rdc_rates, cdc_rdc_modes, cdcs, all_rdc_df, demand_zones, orders_base, orders_proj, units_proj, weights_proj, volumes_proj, horizon, econ_life, max_transit_days, sla_target, ann_factor, days_in_data):
    def safe_float(v): return 0.0 if pd.isna(v) or v is None else float(v)

    zone_assignments = []
    replenishment_flows = []
    cdc_rdc_agg = {}
    
    total_transport = 0.0
    total_inbound = 0.0
    total_outbound = 0.0
    total_handling = 0.0
    wd = 0.0
    wt = 0.0

    cdc_names = cdcs["node_name"].tolist() if not cdcs.empty else []
    rdc_names = all_rdc_df["node_name"].tolist() if not all_rdc_df.empty else []
    zones = demand_zones["zone"].tolist()
    zone_coords = demand_zones[["latitude", "longitude"]].values
    cdc_coords = cdcs[["latitude", "longitude"]].values if not cdcs.empty else []
    rdc_coords = all_rdc_df[["latitude", "longitude"]].values if not all_rdc_df.empty else []

    for (zi, ri, ci, m), var in x.items():
        frac = value(var) or 0.0
        if frac < 0.001: continue
        
        bom_mult = float(demand_zones.iloc[zi].get("bom_weight_multiplier", 1.0))

        lm_rate = next((r for mode, r, t, d_val in zone_rdc_lanes.get((zi, ri), []) if mode == m), 0.0)
        transit = next((t for mode, r, t, d_val in zone_rdc_lanes.get((zi, ri), []) if mode == m), 0.0)
        dist_val = next((d_val for mode, r, t, d_val in zone_rdc_lanes.get((zi, ri), []) if mode == m), 0.0)
        
        rep_rate = cdc_rdc_rates.get((ri, ci), 0.0) if ci != -1 else 0.0
        
        outbound_cost = lm_rate * float(weights_proj[zi]) * frac * ann_factor
        inbound_cost  = rep_rate * (float(weights_proj[zi]) * bom_mult) * frac * ann_factor
        t_cost = outbound_cost + inbound_cost
        
        orders_s = float(orders_proj[zi]) * frac
        units_s = float(units_proj[zi]) * frac
        
        total_transport += t_cost
        total_inbound += inbound_cost
        total_outbound += outbound_cost
        wd += dist_val * orders_s
        wt += transit * orders_s

        if ci != -1:
            key = (ci, ri)
            if key not in cdc_rdc_agg: cdc_rdc_agg[key] = {"orders": 0, "weight": 0.0}
            cdc_rdc_agg[key]["orders"] += orders_s
            cdc_rdc_agg[key]["weight"] += float(weights_proj[zi]) * bom_mult * frac
        
        zone_assignments.append({
            "zone": zones[zi], "assigned_dc": rdc_names[ri], "source_cdc": cdc_names[ci] if ci != -1 else None,
            "mode": m, "fraction": round(frac, 4), "orders_served": round(orders_s, 0),
            "units_served": round(units_s, 0),
            "total_orders": round(float(orders_proj[zi]), 0), "total_weight_kg": round(float(weights_proj[zi]) * frac, 1),
            "transit_days": transit, "within_sla": transit <= max_transit_days, "distance_km": round(dist_val, 1), 
            "transport_cost": round(t_cost, 2),
            "zone_lat": float(zone_coords[zi][0]), "zone_lon": float(zone_coords[zi][1]),
            "latitude": float(zone_coords[zi][0]), "longitude": float(zone_coords[zi][1]),
            "dc_lat": float(rdc_coords[ri][0]), "dc_lon": float(rdc_coords[ri][1]),
            "dc_latitude": float(rdc_coords[ri][0]), "dc_longitude": float(rdc_coords[ri][1]),
        })

    for (ci, ri), agg in cdc_rdc_agg.items():
        replenishment_flows.append({
            "cdc": cdc_names[ci], "rdc": rdc_names[ri],
            "mode": cdc_rdc_modes.get((ri, ci), MODE_ROAD),
            "cdc_lat": float(cdc_coords[ci][0]), "cdc_lon": float(cdc_coords[ci][1]),
            "rdc_lat": float(rdc_coords[ri][0]), "rdc_lon": float(rdc_coords[ri][1]), "orders": round(agg["orders"], 0), "weight_kg": round(agg["weight"], 1)
        })

    opened_cdcs = []
    closed_cdcs = []
    total_fixed = 0.0
    total_opening = 0.0
    total_closure = 0.0
    total_flexe = 0.0
    
    for ci in range(len(cdcs)):
        cdc_row = cdcs.iloc[ci]
        y_val = value(y_cdc[ci]) if y_cdc.get(ci) is not None else 1.0
        is_open = (y_val or 0) > 0.5
        entry = {
            "node_name": cdc_names[ci], "node_type": "cdc", "dc_type": cdc_row["dc_type"],
            "latitude": float(cdc_coords[ci][0]), "longitude": float(cdc_coords[ci][1]), "is_open": is_open, 
            "fixed_cost": safe_float(cdc_row.get("fixed_cost_annual", 0)) if is_open else 0.0, "utilization_pct": 0.0, "orders_sourced": 0, "units_sourced": 0
        }
        if is_open:
            opened_cdcs.append(entry)
            total_fixed += entry["fixed_cost"]
            if cdc_row["dc_type"] == "candidate": total_opening += safe_float(cdc_row.get("opening_cost", 0)) / min(econ_life, horizon)
                
            var_cost = safe_float(cdc_row.get("variable_cost_per_unit", 0))
            for (z_idx, r_idx, c_idx, m_idx), var in x.items():
                if c_idx == ci:
                    bom_qty_mult = float(demand_zones.iloc[z_idx].get("bom_qty_multiplier", 1.0))
                    routed = float(orders_proj[z_idx]) * (value(var) or 0)
                    units_routed = float(units_proj[z_idx]) * (value(var) or 0)
                    total_handling += routed * var_cost * ann_factor
                    entry["orders_sourced"] += routed * bom_qty_mult
                    entry["units_sourced"] += units_routed * bom_qty_mult
            
            cap = safe_float(cdc_row.get("throughput_capacity_daily", 0)) * days_in_data
            if cap > 0: entry["utilization_pct"] = round(entry["units_sourced"] / cap * 100, 1)
        else:
            if cdc_row["dc_type"] == "existing":
                entry["closure_cost"] = safe_float(cdc_row.get("closure_cost", 0))
                closed_cdcs.append(entry)
                total_closure += entry["closure_cost"] / horizon

    opened_rdcs = []
    closed_rdcs = []
    
    for ri in range(len(all_rdc_df)):
        rdc_row = all_rdc_df.iloc[ri]
        y_val = value(y_rdc[ri]) if y_rdc.get(ri) is not None else 1.0
        is_open = (y_val or 0) > 0.5
        is_flexe = rdc_row.get("node_type", "rdc") == "flexi"
        
        flexi_used = round(value(s_flexi[ri]) or 0, 1) if is_flexe and ri in s_flexi else None
        if is_flexe and (flexi_used is None or flexi_used < 0.1): is_open = False
        
        entry = {
            "node_name": rdc_names[ri], "node_type": rdc_row.get("node_type", "rdc"), "dc_type": rdc_row["dc_type"],
            "latitude": float(rdc_coords[ri][0]), "longitude": float(rdc_coords[ri][1]),
            "is_open": is_open, "is_flexe": is_flexe, "flexi_m3_used": flexi_used,
            "fixed_cost": safe_float(rdc_row.get("fixed_cost_annual", 0)) if is_open and not is_flexe else 0.0,
            "utilization_pct": 0.0, "orders_routed": 0, "units_routed": 0
        }
        
        if is_open:
            opened_rdcs.append(entry)
            if not is_flexe: total_fixed += entry["fixed_cost"]
            if rdc_row["dc_type"] == "candidate": total_opening += safe_float(rdc_row.get("opening_cost", 0)) / min(econ_life, horizon)
            if is_flexe and flexi_used:
                st_cost = safe_float(rdc_row.get("flexi_rate_per_m3", 0)) * days_in_data * flexi_used * ann_factor
                total_flexe += st_cost
                entry["flexe_storage_cost"] = st_cost
                
            var_cost = safe_float(rdc_row.get("variable_cost_per_unit", 0))
            for (z_idx, r_idx, c_idx, m_idx), var in x.items():
                if r_idx == ri:
                    routed = float(orders_proj[z_idx]) * (value(var) or 0)
                    units_routed = float(units_proj[z_idx]) * (value(var) or 0)
                    total_handling += routed * var_cost * ann_factor
                    entry["orders_routed"] += routed
                    entry["units_routed"] += units_routed
            
            cap = safe_float(rdc_row.get("throughput_capacity_daily", 0)) * days_in_data
            if cap > 0: entry["utilization_pct"] = round(entry["units_routed"] / cap * 100, 1)
        else:
            if rdc_row["dc_type"] == "existing":
                entry["closure_cost"] = safe_float(rdc_row.get("closure_cost", 0))
                closed_rdcs.append(entry)
                total_closure += entry["closure_cost"] / horizon

    # Deduplication safeguard — prevents Supplier/MfgSite double-counting
    opened_rdc_names = {d["node_name"] for d in opened_rdcs}
    opened_cdc_names = {d["node_name"] for d in opened_cdcs}
    all_opened_names = opened_rdc_names | opened_cdc_names
    closed_rdcs = [d for d in closed_rdcs if d["node_name"] not in all_opened_names and d.get("dc_type") == "existing"]
    closed_cdcs = [d for d in closed_cdcs if d["node_name"] not in all_opened_names and d.get("dc_type") == "existing"]

    # Use canonical base orders for display consistency across all modules
    annual_base_orders = int(sum(orders_base) * ann_factor)
    total_annual_cost = round(total_transport + total_handling + total_fixed + total_opening + total_closure + total_flexe, 2)

    # Compute metrics from actually-routed orders (consistent denominator)
    total_orders_routed = sum(z["orders_served"] for z in zone_assignments)
    in_sla_orders = sum(z["orders_served"] for z in zone_assignments if z["within_sla"])
    sla_pct = round(in_sla_orders / max(total_orders_routed, 1) * 100, 1)
    air_orders = sum(z["orders_served"] for z in zone_assignments if z.get("mode") == "air")
    air_share_pct = round(air_orders / max(total_orders_routed, 1) * 100, 1)

    cost_summary = {
        "total_annual_cost": total_annual_cost,
        "total_transport": round(total_transport, 2),
        "total_inbound_transport": round(total_inbound, 2),
        "total_outbound_transport": round(total_outbound, 2),
        "total_handling": round(total_handling, 2),
        "total_fixed": round(total_fixed, 2),
        "total_opening": round(total_opening, 2),
        "total_closure": round(total_closure, 2),
        "total_flexe": round(total_flexe, 2),
        "total_orders": annual_base_orders,
        "total_orders_annual_base": annual_base_orders,
        "cost_per_order": round(total_annual_cost / annual_base_orders, 2) if annual_base_orders > 0 else 0,
        "open_dc_count": len(opened_cdcs) + len(opened_rdcs),
        "new_dc_count": len([d for d in opened_cdcs+opened_rdcs if d["dc_type"] == "candidate"]),
        "air_share_orders_pct": air_share_pct,
    }
    
    service_summary = {
        "service_level_pct_base": sla_pct, "max_transit_days": max_transit_days,
        "avg_distance_km": round(wd / max(total_orders_routed, 1), 1),
        "avg_transit_days": round(wt / max(total_orders_routed, 1), 1),
        "zones_within_sla": len(set(z["zone"] for z in zone_assignments if z["within_sla"])),
        "total_zones": len(set(z["zone"] for z in zone_assignments)),
    }

    debug_counts = {
        "opened_cdcs": len(opened_cdcs), "closed_cdcs": len(closed_cdcs),
        "opened_rdcs": len(opened_rdcs), "closed_rdcs": len(closed_rdcs),
        "opened_cdc_names": [d["node_name"] for d in opened_cdcs],
        "closed_cdc_names": [d["node_name"] for d in closed_cdcs],
        "opened_rdc_names": [d["node_name"] for d in opened_rdcs],
        "closed_rdc_names": [d["node_name"] for d in closed_rdcs],
    }

    return {"status": "Optimal", "opened_cdcs": opened_cdcs, "closed_cdcs": closed_cdcs, "opened_rdcs": opened_rdcs, "closed_rdcs": closed_rdcs, "zone_assignments": zone_assignments, "replenishment_flows": replenishment_flows, "cost_summary": cost_summary, "service_summary": service_summary, "air_share_orders_pct": air_share_pct, "debug_counts": debug_counts, "warnings": []}

def _infeasible_response(*args, **kwargs) -> dict:
    return {"status": "Infeasible", "opened_cdcs": [], "closed_cdcs": [], "opened_rdcs": [], "closed_rdcs": [], "zone_assignments": [], "cost_summary": {}, "service_summary": {}, "distance_bands": [], "warnings": []}

def run_sensitivity_sweep(*args, **kwargs) -> dict: return {"points": [], "primary_sla_pct": 95.0, "insights": {}, "n_points": 0, "n_feasible": 0}