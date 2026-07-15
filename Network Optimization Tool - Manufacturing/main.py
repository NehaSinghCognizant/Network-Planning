from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from typing import Optional
import numpy as np
import pandas as pd

from utils.parser import (
    parse_order_file, parse_existing_dc_file, parse_candidate_dc_file,
    parse_rate_card, parse_zone_metadata_file, parse_inventory_file,
    build_sku_zone_demand, parse_bom_file
)
from utils.cost_utils import (
    DEFAULT_SLA_TARGET, DEFAULT_PLANNING_HORIZON_YEARS,
    DEFAULT_DC_ECONOMIC_LIFE_YEARS, DEFAULT_MAX_TRANSIT_DAYS,
    DEFAULT_MAX_UTILIZATION_PCT,
)
from models.cog import multi_facility_cog, k_scan
from models.network_optimizer import optimize_network, run_sensitivity_sweep as run_sensitivity_sweep_helper, optimize_network_multiechelon
from models.flow_optimizer import optimize_flow, optimize_flow_multiechelon
from models.baseline import compute_baseline

app = FastAPI()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

@app.post("/optimize")
async def optimize(file: UploadFile = File(...), num_warehouses: int = Form(...), planning_horizon_years: int = Form(DEFAULT_PLANNING_HORIZON_YEARS), zone_metadata_file: Optional[UploadFile] = File(None)):
    try:
        file_bytes = await file.read()
        order_data = parse_order_file(file_bytes, file.filename)
        
        # Translate manufacturing properties to cog.py mathematical attributes
        cog_inputs = []
        for row in order_data["aggregated"].to_dict("records"):
            cog_inputs.append({
                "lat": row["latitude"],
                "lon": row["longitude"],
                "demand": row.get("total_weight_kg") or row.get("total_units") or 1.0,
                "original_demand": row.get("total_weight_kg") or row.get("total_units") or 1.0,
                **{k: v for k, v in row.items() if k not in ["latitude", "longitude"]}
            })
            
        return multi_facility_cog(cog_inputs, num_warehouses)
    except Exception as e:
        import traceback
        print(traceback.format_exc()) # Print full traceback to terminal logs for safety
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/optimize-k-scan")
async def optimize_k_scan(file: UploadFile = File(...), max_k: Optional[int] = Form(None)):
    try:
        file_bytes = await file.read()
        order_data = parse_order_file(file_bytes, file.filename)
        cog_inputs = []
        for row in order_data["aggregated"].to_dict("records"):
            cog_inputs.append({
                "lat": row["latitude"], "lon": row["longitude"],
                "demand": row.get("total_weight_kg") or row.get("total_units") or 1.0,
                "original_demand": row.get("total_weight_kg") or row.get("total_units") or 1.0,
                **{k: v for k, v in row.items() if k not in ["latitude", "longitude"]}
            })
        return k_scan(cog_inputs, max_k)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/cog")
async def cog_endpoint(file: UploadFile = File(...), num_warehouses: int = Form(...), planning_horizon_years: int = Form(DEFAULT_PLANNING_HORIZON_YEARS), zone_metadata_file: Optional[UploadFile] = File(None)):
    try:
        file_bytes = await file.read()
        order_data = parse_order_file(file_bytes, file.filename)
        cog_inputs = []
        for row in order_data["aggregated"].to_dict("records"):
            cog_inputs.append({
                "lat": row["latitude"], "lon": row["longitude"],
                "demand": row.get("total_weight_kg") or row.get("total_units") or 1.0,
                "original_demand": row.get("total_weight_kg") or row.get("total_units") or 1.0,
                **{k: v for k, v in row.items() if k not in ["latitude", "longitude"]}
            })
        return multi_facility_cog(cog_inputs, num_warehouses)
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/optimize-network")
async def optimize_network_endpoint(
    order_file: UploadFile = File(...), existing_dc_file: UploadFile = File(...), candidate_dc_file: UploadFile = File(...),
    flexe_dc_file: Optional[UploadFile] = File(None), rate_card_file: UploadFile = File(...), inventory_file: Optional[UploadFile] = File(None),
    bom_file: Optional[UploadFile] = File(None),  # NEW
    fixed_new: Optional[int] = Form(None), min_new: Optional[int] = Form(None), max_new: Optional[int] = Form(None),
    max_transit_days: float = Form(DEFAULT_MAX_TRANSIT_DAYS), sla_target: float = Form(DEFAULT_SLA_TARGET),
    planning_horizon_years: int = Form(DEFAULT_PLANNING_HORIZON_YEARS), dc_economic_life_years: int = Form(DEFAULT_DC_ECONOMIC_LIFE_YEARS),
    max_utilization_pct: float = Form(DEFAULT_MAX_UTILIZATION_PCT), run_sensitivity_sweep: bool = Form(False), zone_metadata_file: Optional[UploadFile] = File(None),
):
    try:
        bom_df = parse_bom_file(await bom_file.read(), bom_file.filename) if bom_file else None
        order_data = parse_order_file(await order_file.read(), order_file.filename, bom_df)
        existing_dcs = parse_existing_dc_file(await existing_dc_file.read(), existing_dc_file.filename)
        candidate_dcs = parse_candidate_dc_file(await candidate_dc_file.read(), candidate_dc_file.filename)
        rate_card = parse_rate_card(await rate_card_file.read(), rate_card_file.filename)
        
        zone_growth = {}
        if zone_metadata_file:
            meta_df = parse_zone_metadata_file(await zone_metadata_file.read(), zone_metadata_file.filename)
            zone_growth = dict(zip(meta_df["zone"], meta_df["annual_demand_growth_pct"] / 100.0))

        result = optimize_network(
            demand_zones=order_data["aggregated"], existing_dcs=existing_dcs, candidate_dcs=candidate_dcs, flexe_dcs=pd.DataFrame(),
            rate_card=rate_card, fixed_new=fixed_new, min_new=min_new, max_new=max_new, max_transit_days=max_transit_days,
            sla_target=sla_target, planning_horizon_years=planning_horizon_years, dc_economic_life_years=dc_economic_life_years,
            max_utilization_pct=max_utilization_pct, zone_growth=zone_growth, days_in_data=order_data["days_in_data"]
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/optimize-network-me")
async def optimize_network_me_endpoint(
    order_file: UploadFile = File(...), existing_dc_file: UploadFile = File(...), candidate_dc_file: UploadFile = File(...),
    rate_card_file: UploadFile = File(...), inventory_file: Optional[UploadFile] = File(None), zone_metadata_file: Optional[UploadFile] = File(None),
    bom_file: Optional[UploadFile] = File(None),  # NEW
    max_transit_days: float = Form(5.0), sla_target: float = Form(DEFAULT_SLA_TARGET), planning_horizon_years: int = Form(DEFAULT_PLANNING_HORIZON_YEARS),
    dc_economic_life_years: int = Form(DEFAULT_DC_ECONOMIC_LIFE_YEARS), max_utilization_pct: float = Form(DEFAULT_MAX_UTILIZATION_PCT),
    fixed_new_cdc: Optional[int] = Form(None), min_new_cdc: Optional[int] = Form(None), max_new_cdc: Optional[int] = Form(None),
    fixed_new_rdc: Optional[int] = Form(None), min_new_rdc: Optional[int] = Form(None), max_new_rdc: Optional[int] = Form(None),
    allow_cdc_direct: bool = Form(False)
):
    try:
        bom_df = parse_bom_file(await bom_file.read(), bom_file.filename) if bom_file else None
        order_data = parse_order_file(await order_file.read(), order_file.filename, bom_df)
        existing_dcs = parse_existing_dc_file(await existing_dc_file.read(), existing_dc_file.filename)
        candidate_dcs = parse_candidate_dc_file(await candidate_dc_file.read(), candidate_dc_file.filename)
        rate_card = parse_rate_card(await rate_card_file.read(), rate_card_file.filename)

        zone_growth = {}
        if zone_metadata_file:
            meta_df = parse_zone_metadata_file(await zone_metadata_file.read(), zone_metadata_file.filename)
            zone_growth = dict(zip(meta_df["zone"], meta_df["annual_demand_growth_pct"] / 100.0))

        result = optimize_network_multiechelon(
            demand_zones=order_data["aggregated"], existing_dcs=existing_dcs, candidate_dcs=candidate_dcs,
            rate_card=rate_card, fixed_new_cdc=fixed_new_cdc, min_new_cdc=min_new_cdc, max_new_cdc=max_new_cdc,
            fixed_new_rdc=fixed_new_rdc, min_new_rdc=min_new_rdc, max_new_rdc=max_new_rdc, max_transit_days=max_transit_days,
            sla_target=sla_target, planning_horizon_years=planning_horizon_years, dc_economic_life_years=dc_economic_life_years,
            max_utilization_pct=max_utilization_pct, zone_growth=zone_growth, days_in_data=order_data["days_in_data"], allow_cdc_direct=allow_cdc_direct
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/baseline")
async def baseline_endpoint(
    order_file: UploadFile = File(...), existing_dc_file: UploadFile = File(...), rate_card_file: UploadFile = File(...),
    bom_file: Optional[UploadFile] = File(None)  # NEW
):
    try:
        bom_df = parse_bom_file(await bom_file.read(), bom_file.filename) if bom_file else None
        order_data = parse_order_file(await order_file.read(), order_file.filename, bom_df)
        existing_dcs = parse_existing_dc_file(await existing_dc_file.read(), existing_dc_file.filename)
        rate_card = parse_rate_card(await rate_card_file.read(), rate_card_file.filename)

        result = compute_baseline(raw_orders=order_data["raw"], aggregated_zones=order_data["aggregated"], existing_dcs=existing_dcs, rate_card=rate_card, days_in_data=order_data["days_in_data"])
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/optimize-flow-me")
async def optimize_flow_me_endpoint(
    order_file: UploadFile = File(...), existing_dc_file: UploadFile = File(...), rate_card_file: UploadFile = File(...),
    inventory_file: Optional[UploadFile] = File(None), bom_file: Optional[UploadFile] = File(None),
    max_transit_days: float = Form(5.0), max_utilization_pct: float = Form(DEFAULT_MAX_UTILIZATION_PCT), allow_cdc_direct: bool = Form(False)
):
    try:
        bom_df = parse_bom_file(await bom_file.read(), bom_file.filename) if bom_file else None
        order_data = parse_order_file(await order_file.read(), order_file.filename, bom_df)
        existing_dcs = parse_existing_dc_file(await existing_dc_file.read(), existing_dc_file.filename)
        rate_card = parse_rate_card(await rate_card_file.read(), rate_card_file.filename)

        result = optimize_flow_multiechelon(
            aggregated_zones=order_data["aggregated"], existing_dcs=existing_dcs, rate_card=rate_card, days_in_data=order_data["days_in_data"],
            max_transit_days=max_transit_days, max_utilization_pct=max_utilization_pct, allow_cdc_direct=allow_cdc_direct
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/optimize-flow")
async def optimize_flow_endpoint(
    order_file: UploadFile = File(...), existing_dc_file: UploadFile = File(...), rate_card_file: UploadFile = File(...),
    bom_file: Optional[UploadFile] = File(None),
    max_transit_days: float = Form(5.0), sla_target: float = Form(DEFAULT_SLA_TARGET),
    max_utilization_pct: float = Form(DEFAULT_MAX_UTILIZATION_PCT)
):
    """Single-echelon flow optimization — also used by simulation module."""
    try:
        bom_df = parse_bom_file(await bom_file.read(), bom_file.filename) if bom_file else None
        order_data = parse_order_file(await order_file.read(), order_file.filename, bom_df)
        existing_dcs = parse_existing_dc_file(await existing_dc_file.read(), existing_dc_file.filename)
        rate_card = parse_rate_card(await rate_card_file.read(), rate_card_file.filename)

        result = optimize_flow(
            aggregated_zones=order_data["aggregated"], existing_dcs=existing_dcs, rate_card=rate_card,
            days_in_data=order_data["days_in_data"], max_transit_days=max_transit_days,
            max_utilization_pct=max_utilization_pct
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))