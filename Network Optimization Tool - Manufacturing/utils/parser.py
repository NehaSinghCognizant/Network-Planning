import ast
import pandas as pd
import numpy as np
from io import BytesIO

# ─────────────────────────────────────────────────────────────────────────────
# BOM PARSER (NEW for Manufacturing)
# ─────────────────────────────────────────────────────────────────────────────

def parse_bom_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """
    Parse a Bill of Materials file.
    Required columns: fg_sku, rm_sku, qty_required
    """
    df = _read_file(file_bytes, filename)
    required = {"fg_sku", "rm_sku", "qty_required"}
    _check_columns(df, required, filename)

    df["fg_sku"] = df["fg_sku"].astype(str).str.strip().str.lower()
    df["qty_required"] = pd.to_numeric(df["qty_required"], errors="coerce").fillna(1.0)
    
    # We aggregate the total RM multiplier per FG SKU
    agg_df = df.groupby("fg_sku")["qty_required"].sum().reset_index()
    agg_df = agg_df.rename(columns={"qty_required": "bom_multiplier"})
    return agg_df

# ─────────────────────────────────────────────────────────────────────────────
# ORDER DATA PARSER (Updated for BOM)
# ─────────────────────────────────────────────────────────────────────────────

def parse_order_file(file_bytes: bytes, filename: str, bom_df: pd.DataFrame = None) -> dict:
    df = _read_file(file_bytes, filename)
    warnings_out: list[str] = []

    required = {
        "order_id", "sku", "destination", "latitude",
        "longitude", "zone", "shipping_date", "quantity",
        "weight_kg", "volume_m3", "source_dc", "source_rdc",
    }
    _check_columns(df, required, filename)

    n_rows_in = len(df)
    df["latitude"]  = _safe_to_numeric(df, "latitude",  filename, warnings_out)
    df["longitude"] = _safe_to_numeric(df, "longitude", filename, warnings_out)
    df["quantity"]  = pd.to_numeric(df["quantity"],  errors="coerce")
    df["weight_kg"] = pd.to_numeric(df["weight_kg"], errors="coerce")
    df["volume_m3"] = pd.to_numeric(df["volume_m3"], errors="coerce").fillna(0)
    df["sku"]       = df["sku"].astype(str).str.strip().str.lower()

    df = df.dropna(subset=["latitude", "longitude", "quantity", "zone", "weight_kg"])

    df["source_rdc"] = df["source_rdc"].astype(str).str.strip().replace({"nan": None, "": None, "none": None, "null": None})

    n_dropped = n_rows_in - len(df)
    if n_dropped > 0:
        warnings_out.append(f"{filename}: dropped {n_dropped} of {n_rows_in} rows due to missing essential fields.")

    if df.empty: raise ValueError(f"{filename}: no valid rows after cleaning.")
    if (df["quantity"] <= 0).any(): raise ValueError(f"{filename}: all quantity values must be > 0.")
    if (df["weight_kg"] <= 0).any(): raise ValueError(f"{filename}: all weight_kg values must be > 0.")

    if "mode" in df.columns:
        df["mode"] = df["mode"].astype(str).str.strip().str.lower().replace({"nan": "", "none": "", "null": ""})
        df["mode"] = df["mode"].replace({"": "road"})
        valid = {"road", "air"}
        bad = df[~df["mode"].isin(valid)]
        if not bad.empty: raise ValueError(f"{filename}: invalid 'mode'. Allowed: 'road', 'air'.")
    else:
        df["mode"] = "road"

    df["source_dc"] = df["source_dc"].astype(str).str.strip().replace({"nan": None, "": None, "none": None, "null": None})
    if df["source_dc"].isna().sum() > 0: raise ValueError(f"{filename}: source_dc is required.")

    df["shipping_date_parsed"] = pd.to_datetime(df["shipping_date"], errors="coerce")
    valid_dates = df["shipping_date_parsed"].dropna()
    min_date = valid_dates.min()
    max_date = valid_dates.max()
    days_in_data = max(int((max_date - min_date).days) + 1, 1)

    # Apply BOM Logic
    if bom_df is not None and not bom_df.empty:
        bom_dict = dict(zip(bom_df["fg_sku"], bom_df["bom_multiplier"]))
        df["bom_multiplier"] = df["sku"].map(bom_dict).fillna(1.0)
    else:
        df["bom_multiplier"] = 1.0

    df["rm_weight_kg"] = df["weight_kg"] * df["bom_multiplier"]
    df["rm_quantity"]  = df["quantity"] * df["bom_multiplier"]

    raw_cols = [
        "order_id", "sku", "destination", "latitude", "longitude", "zone", 
        "shipping_date", "quantity", "weight_kg", "volume_m3", "source_dc", "source_rdc", "mode",
    ]
    raw = df[raw_cols].copy()

    def weighted_centroid(group):
        w = group["quantity"]
        n_orders = len(group)
        fg_units = float(group["quantity"].sum())
        rm_units = float(group["rm_quantity"].sum())
        fg_weight = float(group["weight_kg"].sum())
        rm_weight = float(group["rm_weight_kg"].sum())

        bom_weight_mult = rm_weight / fg_weight if fg_weight > 0 else 1.0
        bom_qty_mult    = rm_units / fg_units if fg_units > 0 else 1.0

        dc_order_counts = group.groupby("source_dc").size()
        dc_split = {dc: round(float(cnt / n_orders), 4) for dc, cnt in dc_order_counts.items()}
        primary_dc = dc_order_counts.idxmax()

        rdc_order_counts = group[group["source_rdc"].notna()].groupby("source_rdc").size()
        rdc_split = {rdc: round(float(cnt / n_orders), 4) for rdc, cnt in rdc_order_counts.items()}
        primary_rdc = rdc_order_counts.idxmax() if not rdc_order_counts.empty else None

        return pd.Series({
            "latitude":          np.average(group["latitude"],  weights=w),
            "longitude":         np.average(group["longitude"], weights=w),
            "total_orders":      n_orders,
            "total_units":       fg_units,
            "total_weight_kg":   fg_weight,
            "total_volume_m3":   float(group["volume_m3"].sum()),
            "bom_weight_multiplier": float(bom_weight_mult),
            "bom_qty_multiplier":    float(bom_qty_mult),
            "destination_count": int(group["destination"].nunique()),
            "source_dc":         primary_dc,
            "dc_split":          dc_split,
            "source_rdc":        primary_rdc,
            "rdc_split":         rdc_split,
        })

    try:
        aggregated = df.groupby("zone").apply(weighted_centroid, include_groups=False).reset_index()
    except TypeError:
        # Older pandas without include_groups parameter
        aggregated = df.groupby("zone").apply(weighted_centroid).reset_index()

    return {
        "aggregated": aggregated, "raw": raw, "days_in_data": days_in_data,
        "date_range": {"min_date": min_date.strftime("%Y-%m-%d"), "max_date": max_date.strftime("%Y-%m-%d")},
        "warnings": warnings_out,
    }

def parse_demand_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    df = _read_file(file_bytes, filename)
    required = {"city", "latitude", "longitude", "demand"}
    _check_columns(df, required, filename)
    df["latitude"]  = _safe_to_numeric(df, "latitude",  filename)
    df["longitude"] = _safe_to_numeric(df, "longitude", filename)
    df["demand"]    = pd.to_numeric(df["demand"], errors="coerce")
    df = df.dropna(subset=["latitude", "longitude", "demand"])
    if df.empty: raise ValueError(f"{filename}: no valid rows found after cleaning.")
    return df

def parse_existing_dc_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    df = _read_file(file_bytes, filename)
    required = {
        "node_name", "latitude", "longitude", "throughput_capacity_daily", "fixed_cost_annual",
        "variable_cost_per_unit", "closure_cost", "closable", "max_storage_m3", "node_type",
    }
    _check_columns(df, required, filename)
    df = _clean_dc_numerics(df, filename)
    valid_types = {"cdc", "rdc", "flexi"}
    df["node_type"] = df["node_type"].astype(str).str.strip().str.lower()
    if not df[~df["node_type"].isin(valid_types)].empty:
        raise ValueError(f"{filename}: 'node_type' column has invalid values.")

    df["rdc_buffer_m3"] = pd.to_numeric(df["rdc_buffer_m3"], errors="coerce").fillna(0) if "rdc_buffer_m3" in df.columns else 0.0
    df["flexi_rate_per_m3"] = pd.to_numeric(df["flexi_rate_per_m3"], errors="coerce").fillna(0) if "flexi_rate_per_m3" in df.columns else 0.0

    raw_closable = df["closable"].astype(str).str.strip().str.lower()
    mapping = {"yes": True, "no": False, "true": True, "false": False, "1": True, "0": False, "y": True, "n": False}
    df["closable"] = raw_closable.map(mapping)
    if df["closable"].isna().any(): raise ValueError(f"{filename}: 'closable' column has invalid values.")
    
    df["dc_type"] = "existing"
    df["fixed_cost"] = df["fixed_cost_annual"]
    return df

def parse_candidate_dc_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    df = _read_file(file_bytes, filename)
    required = {
        "node_name", "latitude", "longitude", "throughput_capacity_daily", "fixed_cost_annual",
        "variable_cost_per_unit", "opening_cost", "max_storage_m3", "node_type",
    }
    _check_columns(df, required, filename)
    df = _clean_dc_numerics(df, filename)
    valid_types = {"cdc", "rdc", "flexi", "any"}
    df["node_type"] = df["node_type"].astype(str).str.strip().str.lower()
    if not df[~df["node_type"].isin(valid_types)].empty: raise ValueError(f"{filename}: 'node_type' column has invalid values.")
    
    df["rdc_buffer_m3"] = pd.to_numeric(df["rdc_buffer_m3"], errors="coerce").fillna(0) if "rdc_buffer_m3" in df.columns else 0.0
    df["flexi_rate_per_m3"] = pd.to_numeric(df["flexi_rate_per_m3"], errors="coerce").fillna(0) if "flexi_rate_per_m3" in df.columns else 0.0

    df["dc_type"] = "candidate"
    df["fixed_cost"] = df["fixed_cost_annual"]
    return df

def parse_flexe_dc_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    df = _read_file(file_bytes, filename)
    required = {"node_name", "latitude", "longitude", "max_storage_m3", "rate_per_m3_per_day", "variable_cost_per_unit"}
    _check_columns(df, required, filename)
    df["latitude"] = _safe_to_numeric(df, "latitude", filename)
    df["longitude"] = _safe_to_numeric(df, "longitude", filename)
    df["max_storage_m3"] = pd.to_numeric(df["max_storage_m3"], errors="coerce").fillna(0)
    df["rate_per_m3_per_day"] = pd.to_numeric(df["rate_per_m3_per_day"], errors="coerce").fillna(0)
    df["variable_cost_per_unit"] = pd.to_numeric(df["variable_cost_per_unit"], errors="coerce").fillna(0)
    df["handling_in_per_unit"] = pd.to_numeric(df["handling_in_per_unit"], errors="coerce").fillna(0) if "handling_in_per_unit" in df.columns else 0.0
    df["throughput_capacity_daily"] = pd.to_numeric(df["throughput_capacity_daily"], errors="coerce").fillna(0) if "throughput_capacity_daily" in df.columns else (df["max_storage_m3"] / 0.5).clip(lower=100)
    df = df.dropna(subset=["latitude", "longitude"])
    
    df["node_type"] = "flexi"
    df["dc_type"] = "flexe"
    df["fixed_cost_annual"] = 0.0
    df["opening_cost"] = 0.0
    df["closure_cost"] = 0.0
    df["closable"] = False
    df["avg_inventory_value"] = 0.0
    df["days_of_stock"] = 0.0
    df["carrying_rate_pct"] = 0.0
    df["rdc_buffer_m3"] = 0.0
    df["flexi_rate_per_m3"] = df["rate_per_m3_per_day"]
    df["fixed_cost"] = 0.0
    return df

def parse_rate_card(file_bytes: bytes, filename: str) -> dict:
    df = _read_file(file_bytes, filename)
    cols = set(df.columns)
    required = {"origin_dc", "destination_zone", "rate_per_kg", "transit_days"}
    missing = required - cols
    if missing: raise ValueError(f"{filename}: missing required columns: {', '.join(sorted(missing))}.")

    has_air_rate = "air_rate_per_kg" in cols
    has_air_transit = "air_transit_days" in cols
    if has_air_rate ^ has_air_transit: raise ValueError(f"{filename}: multimodal rate cards must declare BOTH air_rate_per_kg AND air_transit_days.")
    has_air = has_air_rate and has_air_transit

    df["origin_dc"] = df["origin_dc"].astype(str).str.strip()
    df["destination_zone"] = df["destination_zone"].astype(str).str.strip()
    df["rate_per_kg"] = pd.to_numeric(df["rate_per_kg"], errors="coerce")
    df["transit_days"] = pd.to_numeric(df["transit_days"], errors="coerce")
    if has_air:
        df["air_rate_per_kg"] = pd.to_numeric(df["air_rate_per_kg"], errors="coerce")
        df["air_transit_days"] = pd.to_numeric(df["air_transit_days"], errors="coerce")
    else:
        df["air_rate_per_kg"] = float("nan")
        df["air_transit_days"] = float("nan")

    df = df.dropna(subset=["origin_dc", "destination_zone"])
    df = df[df["origin_dc"].str.len() > 0]
    df = df[df["destination_zone"].str.len() > 0]

    road_partial = df["rate_per_kg"].notna() & ~df["transit_days"].notna()
    if road_partial.any(): raise ValueError(f"{filename}: row(s) have rate_per_kg but no transit_days.")

    no_mode = ~(df["rate_per_kg"].notna() | (df["air_rate_per_kg"].notna() & df["air_transit_days"].notna()))
    n_drop = int(no_mode.sum())
    if no_mode.any(): df = df[~no_mode]
    if df.empty: raise ValueError(f"{filename}: no valid rate rows after cleaning.")

    return {
        "df": df[["origin_dc", "destination_zone", "rate_per_kg", "transit_days", "air_rate_per_kg", "air_transit_days"]].reset_index(drop=True),
        "description": f"Origin DC → Dest Zone · road rate/transit{' + air rate/transit' if has_air else ''}",
        "has_air": has_air, "rows_dropped_no_mode": n_drop, "warnings": [],
    }

def parse_zone_metadata_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    df = _read_file(file_bytes, filename)
    required = {"zone", "annual_demand_growth_pct"}
    _check_columns(df, required, filename)
    df["zone"] = df["zone"].astype(str).str.strip()
    df["annual_demand_growth_pct"] = pd.to_numeric(df["annual_demand_growth_pct"], errors="coerce").fillna(0.0)
    df = df.dropna(subset=["zone"])
    df = df[df["zone"].str.len() > 0]
    return df[["zone", "annual_demand_growth_pct"]].drop_duplicates("zone").reset_index(drop=True)

def parse_dc_split(raw, zone_name: str) -> dict:
    if isinstance(raw, dict): return raw
    if isinstance(raw, str):
        try: return ast.literal_eval(raw)
        except: return {}
    return {}

def parse_inventory_file(file_bytes: bytes, filename: str, known_dc_names: list[str]) -> dict:
    df = _read_file(file_bytes, filename)
    if "sku" not in df.columns: raise ValueError("Missing 'sku' column.")
    df["sku"] = df["sku"].astype(str).str.strip()
    return {"inventory": {}, "skus": df["sku"].tolist(), "dc_columns": [], "warnings": []}

def build_sku_zone_demand(raw_orders: pd.DataFrame) -> dict:
    return {}

def _read_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    fname = filename.lower()
    if fname.endswith(".csv"): df = pd.read_csv(BytesIO(file_bytes))
    elif fname.endswith((".xlsx", ".xls")): df = pd.read_excel(BytesIO(file_bytes))
    else: raise ValueError("Unsupported file type.")
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    return df

def _check_columns(df: pd.DataFrame, required: set, filename: str):
    missing = required - set(df.columns)
    if missing: raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

def _safe_to_numeric(df: pd.DataFrame, col: str, filename: str, warnings_out: list = None) -> pd.Series:
    return pd.to_numeric(df[col], errors="coerce")

def _clean_dc_numerics(df: pd.DataFrame, filename: str) -> pd.DataFrame:
    core_cols = ["latitude", "longitude", "fixed_cost_annual", "variable_cost_per_unit", "throughput_capacity_daily", "max_storage_m3"]
    for col in core_cols + ["closure_cost", "opening_cost"]:
        if col in df.columns: df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=core_cols)
    df["avg_inventory_value"] = 0.0
    df["days_of_stock"] = 0.0
    df["carrying_rate_pct"] = 0.0
    return df