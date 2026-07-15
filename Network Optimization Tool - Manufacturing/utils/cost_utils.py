"""
cost_utils.py
-------------
Shared cost model utilities used by Baseline, Flow Optimizer,
and Network Optimizer to ensure consistent cost assumptions.

Covers:
  - Fallback rates for missing rate card entries
  - Cost annualization from partial data periods
  - Inventory holding cost (Fix 2.1)
  - UOM sanity checks (Fix 1.8)
  - Central configuration defaults (Fix 4.4)
"""

import pandas as pd

# ─────────────────────────────────────────────────────────────────────────────
# CENTRAL CONFIG (Fix 4.4)
# ─────────────────────────────────────────────────────────────────────────────

DAYS_PER_YEAR                  = 365

# Defaults — used by main.py / endpoints
DEFAULT_PLANNING_HORIZON_YEARS = 5
DEFAULT_SLA_TARGET             = 0.95
DEFAULT_MAX_TRANSIT_DAYS       = 3.0
DEFAULT_DC_ECONOMIC_LIFE_YEARS = 15     # Fix 2.3 — for opening cost amortization
DEFAULT_MAX_UTILIZATION_PCT    = 85.0   # planned DC headroom (peak buffer)

# Modes
MODE_ROAD = "road"
MODE_AIR  = "air"
ALL_MODES = (MODE_ROAD, MODE_AIR)

# UOM sanity guardrails (Fix 1.8)
UOM_RATIO_WARN_HIGH = 100.0
UOM_RATIO_WARN_LOW  = 0.01


# ─────────────────────────────────────────────────────────────────────────────
# RATE INDEX BUILDER — multimodal
# ─────────────────────────────────────────────────────────────────────────────
# Synthetic per-DC fallback rates were removed in the multimodal refactor.
# A lane with no rate-card entry is now FORBIDDEN from the optimizer's
# decision space rather than getting a 1.5×-max guess. Real rate cards
# work this way: absence of a lane means "we don't ship there".

def build_rate_index(rate_card: dict, dc_names: list[str] = None) -> dict:
    """
    Build mode-aware lookup dicts from a multimodal rate card.

    Returns a dict with keys:
        road_rates:    {(dc_lower, zone_lower): rate_per_kg}
        road_transits: {(dc_lower, zone_lower): transit_days}
        air_rates:     {(dc_lower, zone_lower): air_rate_per_kg}
        air_transits:  {(dc_lower, zone_lower): air_transit_days}
        has_air:       bool — whether the rate card declared the air columns

    Per-mode rules (mirrors the parser):
      - A road rate without road transit is allowed; transit comes from
        haversine-derived road distance / speed.
      - An air rate without air transit is impossible (parser rejects).
      - A lane absent from the rate card cannot be used by the optimizer
        (no synthetic fallback rate any more).
    """
    rc_df = rate_card["df"]
    has_air = bool(rate_card.get("has_air", False))

    def _index(col_filter, val_col):
        sub = rc_df[col_filter].copy()
        return {
            (str(r["origin_dc"]).lower(), str(r["destination_zone"]).lower()):
                float(r[val_col])
            for _, r in sub.iterrows()
        }

    road_rates    = _index(rc_df["rate_per_kg"].notna(),  "rate_per_kg")
    road_transits = _index(rc_df["transit_days"].notna(), "transit_days") \
        if "transit_days" in rc_df.columns else {}

    if has_air:
        air_rates    = _index(rc_df["air_rate_per_kg"].notna(),   "air_rate_per_kg")
        air_transits = _index(rc_df["air_transit_days"].notna(),  "air_transit_days")
    else:
        air_rates    = {}
        air_transits = {}

    return {
        "road_rates":    road_rates,
        "road_transits": road_transits,
        "air_rates":     air_rates,
        "air_transits":  air_transits,
        "has_air":       has_air,
    }


def get_rate(
    rate_index: dict,
    dc_name: str,
    zone_name: str,
    mode: str = MODE_ROAD,
) -> tuple:
    """
    Look up rate for a DC-zone pair on a given mode.

    Returns (rate_or_None, source) where source is:
        "rate_card" — found in the rate card
        "missing"   — lane has no rate for this mode; caller MUST forbid
                      this (DC, mode) combination from the LP.

    No synthetic fallback rates anymore (multimodal refactor).
    """
    key = (dc_name.lower(), zone_name.lower())
    if mode == MODE_AIR:
        rate = rate_index.get("air_rates", {}).get(key)
    else:
        rate = rate_index.get("road_rates", {}).get(key)

    if rate is None:
        return (None, "missing")
    return (rate, "rate_card")


def get_transit(
    rate_index: dict,
    dc_name: str,
    zone_name: str,
    derived_transit_days: float = 0.0,
    mode: str = MODE_ROAD,
) -> tuple:
    """
    Look up transit days for a DC-zone pair on a given mode.

    Returns (transit_days_or_None, source) where source is:
        "rate_card" — carrier-quoted (mandatory for both road and air)
        "missing"   — no transit declared for this mode; lane unusable

    Both road and air transit are mandatory in the rate card.
    The parser enforces that every road rate has a paired transit_days,
    and every air rate has a paired air_transit_days. No fallback for
    either mode.

    The derived_transit_days parameter is deprecated and ignored; kept
    only for backward-compatible call signatures.
    """
    key = (dc_name.lower(), zone_name.lower())

    if mode == MODE_AIR:
        quoted = rate_index.get("air_transits", {}).get(key)
        if quoted is not None:
            return (float(quoted), "rate_card")
        return (None, "missing")

    quoted = rate_index.get("road_transits", {}).get(key)
    if quoted is not None:
        return (float(quoted), "rate_card")
    return (None, "missing")


def lane_modes_available(rate_index: dict, dc_name: str, zone_name: str) -> list:
    """
    Return list of modes (subset of ['road','air']) usable on this lane.

    A mode is usable iff:
      - road: both rate_per_kg AND transit_days present in rate card
      - air:  both air_rate_per_kg AND air_transit_days present

    A lane with no usable mode means the optimizer cannot route demand
    through this DC for this zone at all — caller should constrain
    x[zone, dc, *] = 0 and surface infeasibility cleanly if a zone has
    no usable lane to any DC.
    """
    modes = []
    if get_rate(rate_index, dc_name, zone_name, MODE_ROAD)[0] is not None:
        modes.append(MODE_ROAD)
    if rate_index.get("has_air", False):
        air_rate, _    = get_rate(rate_index, dc_name, zone_name, MODE_AIR)
        air_transit, _ = get_transit(rate_index, dc_name, zone_name, 0.0, MODE_AIR)
        if air_rate is not None and air_transit is not None:
            modes.append(MODE_AIR)
    return modes


# ─────────────────────────────────────────────────────────────────────────────
# ANNUALIZATION — scale partial-period costs to full year
# ─────────────────────────────────────────────────────────────────────────────

def annualize(value: float, days_in_data: int) -> float:
    """
    Scale a cost or metric from the data period to a full year.
    annualized = value × (365 / days_in_data)
    """
    if days_in_data <= 0:
        return value
    return value * (DAYS_PER_YEAR / days_in_data)


def annualization_factor(days_in_data: int) -> float:
    """Return the multiplier to annualize a period value."""
    if days_in_data <= 0:
        return 1.0
    return DAYS_PER_YEAR / days_in_data


# ─────────────────────────────────────────────────────────────────────────────
# INVENTORY HOLDING COST (Fix 2.1)
# ─────────────────────────────────────────────────────────────────────────────

def annual_holding_cost(
    annual_throughput_units: float,
    avg_inventory_value:     float,
    days_of_stock:           float,
    carrying_rate_pct:       float,
) -> float:
    """
    Compute annual inventory holding cost for a DC.

    Formula:
        avg_inventory_units = annual_throughput / 365 × days_of_stock
        avg_inventory_value_total = avg_inventory_units × avg_inventory_value
        annual_holding_cost = avg_inventory_value_total × carrying_rate_pct/100

    This is the standard "carrying cost" model used in network design:
    holding cost scales linearly with throughput at a single DC, but
    rises sub-linearly when demand is split across more DCs (the
    square-root law for safety stock — handled at network-summary level).

    Parameters
    ----------
    annual_throughput_units : annual orders/units processed at this DC
    avg_inventory_value     : average ₹ value per unit of inventory
    days_of_stock           : days of forward-cover inventory held
    carrying_rate_pct       : annual carrying cost as % (e.g. 18 = 18%)

    Returns
    -------
    Annual holding cost in ₹ (float)
    """
    if (annual_throughput_units <= 0 or avg_inventory_value <= 0
            or days_of_stock <= 0 or carrying_rate_pct <= 0):
        return 0.0

    daily_throughput   = annual_throughput_units / DAYS_PER_YEAR
    avg_inventory_qty  = daily_throughput * days_of_stock
    inventory_value    = avg_inventory_qty * avg_inventory_value
    return inventory_value * (carrying_rate_pct / 100.0)


def network_holding_cost(
    dc_throughputs: list[float],
    dc_inventory_params: list[dict],
) -> float:
    """
    Compute total network-level annual holding cost across multiple DCs.

    Each DC's holding cost is computed independently using its own
    inventory parameters. This is the cycle-stock + working-stock
    component. Safety-stock pooling effects (square-root law) are
    NOT modeled here — they would require a separate decomposition
    of cycle vs. safety stock.

    Parameters
    ----------
    dc_throughputs       : list of annual throughputs per DC
    dc_inventory_params  : list of dicts with keys:
                          avg_inventory_value, days_of_stock, carrying_rate_pct

    Returns
    -------
    Total annual holding cost (float)
    """
    total = 0.0
    for thr, params in zip(dc_throughputs, dc_inventory_params):
        total += annual_holding_cost(
            thr,
            params.get("avg_inventory_value", 0),
            params.get("days_of_stock", 0),
            params.get("carrying_rate_pct", 0),
        )
    return total


# ─────────────────────────────────────────────────────────────────────────────
# UOM SANITY CHECK (Fix 1.8)
# ─────────────────────────────────────────────────────────────────────────────

def check_uom_consistency(
    rate_card_df:        pd.DataFrame,
    avg_weight_per_order: float,
    median_variable_cost: float,
) -> list[str]:
    """
    Sanity-check that transport rate (₹/kg) and variable cost (₹/order)
    are on compatible scales. Returns a list of warning strings.

    If transport-cost-per-order = rate × avg_weight is wildly different
    from variable-cost-per-order (>100× or <0.01×), flag a possible
    UOM or currency mismatch.
    """
    warnings = []

    if rate_card_df is None or rate_card_df.empty:
        return warnings
    if avg_weight_per_order <= 0 or median_variable_cost <= 0:
        return warnings

    median_rate = float(rate_card_df["rate_per_kg"].median())
    implied_transport_per_order = median_rate * avg_weight_per_order
    ratio = implied_transport_per_order / median_variable_cost

    if ratio > UOM_RATIO_WARN_HIGH or ratio < UOM_RATIO_WARN_LOW:
        warnings.append(
            f"Possible UOM mismatch: median transport "
            f"({median_rate:.2f}/kg × {avg_weight_per_order:.1f}kg/order = "
            f"{implied_transport_per_order:.2f}/order) is {ratio:.1f}× "
            f"variable handling ({median_variable_cost:.2f}/order). "
            f"Verify rate card and DC variable costs are on consistent UOM/currency."
        )

    return warnings
