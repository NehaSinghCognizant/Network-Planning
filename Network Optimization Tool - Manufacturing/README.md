# NetOpt — Supply Chain Network Optimization

A browser-based tool for optimizing manufacturing supply chain networks. Covers four modules: **Baseline Analysis**, **Greenfield Facility Analysis (GFA)**, **Network Optimization (MILP)**, and **What-If Simulation**.

Built for multi-echelon manufacturing networks with Suppliers (raw material sources), Manufacturing Sites (production facilities), and Customer Zones (demand destinations).

---

## Quick Start

### Prerequisites

- Python 3.10 or later — [download here](https://www.python.org/downloads/)
  - During installation, check **"Add Python to PATH"**

### First-Time Setup

```
setup.bat
```

This creates a virtual environment and installs all dependencies.

### Launch

```
start.bat
```

Opens the browser UI and starts the backend server at `http://localhost:8000`. Press `Ctrl+C` in the terminal to stop.

### Stop

```
stop.bat
```

Force-stops any running server processes.

---

## Project Structure

```
├── frontend_index.html          # Single-page UI (Leaflet maps + sidebar panels)
├── main.py                      # FastAPI server — all REST endpoints
├── models/
│   ├── baseline.py              # Current-state cost & utilization analysis
│   ├── cog.py                   # Center-of-Gravity / Weiszfeld algorithm
│   ├── flow_optimizer.py        # LP flow optimization (PuLP/CBC)
│   └── network_optimizer.py     # MILP network design (open/close facilities)
├── utils/
│   ├── parser.py                # CSV/Excel file parsing & validation
│   ├── cost_utils.py            # Shared cost model, rate lookups, annualization
│   └── haversine.py             # Great-circle distance & transit estimation
├── requirements.txt
├── setup.bat / start.bat / stop.bat
└── README.md
```

---

## Modules

### 1. Baseline

Reconstructs the current network cost structure from historical order data. Shows how orders actually flowed through the existing network — transport costs, facility utilization, and service levels.

**Use when:** You need a "before" snapshot to compare optimized scenarios against.

### 2. GFA (Greenfield Facility Analysis)

Finds optimal facility locations using demand-weighted center-of-gravity analysis. Supports fixed-K (specify exact number of facilities) and range mode (scan K=min..max with elbow detection).

**Use when:** You're exploring where to place new facilities from scratch, ignoring existing infrastructure.

### 3. Network Optimization

Mixed-Integer Linear Program (MILP) that jointly decides which existing facilities to keep/close, which candidates to open, and how to route all demand — minimizing total annual cost subject to capacity, SLA, and utilization constraints.

**Use when:** You want a full network redesign recommendation with open/close decisions and cost-optimal flow assignments.

### 4. Simulation

What-if analysis engine that stress-tests any of the three base contexts (Baseline, Flow Optimized, or Network MILP) under three scenarios:

- **Facility Shutdown** — toggle facilities off and watch the network re-route
- **Mode Change** — force all volume to road or air
- **Peak Demand** — inflate demand by 0–200% to test capacity limits

Includes guardrails for relaxing capacity constraints and SLA violations.

---

## Input Files

All files are CSV (or Excel .xlsx/.xls). Column names are case-insensitive and spaces are replaced with underscores.

### Order Data (Required — all modules)

| Column | Type | Description |
|--------|------|-------------|
| `order_id` | string | Unique order identifier |
| `sku` | string | Product SKU code |
| `destination` | string | Customer destination name |
| `latitude` | float | Destination latitude |
| `longitude` | float | Destination longitude |
| `zone` | string | Demand zone (aggregation key) |
| `shipping_date` | date | Ship date (YYYY-MM-DD) |
| `quantity` | int | Units ordered |
| `weight_kg` | float | Shipment weight in kg |
| `volume_m3` | float | Shipment volume in cubic meters |
| `source_dc` | string | Supplier that sourced raw materials |
| `source_rdc` | string | Manufacturing site that fulfilled the order |
| `mode` | string | Transport mode: `road` or `air` (optional, defaults to `road`) |

### Existing Facilities (Required — Baseline, Flow, Network, Simulation)

| Column | Type | Description |
|--------|------|-------------|
| `node_name` | string | Unique facility name |
| `latitude` | float | Facility latitude |
| `longitude` | float | Facility longitude |
| `throughput_capacity_daily` | int | Max daily throughput in **units** |
| `fixed_cost_annual` | float | Annual fixed operating cost ($) |
| `variable_cost_per_unit` | float | Per-unit processing cost ($) |
| `closure_cost` | float | One-time cost to close this facility ($) |
| `closable` | yes/no | Whether the optimizer can close this facility |
| `max_storage_m3` | float | Max storage capacity in cubic meters |
| `node_type` | string | `cdc` (Supplier), `rdc` (Mfg Site), or `flexi` (3PL) |

### Candidate Facilities (Required — Network Optimization)

| Column | Type | Description |
|--------|------|-------------|
| `node_name` | string | Unique candidate name |
| `latitude` | float | Candidate latitude |
| `longitude` | float | Candidate longitude |
| `throughput_capacity_daily` | int | Max daily throughput in **units** |
| `fixed_cost_annual` | float | Annual fixed operating cost ($) |
| `variable_cost_per_unit` | float | Per-unit processing cost ($) |
| `opening_cost` | float | One-time cost to open this facility ($) |
| `max_storage_m3` | float | Max storage capacity in cubic meters |
| `node_type` | string | `cdc`, `rdc`, `flexi`, or `any` (optimizer decides) |

### Rate Card (Required — Baseline, Flow, Network, Simulation)

| Column | Type | Description |
|--------|------|-------------|
| `origin_dc` | string | Origin facility name |
| `destination_zone` | string | Destination zone or facility name |
| `rate_per_kg` | float | Road freight rate ($/kg) |
| `transit_days` | float | Road transit time (days) |
| `air_rate_per_kg` | float | Air freight rate ($/kg) — optional |
| `air_transit_days` | float | Air transit time (days) — required if air rate provided |

The rate card must include lanes for both outbound delivery (Mfg Site → Customer Zone) and inbound replenishment (Supplier → Mfg Site).

### BOM File (Optional)

| Column | Type | Description |
|--------|------|-------------|
| `fg_sku` | string | Finished goods SKU |
| `rm_sku` | string | Raw material SKU |
| `qty_required` | float | RM units needed per FG unit |

When provided, inbound transport costs are scaled by the BOM multiplier (total RM quantity per FG SKU).

### Zone Growth Metadata (Optional — GFA, Network)

| Column | Type | Description |
|--------|------|-------------|
| `zone` | string | Demand zone name |
| `annual_demand_growth_pct` | float | Annual growth rate as percentage (e.g., 5 = 5%) |

---

## Key Concepts

### Annualization

The tool extrapolates partial-period data to a full year. If your order data spans 90 days, all costs and order counts are multiplied by `365 / 90 ≈ 4.06×`. Use at least 30–90 days of data for reliable projections.

### Capacity & Utilization

`throughput_capacity_daily` is in **units** (product quantity), not order count. Utilization is computed as:

```
utilization % = (units routed in period) / (daily capacity × days in data) × 100
```

Baseline utilization should never exceed 100% since it reflects what actually happened. The optimizer respects a configurable max utilization (default 85%) to preserve operational headroom.

### Multi-Echelon Flow

The network has two echelons:

1. **Inbound (RM Supply):** Supplier → Manufacturing Site — weighted by BOM multiplier
2. **Outbound (FG Delivery):** Manufacturing Site → Customer Zone

Both legs contribute to transport cost. The optimizer jointly decides CDC-to-RDC sourcing and RDC-to-Zone delivery.

### Cost Structure

Total annual cost = Transport + Variable (handling) + Fixed (facility) + Opening (amortized) + Closure (amortized)

- **Transport:** rate_per_kg × weight, split into inbound and outbound
- **Variable:** variable_cost_per_unit × units processed
- **Fixed:** fixed_cost_annual for each open facility
- **Opening:** opening_cost / min(economic_life, planning_horizon) for new facilities
- **Closure:** closure_cost / planning_horizon for closed existing facilities

---

## API Endpoints

All endpoints accept `multipart/form-data` with file uploads and form parameters.

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/baseline` | POST | Current-state analysis from historical orders |
| `/optimize` | POST | GFA — center-of-gravity with fixed K |
| `/optimize-k-scan` | POST | GFA — scan K range with elbow detection |
| `/optimize-flow` | POST | Single-echelon flow optimization |
| `/optimize-flow-me` | POST | Multi-echelon flow optimization |
| `/optimize-network` | POST | Single-echelon network design (MILP) |
| `/optimize-network-me` | POST | Multi-echelon network design (MILP) |

The server runs on `http://127.0.0.1:8000`. Full API docs at `http://127.0.0.1:8000/docs` (auto-generated by FastAPI).

---

## Configuration Defaults

| Parameter | Default | Description |
|-----------|---------|-------------|
| Max Transit Days | 3.0 | SLA threshold for delivery time |
| SLA Target | 95% | Minimum % of demand within transit SLA |
| Max Utilization | 85% | Planned facility utilization cap |
| Planning Horizon | 5 years | Period for amortizing opening/closure costs |
| Facility Economic Life | 15 years | Amortization period for opening costs |

All defaults can be overridden via the sidebar form inputs.

---

## Dependencies

Defined in `requirements.txt`:

| Package | Purpose |
|---------|---------|
| FastAPI | REST API framework |
| Uvicorn | ASGI server |
| python-multipart | File upload support |
| NumPy | Numerical computation |
| Pandas | Data manipulation |
| scikit-learn | K-Means clustering (GFA module) |
| PuLP | Linear/mixed-integer programming |
| openpyxl | Excel file reading |

---

## Troubleshooting

**"Is uvicorn running on port 8000?"** — The backend isn't started. Run `start.bat` or manually: `uvicorn main:app --host 127.0.0.1 --port 8000`

**Infeasible result** — The optimizer couldn't find a valid solution. Common causes:
- Rate card doesn't cover all zone-to-facility lanes
- Capacity too low for demand volume
- SLA threshold too tight (try increasing max transit days)
- All facilities of one type (Supplier or Mfg Site) were closed in simulation

**0% utilization everywhere** — Check that `throughput_capacity_daily` is in units (product quantity), not orders. A facility processing 500 units/day should have capacity = 500, not 500,000.

**Inconsistent costs across tabs** — All modules annualize from the same data period. If you upload different files to different tabs, results won't be comparable. Use the file mirroring feature (uploading in one tab auto-populates others).
