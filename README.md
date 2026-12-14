# Turning Rooftop Solar into Urban Heat-Adaptation Infrastructure at Near-Zero Generation Cost

Core modeling, surrogate training, exact siting optimization, policy-rule evaluation, and robustness analysis code accompanying the manuscript. Pre-assembled building inventories and weather inputs are treated as given; raw data-acquisition scripts are omitted.

## Repository Structure (6 Core Scripts)

```text
.
├── README.md
├── LICENSE
├── config.yaml
├── requirements.txt
└── src/
    ├── pv_roof_physics.py   # Coupled PV–cavity–roof heat transfer, pvlib shading, counterfactual split & 1D solver
    ├── ep_model.py          # EnergyPlus 24.2.0 two-zone residential building–PV model (pyenergyplus OSCM API)
    ├── train_surrogate.py   # Physics-constrained multi-task ResMLP (signed heads, 10-fold city CV, 5-seed ensemble)
    ├── optimize_siting.py   # Exact Dantzig–Wolfe / HiGHS LP siting optimizer & 337-division Pareto frontier
    ├── evaluate_rules.py    # Thermal-zone mechanism split, Lorenz concentration & zero-CAPEX siting rules
    └── run_robustness.py    # 6-level weighting ladder, 15+ stress tests, AC/heating co-benefits & 200-building EP check
```

## Setup

- **Python**: 3.10–3.12 (`pip install -r requirements.txt`)
- **EnergyPlus**: **24.2.0** (set `ENERGYPLUS_DIR=/path/to/EnergyPlus-24.2.0` for `ep_model.py` and the 200-building check in `run_robustness.py`)

## Expected Input Data Layout

Place pre-assembled datasets under `data/`:
- `data/raw/epw/*.epw` — TMYx (2009–2023) weather files
- `data/interim/epw_climate_table.parquet` — Station climate summary table
- `data/processed/m2_sims.parquet` — Precomputed EnergyPlus training matrix (for `train_surrogate.py`)
- `data/processed/m4_inventory/city_<adm2_code>.parquet` — Harmonized multi-storey residential inventory across 337 prefecture-level divisions (CMAB footprints/vintages + ASPECT 2020 7th Census population + Sentinel-2 albedo)

## Usage

```bash
# 1. Train physics-constrained surrogate ensemble (10-fold leave-city-out CV)
python src/train_surrogate.py

# 2. Run exact siting optimization across 337 prefecture-level divisions
python src/optimize_siting.py

# 3. Evaluate mechanism decomposition, Lorenz concentration & simple siting rules
python src/evaluate_rules.py

# 4. Run 6-level weighting ladder, 15+ stress tests & 200-building EnergyPlus verification
python src/run_robustness.py
```

## License

MIT License (see `LICENSE`).
