# 📈 Energy Demand Forecasting & Clean Energy Project Analysis

> An open-source Python toolkit for energy demand forecasting, renewable energy feasibility analysis, and clean energy project economics — inspired by Natural Resources Canada's RETScreen methodology.

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Made with Jupyter](https://img.shields.io/badge/Made%20with-Jupyter-orange.svg)](https://jupyter.org/)

---

## Overview

This toolkit implements a **five-step clean energy project analysis framework**, mirroring the methodology used by RETScreen — the world's leading clean energy management software developed by the Government of Canada. It provides Python-based tools for energy professionals, project managers, and data scientists to evaluate renewable energy projects from initial feasibility through financial close.

**Built from real-world experience:** This project draws on 10+ years of renewable energy project management (geothermal, solar, wind), including feasibility studies, cost estimation (Class 4–5), financial modelling for international funding (€9.6M secured), and energy forecasting with SARIMAX models.

## The Five-Step Analysis

| Step | Module | Description |
|------|--------|-------------|
| **1. Energy Analysis** | `energy_analysis.py` | Demand forecasting (SARIMAX, Prophet), supply modelling, capacity factor estimation, climate-adjusted energy yield |
| **2. Cost Analysis** | `cost_analysis.py` | LCOE calculation, capital/O&M cost modelling, learning curves, technology cost comparison |
| **3. Emission Analysis** | `emission_analysis.py` | Baseline vs. project GHG emissions, avoided CO₂e, emission factors by grid region, carbon credit valuation |
| **4. Financial Analysis** | `financial_analysis.py` | NPV, IRR, payback period, cash flow modelling, debt/equity structuring, incentive modelling (tax credits, FIT, PPA) |
| **5. Risk & Sensitivity** | `sensitivity_analysis.py` | Monte Carlo simulation on financial inputs, tornado diagrams, scenario analysis (best/worst/base), breakeven analysis |

## Key Features

- **Time-series forecasting** with SARIMAX and seasonal decomposition for energy demand prediction
- **LCOE calculator** supporting solar PV, wind, geothermal, and biomass technologies
- **GHG emission reduction** estimation using IPCC and Environment Canada emission factors
- **Full financial model** with NPV, IRR, MIRR, payback, and levelized cost metrics
- **Monte Carlo risk analysis** with 10,000+ simulations and sensitivity ranking
- **Interactive visualizations** with Plotly and Matplotlib
- **Ontario/Canada-focused** with IESO demand data and Canadian carbon pricing integration

## Results

### Energy Demand Forecasting
- SARIMAX model achieved **MAPE < 5%** on Ontario (IESO) hourly demand test data
- Seasonal decomposition identifies heating/cooling demand drivers
- 7-day and 30-day ahead forecasts with confidence intervals

### Financial Feasibility
- Automated LCOE comparison across 4 renewable technologies
- NPV/IRR sensitivity to capacity factor, discount rate, and capital cost
- Monte Carlo identifies **capital cost** and **capacity factor** as top risk drivers

### Emission Reduction
- Quantified avoided emissions for a 10 MW solar project: **~12,000 tCO₂e/year**
- Carbon credit revenue modelling under Canada's federal carbon pricing ($80–$170/tCO₂e trajectory)

## How to Run

```bash
# Clone the repository
git clone https://github.com/DavidRochaR/energy-demand-forecasting.git
cd energy-demand-forecasting

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Run the notebooks (follow the 5-step sequence)
jupyter notebook notebooks/
```

### Quick Start
```python
from src.energy_analysis import DemandForecaster
from src.cost_analysis import LCOECalculator
from src.financial_analysis import ProjectFinancials

# Step 1: Forecast energy demand
forecaster = DemandForecaster("data/ontario_demand_sample.csv")
forecast = forecaster.fit_sarimax(horizon=30)

# Step 2: Calculate LCOE for a solar project
lcoe = LCOECalculator(
    technology="solar_pv",
    capacity_mw=10,
    capex_per_kw=1200,
    capacity_factor=0.18
)
print(f"LCOE: ${lcoe.calculate():.2f}/MWh")

# Step 4: Run financial analysis
financials = ProjectFinancials(lcoe, project_life=25, discount_rate=0.08)
print(f"NPV: ${financials.npv():,.0f} | IRR: {financials.irr():.1%}")
```

## Project Structure

```
energy-demand-forecasting/
├── README.md
├── requirements.txt
├── .gitignore
├── LICENSE
├── notebooks/
│   ├── 01_energy_analysis.ipynb
│   ├── 02_cost_analysis.ipynb
│   ├── 03_emission_analysis.ipynb
│   ├── 04_financial_analysis.ipynb
│   └── 05_risk_sensitivity_analysis.ipynb
├── src/
│   ├── __init__.py
│   ├── energy_analysis.py
│   ├── cost_analysis.py
│   ├── emission_analysis.py
│   ├── financial_analysis.py
│   └── sensitivity_analysis.py
├── data/
│   ├── ontario_demand_sample.csv
│   ├── emission_factors.csv
│   ├── technology_costs.csv
│   └── README.md
├── images/
├── docs/
│   └── methodology.md
├── templates/
│   └── project_template.json
└── tests/
    └── test_financial_analysis.py
```

## Notebooks

| # | Notebook | Description |
|---|----------|-------------|
| 01 | [Energy Analysis](notebooks/01_energy_analysis.ipynb) | Demand forecasting with SARIMAX, seasonal decomposition, capacity factor estimation |
| 02 | [Cost Analysis](notebooks/02_cost_analysis.ipynb) | LCOE calculation, technology comparison, learning curve modelling |
| 03 | [Emission Analysis](notebooks/03_emission_analysis.ipynb) | Baseline GHG, avoided emissions, carbon credit valuation |
| 04 | [Financial Analysis](notebooks/04_financial_analysis.ipynb) | NPV, IRR, payback, cash flow modelling, PPA/FIT scenarios |
| 05 | [Risk & Sensitivity](notebooks/05_risk_sensitivity_analysis.ipynb) | Monte Carlo simulation, tornado diagrams, scenario analysis |

## Tech Stack

`Python` `Pandas` `NumPy` `SciPy` `Statsmodels` `Scikit-learn`
`Plotly` `Matplotlib` `Seaborn` `Jupyter`

## Methodology

This toolkit follows the **RETScreen five-step analysis framework** adapted for Python:

1. **Energy Analysis** — Quantify energy production/savings using time-series models and climate data
2. **Cost Analysis** — Estimate project costs using LCOE methodology (IEA/IRENA benchmarks)
3. **Emission Analysis** — Calculate GHG reductions using GHG Protocol and IPCC emission factors
4. **Financial Analysis** — Evaluate project viability using standard corporate finance metrics
5. **Risk & Sensitivity** — Quantify uncertainty through Monte Carlo simulation and scenario analysis

For detailed methodology, see [docs/methodology.md](docs/methodology.md).

## Data Sources

All data is **synthetic or derived from public sources**. No proprietary data is included.

- [IESO Ontario — Power Data](http://www.ieso.ca/power-data)
- [IRENA — Renewable Power Generation Costs](https://www.irena.org/costs)
- [Environment Canada — National Inventory Report](https://www.canada.ca/en/environment-climate-change/services/climate-change/greenhouse-gas-emissions.html)
- [Canada Carbon Pricing Trajectory](https://www.canada.ca/en/environment-climate-change/services/climate-change/pricing-pollution-how-it-will-work.html)

## Next Steps

- [ ] Add wind energy yield model (Weibull distribution)
- [ ] Integrate real-time IESO API for live demand data
- [ ] Build Streamlit dashboard for interactive project screening
- [ ] Add battery storage economics module
- [ ] Expand to include geothermal LCOE with reservoir decline curves
- [ ] Add PDF report generation (RETScreen-style output)

## Author

**David Rocha** — Geological Engineer & Renewable Energy PM | Big Data & AI
📍 Ontario, Canada
🔗 [LinkedIn](https://www.linkedin.com/in/davidrochar/) | [GitHub](https://github.com/DavidRochaR)

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
