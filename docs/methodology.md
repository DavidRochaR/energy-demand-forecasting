# Methodology

## Five-Step Clean Energy Project Analysis

This toolkit implements the RETScreen methodology adapted for Python:

### Step 1: Energy Analysis
Demand forecasting using SARIMAX (Seasonal ARIMA with eXogenous variables).
Capacity factor estimation for solar, wind, geothermal, biomass, and hydro.
Annual Energy Production (AEP) = Capacity x CF x 8760 hours/year.

### Step 2: Cost Analysis
Levelized Cost of Energy: LCOE = NPV(costs) / NPV(energy).
Includes CAPEX, fixed O&M, variable O&M, and degradation over project life.

### Step 3: Emission Analysis
Avoided emissions = Clean energy produced x Grid emission factor.
Carbon credit revenue modelled under Canada's federal carbon pricing trajectory.

### Step 4: Financial Analysis
NPV, IRR, MIRR, simple and discounted payback period.
Pro-forma cash flow with debt/equity structuring and tax modelling.

### Step 5: Risk & Sensitivity Analysis
Monte Carlo simulation (10,000 iterations) with triangular distributions.
Spearman rank correlation for sensitivity ranking.
Scenario analysis (base/optimistic/pessimistic) and breakeven calculations.

## References
- RETScreen Expert (Natural Resources Canada)
- IRENA Renewable Power Generation Costs 2023
- IPCC Guidelines for National Greenhouse Gas Inventories (2006)
- Environment Canada National Inventory Report
