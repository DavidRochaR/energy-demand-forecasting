"""
Step 2: Cost Analysis Module
=============================

Levelized Cost of Energy (LCOE) calculation, capital and O&M cost
modelling, technology comparison, and learning curve projections.

Mirrors RETScreen's Cost Analysis step.

Author: David Rocha
"""

import pandas as pd
import numpy as np
from typing import Optional


class LCOECalculator:
    """
    Levelized Cost of Energy (LCOE) calculator.

    LCOE = (Sum of discounted costs) / (Sum of discounted energy)
         = [CAPEX + Sum(O&M_t / (1+r)^t)] / [Sum(E_t / (1+r)^t)]
    """

    # Default cost benchmarks by technology (2024 USD, IRENA/IEA)
    TECHNOLOGY_DEFAULTS = {
        "solar_pv": {
            "capex_per_kw": 1100, "fixed_om_per_kw_yr": 15,
            "variable_om_per_mwh": 0, "capacity_factor": 0.18,
            "project_life": 25, "degradation": 0.005,
            "description": "Utility-scale solar PV (fixed-tilt)",
        },
        "wind_onshore": {
            "capex_per_kw": 1400, "fixed_om_per_kw_yr": 35,
            "variable_om_per_mwh": 0, "capacity_factor": 0.33,
            "project_life": 25, "degradation": 0.002,
            "description": "Onshore wind (2-4 MW turbines)",
        },
        "wind_offshore": {
            "capex_per_kw": 3500, "fixed_om_per_kw_yr": 80,
            "variable_om_per_mwh": 0, "capacity_factor": 0.42,
            "project_life": 25, "degradation": 0.002,
            "description": "Offshore wind",
        },
        "geothermal": {
            "capex_per_kw": 4500, "fixed_om_per_kw_yr": 100,
            "variable_om_per_mwh": 0, "capacity_factor": 0.90,
            "project_life": 30, "degradation": 0.01,
            "description": "Geothermal flash/binary plant",
        },
        "biomass": {
            "capex_per_kw": 3000, "fixed_om_per_kw_yr": 90,
            "variable_om_per_mwh": 5, "capacity_factor": 0.80,
            "project_life": 25, "degradation": 0.0,
            "description": "Biomass (wood pellets/residue)",
        },
    }

    def __init__(self, technology: str = None, capacity_mw: float = 10,
                 capex_per_kw: float = None, fixed_om_per_kw_yr: float = None,
                 variable_om_per_mwh: float = None, capacity_factor: float = None,
                 project_life: int = None, degradation: float = None,
                 discount_rate: float = 0.08):
        """
        Parameters
        ----------
        technology : str, optional
            Pre-set technology for default values.
        capacity_mw : float
            Plant capacity in MW.
        capex_per_kw : float
            Capital expenditure per kW installed (USD).
        discount_rate : float
            Weighted average cost of capital (WACC).
        """
        defaults = {}
        if technology and technology in self.TECHNOLOGY_DEFAULTS:
            defaults = self.TECHNOLOGY_DEFAULTS[technology].copy()

        self.technology = technology or "custom"
        self.capacity_mw = capacity_mw
        self.capacity_kw = capacity_mw * 1000
        self.capex_per_kw = capex_per_kw or defaults.get("capex_per_kw", 1500)
        self.fixed_om_per_kw_yr = fixed_om_per_kw_yr or defaults.get("fixed_om_per_kw_yr", 25)
        self.variable_om_per_mwh = variable_om_per_mwh or defaults.get("variable_om_per_mwh", 0)
        self.capacity_factor = capacity_factor or defaults.get("capacity_factor", 0.20)
        self.project_life = project_life or defaults.get("project_life", 25)
        self.degradation = degradation or defaults.get("degradation", 0.005)
        self.discount_rate = discount_rate

    @property
    def total_capex(self) -> float:
        """Total capital expenditure (USD)."""
        return self.capex_per_kw * self.capacity_kw

    def annual_energy(self, year: int = 1) -> float:
        """Annual energy production in MWh (with degradation)."""
        base = self.capacity_mw * self.capacity_factor * 8760
        return base * (1 - self.degradation) ** (year - 1)

    def annual_om_cost(self, year: int = 1) -> float:
        """Annual O&M cost (fixed + variable) in USD."""
        fixed = self.fixed_om_per_kw_yr * self.capacity_kw
        variable = self.variable_om_per_mwh * self.annual_energy(year)
        return fixed + variable

    def calculate(self) -> float:
        """
        Calculate LCOE in USD/MWh.

        LCOE = NPV(costs) / NPV(energy)
        """
        r = self.discount_rate
        npv_costs = self.total_capex
        npv_energy = 0

        for t in range(1, self.project_life + 1):
            discount = (1 + r) ** t
            npv_costs += self.annual_om_cost(t) / discount
            npv_energy += self.annual_energy(t) / discount

        return npv_costs / npv_energy if npv_energy > 0 else float("inf")

    def cost_breakdown(self) -> pd.DataFrame:
        """Year-by-year cost and energy breakdown."""
        r = self.discount_rate
        rows = []
        for t in range(0, self.project_life + 1):
            discount = (1 + r) ** t if t > 0 else 1
            if t == 0:
                rows.append({
                    "year": 0, "capex": self.total_capex, "om_cost": 0,
                    "total_cost": self.total_capex, "energy_mwh": 0,
                    "discounted_cost": self.total_capex, "discounted_energy": 0,
                })
            else:
                om = self.annual_om_cost(t)
                energy = self.annual_energy(t)
                rows.append({
                    "year": t, "capex": 0, "om_cost": om,
                    "total_cost": om, "energy_mwh": energy,
                    "discounted_cost": om / discount,
                    "discounted_energy": energy / discount,
                })

        return pd.DataFrame(rows)

    def summary(self) -> dict:
        """Complete LCOE analysis summary."""
        breakdown = self.cost_breakdown()
        return {
            "technology": self.technology,
            "capacity_mw": self.capacity_mw,
            "capacity_factor": self.capacity_factor,
            "lcoe_usd_mwh": self.calculate(),
            "total_capex_usd": self.total_capex,
            "capex_per_kw_usd": self.capex_per_kw,
            "annual_om_year1_usd": self.annual_om_cost(1),
            "annual_energy_year1_mwh": self.annual_energy(1),
            "lifetime_energy_mwh": breakdown["energy_mwh"].sum(),
            "lifetime_cost_usd": breakdown["total_cost"].sum(),
            "discount_rate": self.discount_rate,
            "project_life_years": self.project_life,
        }


class TechnologyComparison:
    """Compare LCOE across multiple technologies."""

    @staticmethod
    def compare(technologies: list = None, capacity_mw: float = 10,
                discount_rate: float = 0.08) -> pd.DataFrame:
        """
        Compare LCOE for multiple technologies.

        Parameters
        ----------
        technologies : list, optional
            List of technology keys. Defaults to all available.
        capacity_mw : float
            Plant capacity for comparison.
        discount_rate : float
            Common discount rate for comparison.

        Returns
        -------
        pd.DataFrame sorted by LCOE.
        """
        if technologies is None:
            technologies = list(LCOECalculator.TECHNOLOGY_DEFAULTS.keys())

        results = []
        for tech in technologies:
            calc = LCOECalculator(
                technology=tech, capacity_mw=capacity_mw,
                discount_rate=discount_rate
            )
            s = calc.summary()
            results.append(s)

        df = pd.DataFrame(results).sort_values("lcoe_usd_mwh")
        return df

    @staticmethod
    def lcoe_sensitivity(technology: str, param: str,
                         values: list, capacity_mw: float = 10) -> pd.DataFrame:
        """
        Compute LCOE for varying values of a single parameter.

        Parameters
        ----------
        technology : str
            Base technology.
        param : str
            Parameter to vary: 'capex_per_kw', 'capacity_factor',
            'discount_rate', 'project_life'.
        values : list
            Values to test.

        Returns
        -------
        pd.DataFrame with param values and resulting LCOEs.
        """
        results = []
        for v in values:
            kwargs = {"technology": technology, "capacity_mw": capacity_mw}
            kwargs[param] = v
            calc = LCOECalculator(**kwargs)
            results.append({param: v, "lcoe_usd_mwh": calc.calculate()})

        return pd.DataFrame(results)


if __name__ == "__main__":
    # Compare all technologies
    print("=== Technology LCOE Comparison (10 MW, 8% WACC) ===")
    comparison = TechnologyComparison.compare()
    print(comparison[["technology", "lcoe_usd_mwh", "capacity_factor",
                       "total_capex_usd"]].to_string(index=False))

    # Single technology summary
    print("\n=== Solar PV Detailed Summary ===")
    solar = LCOECalculator("solar_pv", capacity_mw=10)
    for k, v in solar.summary().items():
        print(f"  {k}: {v}")
