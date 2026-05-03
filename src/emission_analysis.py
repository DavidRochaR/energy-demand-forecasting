"""
Step 3: Emission Analysis Module
=================================

Baseline vs. project GHG emissions, avoided CO2e calculations,
emission factors by grid region, and carbon credit valuation.

Mirrors RETScreen's Emission Analysis step.

Author: David Rocha
"""

import pandas as pd
import numpy as np
from typing import Optional


class EmissionFactors:
    """Grid emission factors by Canadian province and international grids."""

    # Grid emission intensity (tCO2e/MWh) — Source: Environment Canada NIR 2024
    GRID_FACTORS = {
        "ontario": {"factor": 0.028, "source": "ECCC NIR 2024", "notes": "Mostly nuclear + hydro"},
        "alberta": {"factor": 0.570, "source": "ECCC NIR 2024", "notes": "Coal/gas heavy"},
        "saskatchewan": {"factor": 0.650, "source": "ECCC NIR 2024", "notes": "Coal dominant"},
        "british_columbia": {"factor": 0.011, "source": "ECCC NIR 2024", "notes": "Hydro dominant"},
        "quebec": {"factor": 0.002, "source": "ECCC NIR 2024", "notes": "97% hydro"},
        "manitoba": {"factor": 0.003, "source": "ECCC NIR 2024", "notes": "Hydro dominant"},
        "nova_scotia": {"factor": 0.690, "source": "ECCC NIR 2024", "notes": "Coal heavy"},
        "new_brunswick": {"factor": 0.290, "source": "ECCC NIR 2024", "notes": "Mixed"},
        "canada_average": {"factor": 0.110, "source": "ECCC NIR 2024", "notes": "National average"},
        "usa_average": {"factor": 0.390, "source": "EPA eGRID 2023", "notes": "National average"},
        "mexico_sen": {"factor": 0.435, "source": "SENER/CRE 2023", "notes": "SEN average"},
    }

    # Fuel emission factors (tCO2e/unit) — Source: IPCC 2006 Guidelines
    FUEL_FACTORS = {
        "natural_gas": {"factor": 0.0561, "unit": "GJ", "co2_per_m3": 0.00188},
        "diesel": {"factor": 0.0741, "unit": "GJ", "co2_per_litre": 0.00268},
        "gasoline": {"factor": 0.0693, "unit": "GJ", "co2_per_litre": 0.00231},
        "coal_bituminous": {"factor": 0.0946, "unit": "GJ"},
        "propane": {"factor": 0.0631, "unit": "GJ", "co2_per_litre": 0.00154},
        "fuel_oil": {"factor": 0.0774, "unit": "GJ"},
    }

    @classmethod
    def get_grid_factor(cls, region: str) -> float:
        """Get grid emission factor in tCO2e/MWh."""
        region = region.lower().replace(" ", "_")
        if region not in cls.GRID_FACTORS:
            raise ValueError(f"Unknown region: {region}. Available: {list(cls.GRID_FACTORS.keys())}")
        return cls.GRID_FACTORS[region]["factor"]

    @classmethod
    def list_regions(cls) -> pd.DataFrame:
        """List all available grid emission factors."""
        rows = []
        for region, data in cls.GRID_FACTORS.items():
            rows.append({"region": region, "factor_tco2e_mwh": data["factor"],
                          "source": data["source"], "notes": data["notes"]})
        return pd.DataFrame(rows).sort_values("factor_tco2e_mwh", ascending=False)


class EmissionAnalysis:
    """Calculate avoided GHG emissions from clean energy projects."""

    def __init__(self, annual_energy_mwh: float, region: str = "ontario",
                 grid_factor: float = None):
        """
        Parameters
        ----------
        annual_energy_mwh : float
            Annual clean energy production in MWh.
        region : str
            Grid region for baseline emission factor.
        grid_factor : float, optional
            Override grid emission factor (tCO2e/MWh).
        """
        self.annual_energy_mwh = annual_energy_mwh
        self.region = region
        self.grid_factor = grid_factor or EmissionFactors.get_grid_factor(region)

    def annual_avoided_emissions(self) -> float:
        """Annual avoided emissions in tCO2e."""
        return self.annual_energy_mwh * self.grid_factor

    def lifetime_avoided_emissions(self, project_life: int = 25,
                                    degradation: float = 0.005) -> pd.DataFrame:
        """
        Project lifetime avoided emissions with degradation.

        Returns
        -------
        pd.DataFrame with annual and cumulative avoided emissions.
        """
        rows = []
        cumulative = 0
        for year in range(1, project_life + 1):
            energy = self.annual_energy_mwh * (1 - degradation) ** (year - 1)
            avoided = energy * self.grid_factor
            cumulative += avoided
            rows.append({
                "year": year,
                "energy_mwh": energy,
                "avoided_tco2e": avoided,
                "cumulative_tco2e": cumulative,
            })
        return pd.DataFrame(rows)

    def carbon_credit_value(self, carbon_price_per_tonne: float = 80.0,
                             project_life: int = 25,
                             price_escalation: float = 0.05) -> pd.DataFrame:
        """
        Estimate carbon credit revenue under carbon pricing.

        Parameters
        ----------
        carbon_price_per_tonne : float
            Starting carbon price (CAD/tCO2e). Canada's 2024: $80.
        price_escalation : float
            Annual price increase rate (Canada targets $170 by 2030).

        Returns
        -------
        pd.DataFrame with annual carbon credit revenue.
        """
        emissions = self.lifetime_avoided_emissions(project_life)
        revenues = []
        for _, row in emissions.iterrows():
            year = row["year"]
            price = carbon_price_per_tonne * (1 + price_escalation) ** (year - 1)
            revenue = row["avoided_tco2e"] * price
            revenues.append({
                "year": year,
                "carbon_price_cad": price,
                "avoided_tco2e": row["avoided_tco2e"],
                "carbon_revenue_cad": revenue,
            })
        return pd.DataFrame(revenues)

    def summary(self, project_life: int = 25) -> dict:
        """Emission analysis summary."""
        lt = self.lifetime_avoided_emissions(project_life)
        cc = self.carbon_credit_value(project_life=project_life)
        return {
            "region": self.region,
            "grid_factor_tco2e_mwh": self.grid_factor,
            "annual_avoided_tco2e": self.annual_avoided_emissions(),
            "lifetime_avoided_tco2e": lt["cumulative_tco2e"].iloc[-1],
            "equivalent_cars_removed": self.annual_avoided_emissions() / 4.6,
            "lifetime_carbon_revenue_cad": cc["carbon_revenue_cad"].sum(),
            "project_life_years": project_life,
        }


class ScopeEmissions:
    """Calculate Scope 1, 2, and 3 emissions for facilities."""

    def __init__(self):
        self.scope1 = []
        self.scope2 = []
        self.scope3 = []

    def add_scope1(self, fuel_type: str, quantity: float,
                   unit: str = "GJ", description: str = "") -> None:
        """Add a Scope 1 (direct) emission source."""
        factor_data = EmissionFactors.FUEL_FACTORS.get(fuel_type)
        if factor_data is None:
            raise ValueError(f"Unknown fuel: {fuel_type}")

        emissions = quantity * factor_data["factor"]
        self.scope1.append({
            "source": description or fuel_type,
            "fuel_type": fuel_type,
            "quantity": quantity,
            "unit": unit,
            "emission_factor": factor_data["factor"],
            "emissions_tco2e": emissions,
        })

    def add_scope2(self, electricity_mwh: float, region: str = "ontario",
                   description: str = "") -> None:
        """Add a Scope 2 (indirect — electricity) emission source."""
        factor = EmissionFactors.get_grid_factor(region)
        emissions = electricity_mwh * factor
        self.scope2.append({
            "source": description or f"Electricity ({region})",
            "electricity_mwh": electricity_mwh,
            "region": region,
            "emission_factor": factor,
            "emissions_tco2e": emissions,
        })

    def total(self) -> dict:
        """Calculate total emissions by scope."""
        s1 = sum(item["emissions_tco2e"] for item in self.scope1)
        s2 = sum(item["emissions_tco2e"] for item in self.scope2)
        s3 = sum(item.get("emissions_tco2e", 0) for item in self.scope3)
        return {
            "scope_1_tco2e": s1,
            "scope_2_tco2e": s2,
            "scope_3_tco2e": s3,
            "total_tco2e": s1 + s2 + s3,
        }


if __name__ == "__main__":
    # Example: 10 MW solar in Alberta
    ea = EmissionAnalysis(annual_energy_mwh=15768, region="alberta")
    print("=== Emission Analysis: 10 MW Solar in Alberta ===")
    for k, v in ea.summary().items():
        print(f"  {k}: {v}")

    print("\n=== Grid Emission Factors (Canada) ===")
    print(EmissionFactors.list_regions().to_string(index=False))
