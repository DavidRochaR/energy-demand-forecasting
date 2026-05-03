"""
Step 5: Risk & Sensitivity Analysis Module
============================================

Monte Carlo simulation on financial inputs, tornado diagrams,
scenario analysis, and breakeven calculations.

Mirrors RETScreen's Risk & Sensitivity Analysis step.

Author: David Rocha
"""

import pandas as pd
import numpy as np
from typing import Dict, Tuple, Optional
try:
    from .financial_analysis import ProjectFinancials
except ImportError:
    from financial_analysis import ProjectFinancials


class MonteCarloRisk:
    """
    Monte Carlo simulation for clean energy project risk assessment.

    Varies key input parameters simultaneously using triangular
    distributions and computes NPV/IRR distributions.
    """

    def __init__(self, base_params: dict, n_simulations: int = 10000,
                 seed: int = 42):
        """
        Parameters
        ----------
        base_params : dict
            Base case parameters for ProjectFinancials constructor.
        n_simulations : int
            Number of Monte Carlo iterations.
        seed : int
            Random seed for reproducibility.
        """
        self.base_params = base_params.copy()
        self.n_simulations = n_simulations
        self.seed = seed
        self.parameter_ranges = {}
        self.results = None

    def set_range(self, param: str, low: float, base: float, high: float) -> None:
        """
        Set triangular distribution range for a parameter.

        Parameters
        ----------
        param : str
            Parameter name (must match ProjectFinancials constructor arg).
        low : float
            Minimum (pessimistic) value.
        base : float
            Most likely (mode) value.
        high : float
            Maximum (optimistic) value.
        """
        self.parameter_ranges[param] = (low, base, high)

    def run(self) -> pd.DataFrame:
        """
        Execute Monte Carlo simulation.

        Returns
        -------
        pd.DataFrame with sampled parameters, NPV, IRR for each iteration.
        """
        np.random.seed(self.seed)
        n = self.n_simulations
        results = []

        for i in range(n):
            params = self.base_params.copy()

            # Sample from triangular distributions
            sampled = {}
            for param, (low, mode, high) in self.parameter_ranges.items():
                val = np.random.triangular(low, mode, high)
                params[param] = val
                sampled[param] = val

            # Run financial model
            try:
                pf = ProjectFinancials(**params)
                npv = pf.npv()
                irr = pf.irr()
                payback = pf.payback_period()
            except Exception:
                npv, irr, payback = np.nan, np.nan, np.nan

            row = {"simulation": i + 1, "npv": npv, "irr": irr, "payback": payback}
            row.update(sampled)
            results.append(row)

        self.results = pd.DataFrame(results)
        return self.results

    def statistics(self) -> dict:
        """Compute P10, P50, P90 and summary statistics."""
        if self.results is None:
            raise ValueError("Run simulation first")

        npv = self.results["npv"].dropna()
        irr = self.results["irr"].dropna()

        return {
            "npv_p10": np.percentile(npv, 10),
            "npv_p50": np.percentile(npv, 50),
            "npv_p90": np.percentile(npv, 90),
            "npv_mean": npv.mean(),
            "npv_std": npv.std(),
            "irr_p10": np.percentile(irr, 10),
            "irr_p50": np.percentile(irr, 50),
            "irr_p90": np.percentile(irr, 90),
            "irr_mean": irr.mean(),
            "prob_npv_positive": (npv > 0).mean(),
            "prob_irr_above_wacc": (irr > self.base_params.get("discount_rate", 0.08)).mean(),
            "n_simulations": len(npv),
        }

    def sensitivity_ranking(self) -> pd.DataFrame:
        """
        Rank parameters by their influence on NPV using
        Spearman rank correlation.
        """
        if self.results is None:
            raise ValueError("Run simulation first")

        params = list(self.parameter_ranges.keys())
        correlations = []
        for param in params:
            corr = self.results[param].corr(self.results["npv"], method="spearman")
            correlations.append({
                "parameter": param,
                "spearman_correlation": corr,
                "abs_correlation": abs(corr),
                "direction": "positive" if corr > 0 else "negative",
            })

        return pd.DataFrame(correlations).sort_values("abs_correlation", ascending=False)


class ScenarioAnalysis:
    """Compare base, optimistic, and pessimistic project scenarios."""

    def __init__(self, base_params: dict):
        self.base_params = base_params.copy()
        self.scenarios = {"base": base_params.copy()}

    def add_scenario(self, name: str, overrides: dict) -> None:
        """
        Add a named scenario with parameter overrides.

        Parameters
        ----------
        name : str
            Scenario name (e.g., 'optimistic', 'pessimistic').
        overrides : dict
            Parameters to override from base case.
        """
        params = self.base_params.copy()
        params.update(overrides)
        self.scenarios[name] = params

    def compare(self) -> pd.DataFrame:
        """Run all scenarios and compare results."""
        results = []
        for name, params in self.scenarios.items():
            pf = ProjectFinancials(**params)
            s = pf.summary()
            s["scenario"] = name
            results.append(s)

        return pd.DataFrame(results).set_index("scenario")


class BreakevenAnalysis:
    """Find breakeven values for key project parameters."""

    def __init__(self, base_params: dict):
        self.base_params = base_params.copy()

    def find_breakeven(self, param: str, low: float, high: float,
                       target_npv: float = 0, tolerance: float = 100,
                       max_iter: int = 50) -> float:
        """
        Find the parameter value where NPV equals target.

        Uses bisection method.

        Parameters
        ----------
        param : str
            Parameter to vary.
        low, high : float
            Search bounds.
        target_npv : float
            Target NPV (default 0 = breakeven).

        Returns
        -------
        float : Breakeven parameter value.
        """
        for _ in range(max_iter):
            mid = (low + high) / 2
            params = self.base_params.copy()
            params[param] = mid
            pf = ProjectFinancials(**params)
            npv = pf.npv()

            if abs(npv - target_npv) < tolerance:
                return mid
            elif npv > target_npv:
                # Need to make the parameter less favourable
                if param in ["capacity_factor", "electricity_price_mwh"]:
                    high = mid  # Lower values reduce NPV
                else:
                    low = mid  # Higher costs reduce NPV
            else:
                if param in ["capacity_factor", "electricity_price_mwh"]:
                    low = mid
                else:
                    high = mid

        return mid

    def breakeven_report(self) -> dict:
        """Find breakeven values for common parameters."""
        return {
            "breakeven_capex_per_kw": self.find_breakeven(
                "capex_per_kw", 500, 5000),
            "breakeven_capacity_factor": self.find_breakeven(
                "capacity_factor", 0.05, 0.60),
            "breakeven_electricity_price": self.find_breakeven(
                "electricity_price_mwh", 10, 200),
        }


if __name__ == "__main__":
    base = {
        "capacity_mw": 10, "capex_per_kw": 1200, "capacity_factor": 0.18,
        "electricity_price_mwh": 55, "discount_rate": 0.08,
        "debt_ratio": 0.70, "interest_rate": 0.05,
        "carbon_price": 80, "grid_emission_factor": 0.57,
    }

    # Monte Carlo
    mc = MonteCarloRisk(base, n_simulations=5000)
    mc.set_range("capex_per_kw", 900, 1200, 1600)
    mc.set_range("capacity_factor", 0.14, 0.18, 0.24)
    mc.set_range("electricity_price_mwh", 40, 55, 75)
    mc.set_range("discount_rate", 0.06, 0.08, 0.12)

    mc.run()
    print("=== Monte Carlo Results ===")
    for k, v in mc.statistics().items():
        print(f"  {k}: {v}")

    print("\n=== Sensitivity Ranking ===")
    print(mc.sensitivity_ranking().to_string(index=False))
