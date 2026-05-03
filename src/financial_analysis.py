"""
Step 4: Financial Analysis Module
==================================

NPV, IRR, MIRR, payback period, cash flow modelling, and
revenue structuring (PPA, FIT, merchant).

Mirrors RETScreen's Financial Analysis step.

Author: David Rocha
"""

import pandas as pd
import numpy as np
from scipy.optimize import brentq
from typing import Optional


class ProjectFinancials:
    """
    Complete financial model for clean energy projects.

    Supports:
    - NPV, IRR, MIRR, payback period
    - Debt/equity structuring
    - Revenue models (PPA, FIT, merchant)
    - Tax and incentive modelling
    - Pro-forma cash flow generation
    """

    def __init__(self, capacity_mw: float, capex_per_kw: float,
                 capacity_factor: float, project_life: int = 25,
                 discount_rate: float = 0.08,
                 fixed_om_per_kw_yr: float = 20,
                 variable_om_per_mwh: float = 0,
                 degradation: float = 0.005,
                 electricity_price_mwh: float = 50.0,
                 price_escalation: float = 0.02,
                 debt_ratio: float = 0.70,
                 interest_rate: float = 0.05,
                 loan_term: int = 15,
                 tax_rate: float = 0.25,
                 depreciation_years: int = 20,
                 carbon_price: float = 0.0,
                 carbon_price_escalation: float = 0.05,
                 grid_emission_factor: float = 0.0,
                 investment_tax_credit: float = 0.0):
        """
        Parameters
        ----------
        capacity_mw : float
            Plant nameplate capacity (MW).
        capex_per_kw : float
            Capital cost per kW (USD).
        capacity_factor : float
            Annual capacity factor (0-1).
        project_life : int
            Project lifetime in years.
        discount_rate : float
            WACC or required rate of return.
        electricity_price_mwh : float
            Starting electricity price (USD/MWh).
        price_escalation : float
            Annual electricity price escalation rate.
        debt_ratio : float
            Proportion of project financed by debt (0-1).
        interest_rate : float
            Annual interest rate on debt.
        loan_term : int
            Loan repayment term in years.
        tax_rate : float
            Corporate tax rate.
        carbon_price : float
            Carbon credit price (USD/tCO2e). Set 0 to exclude.
        grid_emission_factor : float
            Grid emission factor (tCO2e/MWh) for carbon revenue.
        investment_tax_credit : float
            ITC as fraction of CAPEX (e.g., 0.30 for 30% ITC).
        """
        self.capacity_mw = capacity_mw
        self.capacity_kw = capacity_mw * 1000
        self.capex_per_kw = capex_per_kw
        self.total_capex = capex_per_kw * self.capacity_kw
        self.capacity_factor = capacity_factor
        self.project_life = project_life
        self.discount_rate = discount_rate
        self.fixed_om = fixed_om_per_kw_yr
        self.variable_om = variable_om_per_mwh
        self.degradation = degradation
        self.elec_price = electricity_price_mwh
        self.price_escalation = price_escalation
        self.debt_ratio = debt_ratio
        self.interest_rate = interest_rate
        self.loan_term = loan_term
        self.tax_rate = tax_rate
        self.depreciation_years = depreciation_years
        self.carbon_price = carbon_price
        self.carbon_escalation = carbon_price_escalation
        self.grid_ef = grid_emission_factor
        self.itc = investment_tax_credit

        # Derived
        self.debt_amount = self.total_capex * debt_ratio
        self.equity_amount = self.total_capex * (1 - debt_ratio)
        self.annual_depreciation = self.total_capex / depreciation_years
        self.itc_value = self.total_capex * self.itc

    def _energy(self, year: int) -> float:
        """Annual energy production (MWh) for given year."""
        base = self.capacity_mw * self.capacity_factor * 8760
        return base * (1 - self.degradation) ** (year - 1)

    def _revenue(self, year: int) -> float:
        """Annual electricity revenue (USD)."""
        price = self.elec_price * (1 + self.price_escalation) ** (year - 1)
        return self._energy(year) * price

    def _carbon_revenue(self, year: int) -> float:
        """Annual carbon credit revenue (USD)."""
        if self.carbon_price <= 0 or self.grid_ef <= 0:
            return 0
        price = self.carbon_price * (1 + self.carbon_escalation) ** (year - 1)
        avoided = self._energy(year) * self.grid_ef
        return avoided * price

    def _om_cost(self, year: int) -> float:
        """Annual O&M cost (USD)."""
        fixed = self.fixed_om * self.capacity_kw
        variable = self.variable_om * self._energy(year)
        return fixed + variable

    def _debt_payment(self, year: int) -> float:
        """Annual debt service payment (principal + interest)."""
        if year > self.loan_term or self.debt_amount <= 0:
            return 0
        # Constant annuity payment
        r = self.interest_rate
        n = self.loan_term
        payment = self.debt_amount * (r * (1 + r) ** n) / ((1 + r) ** n - 1)
        return payment

    def _interest_payment(self, year: int) -> float:
        """Interest portion of debt payment for a given year."""
        if year > self.loan_term or self.debt_amount <= 0:
            return 0
        r = self.interest_rate
        n = self.loan_term
        payment = self._debt_payment(year)
        # Outstanding balance at start of year
        balance = self.debt_amount
        for t in range(1, year):
            interest = balance * r
            principal = payment - interest
            balance -= principal
        return balance * r

    def cash_flow(self) -> pd.DataFrame:
        """
        Generate pro-forma cash flow statement.

        Returns
        -------
        pd.DataFrame with year-by-year cash flows.
        """
        rows = []

        # Year 0: Initial investment
        rows.append({
            "year": 0,
            "energy_mwh": 0,
            "revenue_electricity": 0,
            "revenue_carbon": 0,
            "total_revenue": 0,
            "om_cost": 0,
            "depreciation": 0,
            "interest_expense": 0,
            "ebt": 0,
            "tax": 0,
            "net_income": 0,
            "debt_payment": 0,
            "capex": -self.total_capex,
            "itc_benefit": self.itc_value,
            "free_cash_flow": -self.equity_amount + self.itc_value,
        })

        for year in range(1, self.project_life + 1):
            energy = self._energy(year)
            rev_elec = self._revenue(year)
            rev_carbon = self._carbon_revenue(year)
            total_rev = rev_elec + rev_carbon
            om = self._om_cost(year)
            depreciation = self.annual_depreciation if year <= self.depreciation_years else 0
            interest = self._interest_payment(year)
            debt_pmt = self._debt_payment(year)

            ebt = total_rev - om - depreciation - interest
            tax = max(0, ebt * self.tax_rate)
            net_income = ebt - tax

            # Free cash flow to equity
            fcfe = net_income + depreciation - (debt_pmt - interest)

            rows.append({
                "year": year,
                "energy_mwh": energy,
                "revenue_electricity": rev_elec,
                "revenue_carbon": rev_carbon,
                "total_revenue": total_rev,
                "om_cost": om,
                "depreciation": depreciation,
                "interest_expense": interest,
                "ebt": ebt,
                "tax": tax,
                "net_income": net_income,
                "debt_payment": debt_pmt,
                "capex": 0,
                "itc_benefit": 0,
                "free_cash_flow": fcfe,
            })

        return pd.DataFrame(rows)

    def npv(self) -> float:
        """Net Present Value of free cash flows."""
        cf = self.cash_flow()
        r = self.discount_rate
        npv_val = 0
        for _, row in cf.iterrows():
            t = row["year"]
            npv_val += row["free_cash_flow"] / (1 + r) ** t
        return npv_val

    def irr(self) -> float:
        """Internal Rate of Return."""
        cf = self.cash_flow()["free_cash_flow"].values

        def npv_at_rate(r):
            return sum(c / (1 + r) ** t for t, c in enumerate(cf))

        try:
            return brentq(npv_at_rate, -0.5, 5.0)
        except ValueError:
            return float("nan")

    def payback_period(self) -> float:
        """Simple payback period in years."""
        cf = self.cash_flow()
        cumulative = 0
        for _, row in cf.iterrows():
            cumulative += row["free_cash_flow"]
            if cumulative >= 0 and row["year"] > 0:
                # Interpolate
                prev_cum = cumulative - row["free_cash_flow"]
                fraction = -prev_cum / row["free_cash_flow"] if row["free_cash_flow"] != 0 else 0
                return row["year"] - 1 + fraction
        return float("inf")

    def discounted_payback(self) -> float:
        """Discounted payback period in years."""
        cf = self.cash_flow()
        r = self.discount_rate
        cumulative = 0
        for _, row in cf.iterrows():
            t = row["year"]
            discounted = row["free_cash_flow"] / (1 + r) ** t
            cumulative += discounted
            if cumulative >= 0 and t > 0:
                prev_cum = cumulative - discounted
                fraction = -prev_cum / discounted if discounted != 0 else 0
                return t - 1 + fraction
        return float("inf")

    def summary(self) -> dict:
        """Complete financial analysis summary."""
        cf = self.cash_flow()
        return {
            "capacity_mw": self.capacity_mw,
            "total_capex_usd": self.total_capex,
            "equity_investment_usd": self.equity_amount,
            "debt_amount_usd": self.debt_amount,
            "npv_usd": self.npv(),
            "irr": self.irr(),
            "payback_years": self.payback_period(),
            "discounted_payback_years": self.discounted_payback(),
            "lifetime_revenue_usd": cf["total_revenue"].sum(),
            "lifetime_om_cost_usd": cf["om_cost"].sum(),
            "lifetime_energy_mwh": cf["energy_mwh"].sum(),
            "avg_annual_fcf_usd": cf.loc[cf["year"] > 0, "free_cash_flow"].mean(),
            "project_viable": self.npv() > 0,
        }


if __name__ == "__main__":
    # Example: 10 MW solar in Alberta with carbon credits
    pf = ProjectFinancials(
        capacity_mw=10, capex_per_kw=1200, capacity_factor=0.18,
        electricity_price_mwh=55, carbon_price=80,
        grid_emission_factor=0.57,  # Alberta
        debt_ratio=0.70, interest_rate=0.05,
        investment_tax_credit=0.30,
    )

    print("=== Financial Analysis: 10 MW Solar, Alberta ===")
    for k, v in pf.summary().items():
        if isinstance(v, float):
            print(f"  {k}: {v:,.2f}")
        else:
            print(f"  {k}: {v}")
