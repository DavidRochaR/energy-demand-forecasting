"""Unit tests for financial analysis module."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
from financial_analysis import ProjectFinancials

def test_npv_positive_for_viable_project():
    pf = ProjectFinancials(capacity_mw=10, capex_per_kw=1200, capacity_factor=0.18,
                           electricity_price_mwh=55, carbon_price=80,
                           grid_emission_factor=0.57, investment_tax_credit=0.30)
    assert pf.npv() > 0, "NPV should be positive for a viable project"

def test_irr_above_zero():
    pf = ProjectFinancials(capacity_mw=10, capex_per_kw=1200, capacity_factor=0.18,
                           electricity_price_mwh=55)
    irr = pf.irr()
    assert irr > 0, f"IRR should be positive, got {irr}"

def test_payback_finite():
    pf = ProjectFinancials(capacity_mw=10, capex_per_kw=1200, capacity_factor=0.18,
                           electricity_price_mwh=55)
    pb = pf.payback_period()
    assert pb < 25, f"Payback should be within project life, got {pb}"

def test_cash_flow_length():
    pf = ProjectFinancials(capacity_mw=10, capex_per_kw=1200, capacity_factor=0.18,
                           electricity_price_mwh=55, project_life=25)
    cf = pf.cash_flow()
    assert len(cf) == 26, f"Should have 26 rows (year 0-25), got {len(cf)}"

if __name__ == '__main__':
    test_npv_positive_for_viable_project()
    test_irr_above_zero()
    test_payback_finite()
    test_cash_flow_length()
    print('All tests passed!')
