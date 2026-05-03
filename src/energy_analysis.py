"""
Step 1: Energy Analysis Module
===============================

Demand forecasting using SARIMAX, seasonal decomposition, and
capacity factor estimation for clean energy projects.

Mirrors RETScreen's Energy Analysis step — quantifying energy
production or savings using time-series models and climate data.

Author: David Rocha
"""

import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.stattools import adfuller
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error
from typing import Optional, Tuple
import warnings

warnings.filterwarnings("ignore")


class DemandForecaster:
    """Time-series demand forecasting using SARIMAX."""

    def __init__(self, filepath: str, date_col: str = "date",
                 demand_col: str = "demand_mw"):
        """
        Parameters
        ----------
        filepath : str
            Path to CSV with datetime and demand columns.
        date_col : str
            Name of the date column.
        demand_col : str
            Name of the demand column (MW or MWh).
        """
        self.data = pd.read_csv(filepath, parse_dates=[date_col])
        self.data = self.data.rename(columns={date_col: "date", demand_col: "demand_mw"})
        self.data = self.data.set_index("date").sort_index()
        self.model = None
        self.fitted = None
        self.forecast_result = None

    def stationarity_test(self) -> dict:
        """Augmented Dickey-Fuller test for stationarity."""
        result = adfuller(self.data["demand_mw"].dropna(), autolag="AIC")
        return {
            "adf_statistic": result[0],
            "p_value": result[1],
            "lags_used": result[2],
            "observations": result[3],
            "is_stationary": result[1] < 0.05,
            "critical_values": result[4],
        }

    def decompose(self, period: int = 365, model: str = "additive") -> dict:
        """
        Seasonal decomposition of demand time series.

        Parameters
        ----------
        period : int
            Seasonal period (365 for daily, 24 for hourly, 12 for monthly).
        model : str
            'additive' or 'multiplicative'.

        Returns
        -------
        dict with trend, seasonal, and residual components.
        """
        series = self.data["demand_mw"].dropna()
        decomposition = seasonal_decompose(series, model=model, period=period)
        return {
            "trend": decomposition.trend,
            "seasonal": decomposition.seasonal,
            "residual": decomposition.resid,
            "observed": decomposition.observed,
        }

    def fit_sarimax(self, order: Tuple = (1, 1, 1),
                    seasonal_order: Tuple = (1, 1, 1, 12),
                    horizon: int = 30,
                    train_ratio: float = 0.8) -> pd.DataFrame:
        """
        Fit SARIMAX model and produce forecast.

        Parameters
        ----------
        order : tuple
            (p, d, q) for ARIMA component.
        seasonal_order : tuple
            (P, D, Q, s) for seasonal component.
        horizon : int
            Number of periods to forecast beyond training set.
        train_ratio : float
            Proportion of data used for training.

        Returns
        -------
        pd.DataFrame with forecast, confidence intervals, and actuals.
        """
        series = self.data["demand_mw"].dropna()
        n_train = int(len(series) * train_ratio)
        train = series.iloc[:n_train]
        test = series.iloc[n_train:]

        # Fit model
        self.model = SARIMAX(
            train, order=order, seasonal_order=seasonal_order,
            enforce_stationarity=False, enforce_invertibility=False
        )
        self.fitted = self.model.fit(disp=False, maxiter=200)

        # Forecast
        n_forecast = len(test) + horizon
        forecast = self.fitted.get_forecast(steps=n_forecast)
        forecast_df = pd.DataFrame({
            "forecast_mw": forecast.predicted_mean,
            "lower_ci": forecast.conf_int().iloc[:, 0],
            "upper_ci": forecast.conf_int().iloc[:, 1],
        })

        # Align actuals for comparison
        if len(test) > 0:
            test_aligned = test.reindex(forecast_df.index[:len(test)])
            forecast_df["actual_mw"] = test_aligned

        self.forecast_result = forecast_df
        return forecast_df

    def evaluate(self) -> dict:
        """Evaluate forecast accuracy on test set."""
        if self.forecast_result is None:
            raise ValueError("Run fit_sarimax() first")

        df = self.forecast_result.dropna(subset=["actual_mw"])
        if len(df) == 0:
            return {"status": "No test data to evaluate"}

        actual = df["actual_mw"]
        predicted = df["forecast_mw"]

        return {
            "mae_mw": mean_absolute_error(actual, predicted),
            "mape": mean_absolute_percentage_error(actual, predicted),
            "rmse_mw": np.sqrt(np.mean((actual - predicted) ** 2)),
            "n_test_points": len(df),
            "model_aic": self.fitted.aic if self.fitted else None,
            "model_bic": self.fitted.bic if self.fitted else None,
        }

    def model_summary(self) -> str:
        """Return SARIMAX model summary."""
        if self.fitted is None:
            return "Model not fitted yet"
        return str(self.fitted.summary())


class CapacityFactor:
    """Estimate capacity factors for renewable energy technologies."""

    # Canadian average capacity factors by technology (source: CER, NRCan)
    REFERENCE_CF = {
        "solar_pv": {"low": 0.11, "mid": 0.16, "high": 0.22, "unit": "AC"},
        "wind_onshore": {"low": 0.25, "mid": 0.33, "high": 0.42, "unit": "AC"},
        "wind_offshore": {"low": 0.35, "mid": 0.42, "high": 0.50, "unit": "AC"},
        "geothermal": {"low": 0.80, "mid": 0.90, "high": 0.95, "unit": "AC"},
        "biomass": {"low": 0.70, "mid": 0.80, "high": 0.88, "unit": "AC"},
        "hydro_run_river": {"low": 0.30, "mid": 0.45, "high": 0.60, "unit": "AC"},
        "hydro_reservoir": {"low": 0.40, "mid": 0.55, "high": 0.70, "unit": "AC"},
        "nuclear": {"low": 0.85, "mid": 0.90, "high": 0.93, "unit": "AC"},
    }

    @classmethod
    def get_reference(cls, technology: str) -> dict:
        """Get reference capacity factors for a technology."""
        if technology not in cls.REFERENCE_CF:
            raise ValueError(f"Unknown technology: {technology}. "
                             f"Available: {list(cls.REFERENCE_CF.keys())}")
        return cls.REFERENCE_CF[technology]

    @staticmethod
    def annual_energy_production(capacity_mw: float, capacity_factor: float,
                                 hours_per_year: int = 8760) -> float:
        """
        Calculate Annual Energy Production (AEP).

        AEP = Capacity (MW) * CF * Hours/Year

        Returns
        -------
        float : Annual energy production in MWh.
        """
        return capacity_mw * capacity_factor * hours_per_year

    @staticmethod
    def solar_cf_from_irradiance(ghi_kwh_m2_day: float,
                                  system_efficiency: float = 0.80,
                                  peak_sun_hours: float = None) -> float:
        """
        Estimate solar PV capacity factor from Global Horizontal Irradiance.

        Parameters
        ----------
        ghi_kwh_m2_day : float
            Average daily GHI in kWh/m²/day (e.g., 3.5 for Ontario).
        system_efficiency : float
            Overall system derate factor (default 0.80 accounts for
            inverter, wiring, soiling, temperature, mismatch losses).

        Returns
        -------
        float : Estimated capacity factor (0-1).
        """
        if peak_sun_hours is None:
            peak_sun_hours = ghi_kwh_m2_day  # PSH ≈ GHI for flat plate

        return (peak_sun_hours * system_efficiency) / 24

    @staticmethod
    def wind_cf_from_speed(avg_wind_speed_ms: float,
                           rated_speed_ms: float = 12.0,
                           cut_in_ms: float = 3.5,
                           cut_out_ms: float = 25.0) -> float:
        """
        Simplified capacity factor estimate from average wind speed
        using a Rayleigh distribution approximation.

        Parameters
        ----------
        avg_wind_speed_ms : float
            Annual average wind speed at hub height (m/s).
        rated_speed_ms : float
            Turbine rated wind speed.

        Returns
        -------
        float : Estimated capacity factor (0-1).
        """
        if avg_wind_speed_ms < cut_in_ms:
            return 0.0

        # Rayleigh-based approximation
        k = 2  # Rayleigh shape parameter
        c = avg_wind_speed_ms * 2 / np.sqrt(np.pi)  # Scale parameter

        # Simplified CF using cubic relationship
        cf = 1 - np.exp(-np.pi / 4 * (avg_wind_speed_ms / rated_speed_ms) ** 2)
        cf *= 0.85  # Availability and losses

        return min(cf, 0.55)  # Cap at realistic maximum


class EnergyYield:
    """Combine capacity factor and project specs for energy yield estimation."""

    def __init__(self, technology: str, capacity_mw: float,
                 capacity_factor: float = None,
                 degradation_rate: float = 0.005):
        """
        Parameters
        ----------
        technology : str
            Technology type (solar_pv, wind_onshore, etc.)
        capacity_mw : float
            Nameplate capacity in MW.
        capacity_factor : float, optional
            Override capacity factor. If None, uses mid reference.
        degradation_rate : float
            Annual degradation rate (default 0.5% for solar PV).
        """
        self.technology = technology
        self.capacity_mw = capacity_mw
        self.degradation_rate = degradation_rate

        if capacity_factor is not None:
            self.capacity_factor = capacity_factor
        else:
            ref = CapacityFactor.get_reference(technology)
            self.capacity_factor = ref["mid"]

    def annual_production(self, year: int = 1) -> float:
        """Energy production in MWh for a given year (with degradation)."""
        base = CapacityFactor.annual_energy_production(
            self.capacity_mw, self.capacity_factor
        )
        return base * (1 - self.degradation_rate) ** (year - 1)

    def lifetime_production(self, project_life: int = 25) -> pd.DataFrame:
        """Project lifetime energy production schedule."""
        years = list(range(1, project_life + 1))
        production = [self.annual_production(y) for y in years]
        cumulative = np.cumsum(production)

        return pd.DataFrame({
            "year": years,
            "annual_mwh": production,
            "cumulative_mwh": cumulative,
            "degradation_factor": [(1 - self.degradation_rate) ** (y - 1) for y in years],
        })

    def summary(self) -> dict:
        """Project energy yield summary."""
        lt = self.lifetime_production()
        return {
            "technology": self.technology,
            "capacity_mw": self.capacity_mw,
            "capacity_factor": self.capacity_factor,
            "year_1_mwh": lt["annual_mwh"].iloc[0],
            "year_25_mwh": lt["annual_mwh"].iloc[-1] if len(lt) >= 25 else lt["annual_mwh"].iloc[-1],
            "lifetime_mwh": lt["cumulative_mwh"].iloc[-1],
            "degradation_rate": self.degradation_rate,
        }


if __name__ == "__main__":
    # Example: Solar PV in Ontario
    ey = EnergyYield("solar_pv", capacity_mw=10, capacity_factor=0.18)
    print("=== Energy Yield Summary ===")
    for k, v in ey.summary().items():
        print(f"  {k}: {v}")

    print("\nLifetime Production (first 5 years):")
    print(ey.lifetime_production(25).head().to_string(index=False))
