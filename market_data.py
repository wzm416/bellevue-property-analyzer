"""
Market data and projection engine for Somerset, Bellevue WA real estate.
Incorporates historical data, scenario analysis, and Monte Carlo simulation.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# ---------------------------------------------------------------------------
# Historical / researched data points (sourced March 2026)
# ---------------------------------------------------------------------------

SOMERSET_HISTORICAL = {
    "median_price_march_2025": 2_041_775,
    "yoy_growth_4bed_2024_2025": 0.129,
    "yoy_growth_overall_2024_2025": 0.084,
    "price_per_sqft_2025": 710,
    "inventory_months_2025": 0.33,
}

BELLEVUE_BROADER = {
    "median_sale_price_2025": 1_545_000,
    "yoy_change_2025": -0.074,
    "forecast_growth_2026": (0.02, 0.04),
    "current_zhvi": 1_457_346,
}

BELLEVUE_ANNUAL_APPRECIATION_ESTIMATES = {
    2018: 0.06,
    2019: 0.02,
    2020: 0.05,
    2021: 0.22,
    2022: 0.08,
    2023: -0.06,
    2024: 0.03,
    2025: 0.084,
}

MORTGAGE_RATE_FORECAST = {
    2026: 6.2,
    2027: 5.9,
    2028: 5.7,
    2029: 5.5,
    2030: 5.5,
}

ECONOMIC_FACTORS = {
    "amazon_bellevue_workers": 25_000,
    "openai_sqft": 223_000,
    "xai_sqft": 25_000,
    "microsoft_ai_capex_b": 37.5,
    "wa_housing_deficit_by_2044": 1_100_000,
    "tech_salary_premium_pct": 0.50,
}

DATA_SOURCES = [
    ("Somerset Market Report", "Rocket Homes, March 2025"),
    ("Bellevue Forecast", "Houzeo / Zillow, 2026"),
    ("Tax Rates", "IRS 2026 brackets, WA DOR"),
    ("Mortgage Rates", "Fannie Mae / MBA / Bankrate forecasts"),
    ("Tech Economy", "BrinkPM, Nucamp, Perkins & Associates, 2026"),
    ("REET", "King County / WA DOR, 2026"),
]


@dataclass
class ScenarioParams:
    name: str
    annual_appreciation: float
    volatility: float
    description: str


SCENARIOS: Dict[str, ScenarioParams] = {
    "bull": ScenarioParams(
        name="Bull",
        annual_appreciation=0.06,
        volatility=0.04,
        description="Strong tech demand, rates drop below 6%, tight inventory persists",
    ),
    "base": ScenarioParams(
        name="Base",
        annual_appreciation=0.035,
        volatility=0.06,
        description="Moderate growth, rates ~6%, balanced market",
    ),
    "bear": ScenarioParams(
        name="Bear",
        annual_appreciation=0.005,
        volatility=0.08,
        description="Economic slowdown, tech layoffs, rates stay elevated",
    ),
}


def project_property_value(
    current_value: float,
    base_year: float,
    target_years: np.ndarray,
    appreciation_rate: float,
) -> np.ndarray:
    """Deterministic property value projection."""
    years_out = target_years - base_year
    return current_value * (1 + appreciation_rate) ** years_out


def estimate_current_value(
    purchase_price: float,
    purchase_year: float,
    current_year: float = 2026.0,
    sqft: int = 2408,
) -> float:
    """Estimate current property value using Somerset price-per-sqft data."""
    ppsf_estimate = SOMERSET_HISTORICAL["price_per_sqft_2025"] * sqft
    growth_based = purchase_price * (
        1 + SOMERSET_HISTORICAL["yoy_growth_4bed_2024_2025"]
    ) ** (current_year - 2024)
    return (ppsf_estimate + growth_based) / 2


def run_monte_carlo(
    current_value: float,
    base_year: float,
    projection_years: np.ndarray,
    mean_appreciation: float = 0.035,
    volatility: float = 0.06,
    n_simulations: int = 10_000,
    seed: int = 42,
) -> np.ndarray:
    """
    Monte Carlo simulation of future property values.
    Returns array of shape (n_simulations, len(projection_years)).
    Each row is one simulated price path.
    """
    rng = np.random.default_rng(seed)
    n_years = len(projection_years)
    annual_returns = rng.normal(mean_appreciation, volatility, (n_simulations, n_years))

    # Rate environment adjustment: lower rates → slightly higher appreciation
    rate_adjustment = np.zeros(n_years)
    for i, yr in enumerate(projection_years):
        yr_int = int(yr)
        if yr_int in MORTGAGE_RATE_FORECAST:
            rate_diff = 6.5 - MORTGAGE_RATE_FORECAST[yr_int]
            rate_adjustment[i] = rate_diff * 0.005
        elif yr_int > 2030:
            rate_adjustment[i] = 0.005

    annual_returns += rate_adjustment

    cumulative = np.cumprod(1 + annual_returns, axis=1)
    return current_value * cumulative


def get_percentiles(
    simulations: np.ndarray,
    percentiles: List[int] = [10, 25, 50, 75, 90],
) -> Dict[int, np.ndarray]:
    """Extract percentile paths from Monte Carlo results."""
    return {p: np.percentile(simulations, p, axis=0) for p in percentiles}


def get_scenario_projections(
    current_value: float,
    base_year: float = 2026.0,
    end_year: float = 2036.0,
) -> pd.DataFrame:
    """Build a DataFrame with all three scenario projections."""
    years = np.arange(base_year, end_year + 0.5, 0.5)
    rows = []
    for key, params in SCENARIOS.items():
        values = project_property_value(
            current_value, base_year, years, params.annual_appreciation
        )
        for yr, val in zip(years, values):
            rows.append(
                {
                    "year": yr,
                    "scenario": params.name,
                    "value": val,
                    "description": params.description,
                }
            )
    return pd.DataFrame(rows)


def get_monte_carlo_summary(
    current_value: float,
    base_year: float = 2026.0,
    end_year: float = 2036.0,
    mean_appreciation: float = 0.035,
    volatility: float = 0.06,
    n_simulations: int = 10_000,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Run Monte Carlo and return percentile summary + raw simulations."""
    years = np.arange(base_year + 0.5, end_year + 0.5, 0.5)
    sims = run_monte_carlo(
        current_value, base_year, years, mean_appreciation, volatility, n_simulations
    )
    pcts = get_percentiles(sims)

    rows = []
    for p, path in pcts.items():
        for yr, val in zip(years, path):
            rows.append({"year": yr, "percentile": f"P{p}", "value": val})
    return pd.DataFrame(rows), sims
