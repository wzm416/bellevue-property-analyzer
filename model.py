"""
Financial model for the Bellevue rental property sale optimization.
Covers Section 121 exclusion, depreciation recapture, capital gains tax,
cash flow analysis, NPV comparison, and opportunity cost.
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


@dataclass
class PropertyParams:
    purchase_price: float = 1_575_000
    purchase_year: float = 2023.0
    move_in_year: float = 2023.0
    move_out_year: float = 2025.5       # mid-2025
    rental_start_year: float = 2025.5
    down_payment: float = 450_000
    mortgage_balance: float = 1_125_000
    mortgage_rate: float = 0.056
    mortgage_term_years: int = 30
    monthly_mortgage_and_tax: float = 7_715
    monthly_rent: float = 5_000
    monthly_mgmt_maintenance: float = 350
    annual_principal_paydown: float = 15_600
    sqft: int = 2408
    land_value_pct: float = 0.65
    selling_cost_pct: float = 0.06
    annual_rent_growth: float = 0.03
    annual_expense_growth: float = 0.02
    household_income: float = 1_000_000
    filing_status: str = "married_jointly"
    current_year: float = 2026.25       # ~March 2026


@dataclass
class TaxParams:
    section_121_exclusion_mfj: float = 500_000
    section_121_exclusion_single: float = 250_000
    federal_ltcg_rate: float = 0.20
    niit_rate: float = 0.038
    niit_threshold_mfj: float = 250_000
    depreciation_recapture_rate: float = 0.25
    depreciation_life_years: float = 27.5

    # WA REET graduated brackets (state portion)
    reet_brackets: list = field(default_factory=lambda: [
        (525_000, 0.0110),
        (1_525_000, 0.0128),
        (3_025_000, 0.0275),
        (float("inf"), 0.03),
    ])
    reet_local_rate: float = 0.005


def calc_section_121_deadline(
    move_in: float, move_out: float, required_months: int = 24
) -> float:
    """
    The latest sale date at which the seller still qualifies for the
    Section 121 exclusion (2-out-of-5-year use test).
    """
    residence_months = (move_out - move_in) * 12
    if residence_months < required_months:
        return move_out  # never qualifies after moving out
    surplus_months = residence_months - required_months
    deadline = move_out + surplus_months / 12 + 5.0 - residence_months / 12
    # Simplified: deadline = move_in + 5 + (residence_months - 24)/12
    # More precisely: at sale date S, lookback is [S-5, S].
    # Overlap = min(move_out, S) - max(move_in, S-5)
    # Need overlap >= 24 months.  When S-5 > move_in:
    #   overlap = move_out - (S - 5) >= 2  =>  S <= move_out + 3
    return move_out + (residence_months - required_months) / 12 + (60 - residence_months) / 12


def qualifies_for_121(sale_year: float, params: PropertyParams) -> bool:
    """Check whether the Section 121 exclusion applies at a given sale date."""
    lookback_start = sale_year - 5.0
    overlap_start = max(params.move_in_year, lookback_start)
    overlap_end = min(params.move_out_year, sale_year)
    residence_in_window = max(0, (overlap_end - overlap_start) * 12)
    return residence_in_window >= 24


def calc_annual_depreciation(params: PropertyParams) -> float:
    building_value = params.purchase_price * (1 - params.land_value_pct)
    return building_value / 27.5


def calc_cumulative_depreciation(sale_year: float, params: PropertyParams) -> float:
    annual = calc_annual_depreciation(params)
    rental_years = max(0, sale_year - params.rental_start_year)
    return annual * rental_years


def calc_reet(sale_price: float, tax: TaxParams = TaxParams()) -> float:
    """Washington Real Estate Excise Tax (graduated state + flat local)."""
    state_tax = 0.0
    remaining = sale_price
    prev_cap = 0
    for cap, rate in tax.reet_brackets:
        bracket_amount = min(remaining, cap - prev_cap)
        if bracket_amount <= 0:
            break
        state_tax += bracket_amount * rate
        remaining -= bracket_amount
        prev_cap = cap

    local_tax = sale_price * tax.reet_local_rate
    return state_tax + local_tax


def calc_sale_taxes(
    sale_price: float,
    sale_year: float,
    params: PropertyParams = PropertyParams(),
    tax: TaxParams = TaxParams(),
) -> Dict[str, float]:
    """
    Full tax calculation for a property sale at a given year and price.
    Returns a dict with every component.
    """
    selling_costs = sale_price * params.selling_cost_pct
    adjusted_basis = params.purchase_price - calc_cumulative_depreciation(sale_year, params)
    total_gain = sale_price - adjusted_basis - selling_costs
    total_gain = max(0, total_gain)

    depreciation = calc_cumulative_depreciation(sale_year, params)
    appreciation_gain = max(0, total_gain - depreciation)

    has_121 = qualifies_for_121(sale_year, params)
    exclusion_limit = tax.section_121_exclusion_mfj if params.filing_status == "married_jointly" else tax.section_121_exclusion_single

    if has_121:
        excluded_gain = min(appreciation_gain, exclusion_limit)
        taxable_appreciation = appreciation_gain - excluded_gain
    else:
        excluded_gain = 0
        taxable_appreciation = appreciation_gain

    # Depreciation recapture at 25%
    depreciation_tax = depreciation * tax.depreciation_recapture_rate

    # Federal LTCG + NIIT on taxable appreciation
    federal_cg_tax = taxable_appreciation * tax.federal_ltcg_rate
    niit_tax = taxable_appreciation * tax.niit_rate  # income well above threshold

    reet = calc_reet(sale_price, tax)

    total_tax = depreciation_tax + federal_cg_tax + niit_tax + reet

    net_proceeds = sale_price - selling_costs - total_tax
    mortgage_remaining = estimate_mortgage_balance(sale_year, params)
    cash_after_mortgage = net_proceeds - mortgage_remaining

    return {
        "sale_price": sale_price,
        "sale_year": sale_year,
        "selling_costs": selling_costs,
        "total_gain": total_gain,
        "depreciation": depreciation,
        "appreciation_gain": appreciation_gain,
        "section_121_applies": has_121,
        "excluded_gain": excluded_gain,
        "taxable_appreciation": taxable_appreciation,
        "depreciation_tax": depreciation_tax,
        "federal_cg_tax": federal_cg_tax,
        "niit_tax": niit_tax,
        "reet": reet,
        "total_tax": total_tax,
        "net_proceeds": net_proceeds,
        "mortgage_remaining": mortgage_remaining,
        "cash_after_mortgage": cash_after_mortgage,
    }


def estimate_mortgage_balance(sale_year: float, params: PropertyParams) -> float:
    """Approximate remaining mortgage balance at sale date."""
    years_held = sale_year - params.purchase_year
    # Principal paydown accelerates slightly each year; use linear approx
    paydown_acceleration = 1.02
    cumulative_paydown = 0
    for y in range(int(years_held)):
        cumulative_paydown += params.annual_principal_paydown * (paydown_acceleration ** y)
    frac = years_held - int(years_held)
    cumulative_paydown += frac * params.annual_principal_paydown * (paydown_acceleration ** int(years_held))
    return max(0, params.mortgage_balance - cumulative_paydown)


def calc_annual_cashflow(
    year: float,
    params: PropertyParams = PropertyParams(),
) -> Dict[str, float]:
    """Annual cash flow from holding the rental property."""
    years_since_rental = max(0, year - params.rental_start_year)
    rent_growth = (1 + params.annual_rent_growth) ** years_since_rental
    expense_growth = (1 + params.annual_expense_growth) ** years_since_rental

    annual_rent = params.monthly_rent * 12 * rent_growth
    annual_mgmt = params.monthly_mgmt_maintenance * 12 * expense_growth
    annual_mortgage_tax = params.monthly_mortgage_and_tax * 12

    net_cashflow = annual_rent - annual_mgmt - annual_mortgage_tax
    depreciation = calc_annual_depreciation(params)

    # Tax benefit from rental deductions (at marginal rate)
    # Deductible: depreciation, mortgage interest, property tax, management
    # Approximate mortgage interest as (mortgage_and_tax * 12 - annual_principal_paydown - estimated_prop_tax)
    estimated_prop_tax = 12_000 * expense_growth  # ~$1k/month baseline
    mortgage_interest = annual_mortgage_tax - params.annual_principal_paydown - estimated_prop_tax
    total_deductions = depreciation + max(0, mortgage_interest) + estimated_prop_tax + annual_mgmt
    # Rental loss deduction is limited for high-income taxpayers (>$150k MAGI, phased out)
    # At $1M income, passive loss deduction is fully phased out.
    # However, suspended losses can be used when property is sold.
    tax_benefit = 0  # phased out at this income level

    return {
        "year": year,
        "annual_rent": annual_rent,
        "annual_expenses": annual_mgmt + annual_mortgage_tax,
        "net_cashflow": net_cashflow,
        "depreciation": depreciation,
        "tax_benefit": tax_benefit,
        "principal_paydown": params.annual_principal_paydown,
        "total_deductions": total_deductions,
    }


def calc_cumulative_cashflow(
    from_year: float,
    to_year: float,
    params: PropertyParams = PropertyParams(),
) -> Dict[str, float]:
    """Cumulative cash flow over a holding period."""
    total_outflow = 0
    total_rent = 0
    total_paydown = 0

    for yr in np.arange(from_year, to_year, 0.5):
        cf = calc_annual_cashflow(yr, params)
        weight = 0.5  # half-year increments
        total_outflow += cf["net_cashflow"] * weight
        total_rent += cf["annual_rent"] * weight
        total_paydown += cf["principal_paydown"] * weight

    return {
        "cumulative_net_cashflow": total_outflow,
        "cumulative_rent": total_rent,
        "cumulative_principal_paydown": total_paydown,
    }


def calc_npv_of_selling(
    sale_year: float,
    sale_price: float,
    discount_rate: float = 0.07,
    params: PropertyParams = PropertyParams(),
) -> float:
    """
    NPV of selling at a given year, accounting for:
    - Net sale proceeds (after tax)
    - Cumulative holding costs from now until sale
    - Discounted back to present
    """
    current = params.current_year
    years_to_sale = sale_year - current

    sale_result = calc_sale_taxes(sale_price, sale_year, params)
    cash_at_sale = sale_result["cash_after_mortgage"]

    cum_cf = calc_cumulative_cashflow(current, sale_year, params)
    cumulative_outflow = cum_cf["cumulative_net_cashflow"]

    # Total value at sale date = cash from sale + cumulative cash flow during holding
    total_value_at_sale = cash_at_sale + cumulative_outflow

    discount_factor = (1 + discount_rate) ** years_to_sale
    npv = total_value_at_sale / discount_factor

    return npv


def calc_sell_now_and_invest(
    current_value: float,
    future_year: float,
    market_return: float = 0.07,
    params: PropertyParams = PropertyParams(),
) -> float:
    """
    Alternative scenario: sell now, invest the proceeds at market return.
    Returns the future value of invested proceeds at `future_year`.
    """
    sale_result = calc_sale_taxes(current_value, params.current_year, params)
    cash_now = sale_result["cash_after_mortgage"]

    years = future_year - params.current_year
    future_value = cash_now * (1 + market_return) ** years
    return future_value


def build_comparison_table(
    property_values: Dict[float, float],
    discount_rate: float = 0.07,
    params: PropertyParams = PropertyParams(),
) -> pd.DataFrame:
    """
    Build a year-by-year comparison of selling vs holding.
    property_values: {year: estimated_sale_price}
    """
    rows = []
    current_value = property_values.get(params.current_year, list(property_values.values())[0])

    for year, price in sorted(property_values.items()):
        if year < params.current_year:
            continue

        npv_sell = calc_npv_of_selling(year, price, discount_rate, params)

        # Alternative: sell now, invest at market rate until this year
        sell_now_fv = calc_sell_now_and_invest(
            current_value, year, discount_rate, params
        )
        sell_now_npv = sell_now_fv / (1 + discount_rate) ** (year - params.current_year)

        sale_detail = calc_sale_taxes(price, year, params)
        has_121 = sale_detail["section_121_applies"]

        cum_cf = calc_cumulative_cashflow(params.current_year, year, params)

        rows.append({
            "year": year,
            "est_sale_price": price,
            "section_121": has_121,
            "total_tax": sale_detail["total_tax"],
            "net_proceeds": sale_detail["net_proceeds"],
            "cash_after_mortgage": sale_detail["cash_after_mortgage"],
            "cum_holding_cost": cum_cf["cumulative_net_cashflow"],
            "cum_principal_paydown": cum_cf["cumulative_principal_paydown"],
            "npv_sell_at_year": npv_sell,
            "npv_sell_now_invest": sell_now_npv,
            "npv_advantage_hold": npv_sell - sell_now_npv,
        })

    return pd.DataFrame(rows)


def find_optimal_sale_year(
    comparison_df: pd.DataFrame,
) -> Dict[str, any]:
    """Identify the optimal sale year from comparison table."""
    best_row = comparison_df.loc[comparison_df["npv_sell_at_year"].idxmax()]

    deadline_rows = comparison_df[comparison_df["section_121"]]
    best_with_121 = None
    if not deadline_rows.empty:
        best_121_row = deadline_rows.loc[deadline_rows["npv_sell_at_year"].idxmax()]
        best_with_121 = best_121_row["year"]

    return {
        "optimal_year": best_row["year"],
        "optimal_npv": best_row["npv_sell_at_year"],
        "optimal_net_proceeds": best_row["cash_after_mortgage"],
        "best_with_121_year": best_with_121,
        "section_121_deadline": calc_section_121_deadline(
            PropertyParams().move_in_year, PropertyParams().move_out_year
        ),
    }


def run_monte_carlo_optimization(
    simulated_values: np.ndarray,
    projection_years: np.ndarray,
    discount_rate: float = 0.07,
    params: PropertyParams = PropertyParams(),
) -> np.ndarray:
    """
    For each Monte Carlo simulation, find the optimal sale year.
    Returns array of optimal years (one per simulation).
    """
    n_sims = simulated_values.shape[0]
    optimal_years = np.zeros(n_sims)

    for i in range(n_sims):
        best_npv = -np.inf
        best_year = projection_years[0]
        for j, year in enumerate(projection_years):
            price = simulated_values[i, j]
            npv = calc_npv_of_selling(year, price, discount_rate, params)
            if npv > best_npv:
                best_npv = npv
                best_year = year
        optimal_years[i] = best_year

    return optimal_years
