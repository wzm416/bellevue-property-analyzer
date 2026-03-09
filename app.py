"""
Interactive Dash dashboard for Bellevue rental property sale optimization.
Run with: python app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dash import Dash, dcc, html, Input, Output, State, callback
from market_data import (
    SCENARIOS,
    SOMERSET_HISTORICAL,
    BELLEVUE_BROADER,
    MORTGAGE_RATE_FORECAST,
    ECONOMIC_FACTORS,
    DATA_SOURCES,
    estimate_current_value,
    get_scenario_projections,
    get_monte_carlo_summary,
    project_property_value,
)
from model import (
    PropertyParams,
    TaxParams,
    calc_section_121_deadline,
    qualifies_for_121,
    calc_sale_taxes,
    calc_annual_cashflow,
    calc_cumulative_cashflow,
    calc_npv_of_selling,
    calc_sell_now_and_invest,
    build_comparison_table,
    find_optimal_sale_year,
    run_monte_carlo_optimization,
    calc_annual_depreciation,
    calc_cumulative_depreciation,
)

# ── Defaults ────────────────────────────────────────────────────────────────

DEFAULT_PARAMS = PropertyParams()
CURRENT_ESTIMATE = estimate_current_value(
    DEFAULT_PARAMS.purchase_price, DEFAULT_PARAMS.purchase_year
)
SEC121_DEADLINE = calc_section_121_deadline(
    DEFAULT_PARAMS.move_in_year, DEFAULT_PARAMS.move_out_year
)
PROJECTION_HALF_YEARS = np.arange(2026.5, 2036.5, 0.5)
PROJECTION_FULL_YEARS = np.arange(2026.5, 2036.5, 1.0)

COLORS = {
    "primary": "#1a73e8",
    "bull": "#0d9488",
    "base": "#1a73e8",
    "bear": "#dc2626",
    "deadline": "#f59e0b",
    "tax_121": "#22c55e",
    "tax_no121": "#ef4444",
    "bg": "#f8fafc",
    "card": "#ffffff",
    "text": "#1e293b",
    "muted": "#64748b",
    "accent": "#6366f1",
}

# ── App Setup ───────────────────────────────────────────────────────────────

app = Dash(
    __name__,
    title="Bellevue Property Sale Optimizer",
    suppress_callback_exceptions=True,
)
server = app.server

# ── Layout Helpers ──────────────────────────────────────────────────────────


def fmt_currency(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"${val / 1_000_000:,.2f}M"
    return f"${val:,.0f}"


def fmt_pct(val: float) -> str:
    return f"{val:.1%}"


def make_card(title, children, id_prefix=""):
    return html.Div(
        [
            html.H3(title, style={"margin": "0 0 12px 0", "color": COLORS["text"], "fontSize": "16px", "fontWeight": "600"}),
            html.Div(children),
        ],
        style={
            "background": COLORS["card"],
            "borderRadius": "12px",
            "padding": "20px",
            "boxShadow": "0 1px 3px rgba(0,0,0,0.08)",
            "marginBottom": "16px",
        },
    )


def make_kpi(label, value, sublabel="", color=None):
    return html.Div(
        [
            html.Div(label, style={"fontSize": "12px", "color": COLORS["muted"], "marginBottom": "4px", "textTransform": "uppercase", "letterSpacing": "0.05em"}),
            html.Div(value, style={"fontSize": "24px", "fontWeight": "700", "color": color or COLORS["text"]}),
            html.Div(sublabel, style={"fontSize": "11px", "color": COLORS["muted"], "marginTop": "2px"}) if sublabel else None,
        ],
        style={"textAlign": "center", "padding": "12px 16px", "minWidth": "140px"},
    )


# ── Build KPI header ───────────────────────────────────────────────────────

sec121_year = f"{int(SEC121_DEADLINE)}" if SEC121_DEADLINE == int(SEC121_DEADLINE) else f"Mid-{int(SEC121_DEADLINE)}"
monthly_gap = DEFAULT_PARAMS.monthly_mortgage_and_tax - (DEFAULT_PARAMS.monthly_rent - DEFAULT_PARAMS.monthly_mgmt_maintenance)

kpi_bar = html.Div(
    [
        make_kpi("Current Est. Value", fmt_currency(CURRENT_ESTIMATE), "Somerset, Bellevue"),
        make_kpi("Purchase Price", fmt_currency(DEFAULT_PARAMS.purchase_price), "Bought 2023"),
        make_kpi("Est. Equity", fmt_currency(CURRENT_ESTIMATE - DEFAULT_PARAMS.mortgage_balance), "Value − Mortgage"),
        make_kpi("Sec 121 Deadline", sec121_year, "$500K exclusion expires", color=COLORS["deadline"]),
        make_kpi("Monthly Gap", f"-${monthly_gap:,.0f}", "Mortgage − Net Rent", color=COLORS["bear"]),
        make_kpi("Annual Depreciation", fmt_currency(calc_annual_depreciation(DEFAULT_PARAMS)), "27.5-yr straight line"),
    ],
    style={
        "display": "flex",
        "justifyContent": "space-around",
        "flexWrap": "wrap",
        "background": COLORS["card"],
        "borderRadius": "12px",
        "padding": "8px",
        "boxShadow": "0 1px 3px rgba(0,0,0,0.08)",
        "marginBottom": "16px",
    },
)

# ── Slider panel ────────────────────────────────────────────────────────────

slider_panel = html.Div(
    [
        html.H3("Assumptions (adjust to see impact)", style={"margin": "0 0 16px 0", "fontSize": "16px", "fontWeight": "600"}),
        html.Div([
            html.Label("Annual Appreciation Rate", style={"fontSize": "13px", "fontWeight": "500"}),
            dcc.Slider(
                id="appreciation-slider",
                min=0, max=0.10, step=0.005, value=0.035,
                marks={0: "0%", 0.02: "2%", 0.035: "3.5%", 0.05: "5%", 0.08: "8%", 0.10: "10%"},
                tooltip={"placement": "bottom", "always_visible": False},
            ),
        ], style={"marginBottom": "16px"}),
        html.Div([
            html.Label("Discount Rate (opportunity cost)", style={"fontSize": "13px", "fontWeight": "500"}),
            dcc.Slider(
                id="discount-slider",
                min=0.03, max=0.12, step=0.005, value=0.07,
                marks={0.03: "3%", 0.05: "5%", 0.07: "7%", 0.10: "10%", 0.12: "12%"},
                tooltip={"placement": "bottom", "always_visible": False},
            ),
        ], style={"marginBottom": "16px"}),
        html.Div([
            html.Label("Annual Rent Growth", style={"fontSize": "13px", "fontWeight": "500"}),
            dcc.Slider(
                id="rent-growth-slider",
                min=0, max=0.08, step=0.005, value=0.03,
                marks={0: "0%", 0.03: "3%", 0.05: "5%", 0.08: "8%"},
                tooltip={"placement": "bottom", "always_visible": False},
            ),
        ], style={"marginBottom": "16px"}),
        html.Div([
            html.Label("Selling Costs", style={"fontSize": "13px", "fontWeight": "500"}),
            dcc.Slider(
                id="selling-cost-slider",
                min=0.03, max=0.08, step=0.005, value=0.06,
                marks={0.03: "3%", 0.04: "4%", 0.05: "5%", 0.06: "6%", 0.08: "8%"},
                tooltip={"placement": "bottom", "always_visible": False},
            ),
        ]),
    ],
    style={
        "background": COLORS["card"],
        "borderRadius": "12px",
        "padding": "20px",
        "boxShadow": "0 1px 3px rgba(0,0,0,0.08)",
        "marginBottom": "16px",
    },
)

# ── Tab layout ──────────────────────────────────────────────────────────────

tabs = dcc.Tabs(
    id="main-tabs",
    value="tab-forecast",
    children=[
        dcc.Tab(label="Property Value Forecast", value="tab-forecast"),
        dcc.Tab(label="Tax Impact & Net Proceeds", value="tab-tax"),
        dcc.Tab(label="Hold vs Sell NPV", value="tab-npv"),
        dcc.Tab(label="Sensitivity Analysis", value="tab-sensitivity"),
        dcc.Tab(label="Monte Carlo Simulation", value="tab-mc"),
        dcc.Tab(label="Recommendation", value="tab-rec"),
    ],
    style={"marginBottom": "16px"},
    colors={"border": "#e2e8f0", "primary": COLORS["primary"], "background": "#f1f5f9"},
)

# ── Main layout ─────────────────────────────────────────────────────────────

app.layout = html.Div(
    [
        html.Div(
            [
                html.H1(
                    "Bellevue Property Sale Optimizer",
                    style={"margin": "0", "fontSize": "28px", "fontWeight": "700"},
                ),
                html.P(
                    "13604 SE 54th Pl, Bellevue, WA 98006 · Somerset · 4BD/3BA · 2,408 sqft",
                    style={"margin": "4px 0 0 0", "color": COLORS["muted"], "fontSize": "14px"},
                ),
            ],
            style={"marginBottom": "20px"},
        ),
        kpi_bar,
        html.Div(
            [
                html.Div([slider_panel], style={"flex": "0 0 320px"}),
                html.Div(
                    [tabs, html.Div(id="tab-content")],
                    style={"flex": "1", "minWidth": "0"},
                ),
            ],
            style={"display": "flex", "gap": "16px", "alignItems": "flex-start"},
        ),
        html.Div(
            [
                html.Hr(style={"border": "none", "borderTop": "1px solid #e2e8f0", "margin": "24px 0 12px 0"}),
                html.Div(
                    [
                        html.Strong("Data Sources: ", style={"fontSize": "11px"}),
                        html.Span(
                            " · ".join(f"{s[0]} ({s[1]})" for s in DATA_SOURCES),
                            style={"fontSize": "11px", "color": COLORS["muted"]},
                        ),
                    ]
                ),
                html.Div(
                    "Last updated: March 2026. This is a financial model, not financial advice. Consult a CPA and real estate attorney.",
                    style={"fontSize": "11px", "color": COLORS["muted"], "marginTop": "4px"},
                ),
            ]
        ),
    ],
    style={
        "fontFamily": "-apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif",
        "maxWidth": "1400px",
        "margin": "0 auto",
        "padding": "24px",
        "background": COLORS["bg"],
        "minHeight": "100vh",
        "color": COLORS["text"],
    },
)


# ── Callbacks ───────────────────────────────────────────────────────────────


@callback(
    Output("tab-content", "children"),
    Input("main-tabs", "value"),
    Input("appreciation-slider", "value"),
    Input("discount-slider", "value"),
    Input("rent-growth-slider", "value"),
    Input("selling-cost-slider", "value"),
)
def update_tab(tab, appreciation, discount_rate, rent_growth, selling_cost):
    params = PropertyParams(
        selling_cost_pct=selling_cost,
        annual_rent_growth=rent_growth,
    )

    if tab == "tab-forecast":
        return render_forecast_tab(appreciation)
    elif tab == "tab-tax":
        return render_tax_tab(appreciation, params)
    elif tab == "tab-npv":
        return render_npv_tab(appreciation, discount_rate, params)
    elif tab == "tab-sensitivity":
        return render_sensitivity_tab(params)
    elif tab == "tab-mc":
        return render_monte_carlo_tab(discount_rate, params)
    elif tab == "tab-rec":
        return render_recommendation_tab(appreciation, discount_rate, params)
    return html.Div("Select a tab")


# ── Tab 1: Property Value Forecast ──────────────────────────────────────────


def render_forecast_tab(appreciation):
    fig = go.Figure()

    years = np.arange(2023, 2036.5, 0.5)
    purchase_price = DEFAULT_PARAMS.purchase_price

    for key, sp in SCENARIOS.items():
        vals = project_property_value(CURRENT_ESTIMATE, 2026.0, years[years >= 2026], sp.annual_appreciation)
        # Backfill historical estimated values
        hist_years = years[years < 2026]
        hist_vals = project_property_value(purchase_price, 2023.0, hist_years, appreciation)
        all_years = np.concatenate([hist_years, years[years >= 2026]])
        all_vals = np.concatenate([hist_vals, vals])

        fig.add_trace(go.Scatter(
            x=all_years, y=all_vals,
            name=f"{sp.name} ({sp.annual_appreciation:.1%}/yr)",
            mode="lines",
            line=dict(
                color=COLORS.get(key, COLORS["base"]),
                width=3 if key == "base" else 2,
                dash="solid" if key == "base" else "dot",
            ),
            hovertemplate="%{x:.1f}: $%{y:,.0f}<extra>" + sp.name + "</extra>",
        ))

    # User-selected appreciation
    custom_vals = project_property_value(CURRENT_ESTIMATE, 2026.0, years[years >= 2026], appreciation)
    hist_vals = project_property_value(purchase_price, 2023.0, years[years < 2026], appreciation)
    fig.add_trace(go.Scatter(
        x=np.concatenate([years[years < 2026], years[years >= 2026]]),
        y=np.concatenate([hist_vals, custom_vals]),
        name=f"Your Estimate ({appreciation:.1%}/yr)",
        mode="lines",
        line=dict(color=COLORS["accent"], width=3),
        hovertemplate="%{x:.1f}: $%{y:,.0f}<extra>Custom</extra>",
    ))

    # Monte Carlo confidence bands (P10-P90)
    mc_df, _ = get_monte_carlo_summary(CURRENT_ESTIMATE, 2026.0, 2036.0, appreciation, 0.06, 5000)
    for pct_label, opacity in [("P10", 0.08), ("P25", 0.12), ("P75", 0.12), ("P90", 0.08)]:
        pct_data = mc_df[mc_df["percentile"] == pct_label]
        fig.add_trace(go.Scatter(
            x=pct_data["year"], y=pct_data["value"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        ))

    p10 = mc_df[mc_df["percentile"] == "P10"].sort_values("year")
    p90 = mc_df[mc_df["percentile"] == "P90"].sort_values("year")
    fig.add_trace(go.Scatter(
        x=pd.concat([p10["year"], p90["year"][::-1]]),
        y=pd.concat([p10["value"], p90["value"][::-1]]),
        fill="toself",
        fillcolor="rgba(99,102,241,0.10)",
        line=dict(width=0),
        name="P10-P90 Range",
        hoverinfo="skip",
    ))

    # Purchase price marker
    fig.add_trace(go.Scatter(
        x=[2023], y=[purchase_price],
        mode="markers+text",
        marker=dict(size=10, color=COLORS["primary"]),
        text=["Purchased $1.575M"],
        textposition="top center",
        showlegend=False,
    ))

    # Section 121 deadline
    fig.add_vline(
        x=SEC121_DEADLINE, line=dict(color=COLORS["deadline"], width=2, dash="dash"),
        annotation_text=f"Section 121 Deadline (~{sec121_year})",
        annotation_position="top left",
        annotation_font_color=COLORS["deadline"],
    )

    fig.update_layout(
        title="Somerset Property Value Projection (2023–2036)",
        xaxis_title="Year",
        yaxis_title="Estimated Property Value ($)",
        yaxis_tickformat="$,.0f",
        template="plotly_white",
        height=520,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=80, b=50),
    )

    return html.Div([
        dcc.Graph(figure=fig),
        make_card("Market Context", html.Div([
            html.Ul([
                html.Li(f"Somerset 4-bed median: {fmt_currency(SOMERSET_HISTORICAL['median_price_march_2025'])} (March 2025, +12.9% YoY)"),
                html.Li(f"Price per sqft: ${SOMERSET_HISTORICAL['price_per_sqft_2025']}/sqft"),
                html.Li(f"Bellevue 2026 forecast: 2-4% growth, mortgage rates ~6.2%"),
                html.Li(f"Tech demand: Amazon ({ECONOMIC_FACTORS['amazon_bellevue_workers']:,} workers), OpenAI, xAI expanding"),
                html.Li("Supply-demand imbalance: WA needs 1.1M housing units by 2044"),
            ], style={"fontSize": "13px", "color": COLORS["muted"], "lineHeight": "1.8"}),
        ])),
    ])


# ── Tab 2: Tax Impact & Net Proceeds ────────────────────────────────────────


def render_tax_tab(appreciation, params):
    years = PROJECTION_FULL_YEARS
    prices = project_property_value(CURRENT_ESTIMATE, 2026.0, years, appreciation)

    excluded = []
    taxable_cg = []
    dep_recapture = []
    reet_vals = []
    sell_costs = []
    net_proc = []
    s121_flags = []

    for yr, price in zip(years, prices):
        result = calc_sale_taxes(price, yr, params)
        excluded.append(result["excluded_gain"])
        taxable_cg.append(result["federal_cg_tax"] + result["niit_tax"])
        dep_recapture.append(result["depreciation_tax"])
        reet_vals.append(result["reet"])
        sell_costs.append(result["selling_costs"])
        net_proc.append(result["cash_after_mortgage"])
        s121_flags.append(result["section_121_applies"])

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("Tax Breakdown by Sale Year", "Net Cash After Mortgage by Sale Year"),
        vertical_spacing=0.15,
        row_heights=[0.55, 0.45],
    )

    bar_colors_121 = [COLORS["tax_121"] if s else COLORS["tax_no121"] for s in s121_flags]
    year_labels = [f"{yr:.0f}" if yr == int(yr) else f"Mid-{int(yr)}" for yr in years]

    fig.add_trace(go.Bar(
        x=year_labels, y=excluded, name="Excluded Gain (Sec 121)",
        marker_color=COLORS["tax_121"], opacity=0.7,
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=year_labels, y=taxable_cg, name="Federal CG + NIIT Tax",
        marker_color=COLORS["tax_no121"],
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=year_labels, y=dep_recapture, name="Depreciation Recapture (25%)",
        marker_color="#f97316",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=year_labels, y=reet_vals, name="WA REET",
        marker_color="#8b5cf6",
    ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=year_labels, y=sell_costs, name="Selling Costs",
        marker_color="#94a3b8",
    ), row=1, col=1)

    fig.add_trace(go.Bar(
        x=year_labels, y=net_proc, name="Net Cash After Mortgage",
        marker_color=bar_colors_121,
        text=[fmt_currency(v) for v in net_proc],
        textposition="outside",
        showlegend=False,
    ), row=2, col=1)

    # Deadline annotation
    deadline_idx = None
    for i, yr in enumerate(years):
        if yr > SEC121_DEADLINE and (i == 0 or years[i - 1] <= SEC121_DEADLINE):
            deadline_idx = i
            break

    fig.update_layout(
        barmode="stack",
        template="plotly_white",
        height=700,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=80, b=50),
    )
    fig.update_yaxes(tickformat="$,.0f", row=1, col=1)
    fig.update_yaxes(tickformat="$,.0f", row=2, col=1)

    if deadline_idx is not None and deadline_idx > 0:
        pre_tax = calc_sale_taxes(prices[deadline_idx - 1], years[deadline_idx - 1], params)["total_tax"]
        post_tax = calc_sale_taxes(prices[deadline_idx], years[deadline_idx], params)["total_tax"]
        cliff_note = f"Tax cliff: {fmt_currency(post_tax - pre_tax)} more in taxes after Sec 121 expires"
    else:
        cliff_note = ""

    return html.Div([
        dcc.Graph(figure=fig),
        make_card("Section 121 Tax Cliff", html.Div([
            html.P(cliff_note, style={"fontWeight": "600", "color": COLORS["bear"], "fontSize": "15px"}) if cliff_note else None,
            html.Ul([
                html.Li(f"Section 121 deadline: ~{sec121_year} (last date to exclude up to $500K of gain)"),
                html.Li("After the deadline, ALL appreciation is taxed at 20% federal + 3.8% NIIT = 23.8%"),
                html.Li("Depreciation recapture (25%) applies regardless of Section 121"),
                html.Li("WA real estate is EXEMPT from the state capital gains tax"),
                html.Li(f"Selling costs assumed at {params.selling_cost_pct:.0%} of sale price"),
            ], style={"fontSize": "13px", "color": COLORS["muted"], "lineHeight": "1.8"}),
        ])),
    ])


# ── Tab 3: Hold vs Sell NPV ─────────────────────────────────────────────────


def render_npv_tab(appreciation, discount_rate, params):
    years = PROJECTION_FULL_YEARS
    prices = project_property_value(CURRENT_ESTIMATE, 2026.0, years, appreciation)

    price_dict = dict(zip(years, prices))
    price_dict[params.current_year] = CURRENT_ESTIMATE
    comp = build_comparison_table(price_dict, discount_rate, params)

    fig = make_subplots(
        rows=2, cols=1,
        subplot_titles=("NPV: Sell at Year X vs Sell Now & Invest", "NPV Advantage of Holding"),
        vertical_spacing=0.15,
        row_heights=[0.55, 0.45],
    )

    fig.add_trace(go.Scatter(
        x=comp["year"], y=comp["npv_sell_at_year"],
        name="NPV: Sell at Year X",
        mode="lines+markers",
        line=dict(color=COLORS["primary"], width=3),
        marker=dict(size=6),
        hovertemplate="Sell in %{x:.1f}: NPV $%{y:,.0f}<extra></extra>",
    ), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=comp["year"], y=comp["npv_sell_now_invest"],
        name="NPV: Sell Now & Invest",
        mode="lines+markers",
        line=dict(color=COLORS["muted"], width=2, dash="dash"),
        marker=dict(size=5),
        hovertemplate="Invest until %{x:.1f}: NPV $%{y:,.0f}<extra></extra>",
    ), row=1, col=1)

    advantage_colors = [COLORS["bull"] if v > 0 else COLORS["bear"] for v in comp["npv_advantage_hold"]]
    fig.add_trace(go.Bar(
        x=comp["year"], y=comp["npv_advantage_hold"],
        name="NPV Advantage of Holding",
        marker_color=advantage_colors,
        text=[fmt_currency(v) for v in comp["npv_advantage_hold"]],
        textposition="outside",
        showlegend=False,
    ), row=2, col=1)

    fig.add_vline(
        x=SEC121_DEADLINE, line=dict(color=COLORS["deadline"], width=2, dash="dash"),
        annotation_text="Sec 121 Deadline",
        annotation_position="top left",
        annotation_font_color=COLORS["deadline"],
        row=1, col=1,
    )
    fig.add_vline(
        x=SEC121_DEADLINE, line=dict(color=COLORS["deadline"], width=2, dash="dash"),
        row=2, col=1,
    )

    fig.update_layout(
        template="plotly_white",
        height=700,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(t=80, b=50),
    )
    fig.update_yaxes(tickformat="$,.0f", row=1, col=1)
    fig.update_yaxes(tickformat="$,.0f", row=2, col=1)

    opt = find_optimal_sale_year(comp)

    return html.Div([
        dcc.Graph(figure=fig),
        make_card("NPV Analysis", html.Div([
            html.P([
                html.Strong("Optimal sale year: "),
                f"{opt['optimal_year']:.1f} with NPV of {fmt_currency(opt['optimal_npv'])}",
            ], style={"fontSize": "15px"}),
            html.P([
                html.Strong("Best year with Section 121: "),
                f"{opt['best_with_121_year']:.1f}" if opt['best_with_121_year'] else "N/A",
            ], style={"fontSize": "14px", "color": COLORS["muted"]}),
            html.Ul([
                html.Li(f"Discount rate: {discount_rate:.1%} (approximates S&P 500 avg return)"),
                html.Li("Green bars = holding is better than selling now and investing"),
                html.Li("Red bars = selling now and investing would have been better"),
                html.Li("The NPV accounts for: holding costs, rent income, principal paydown, tax at sale"),
            ], style={"fontSize": "13px", "color": COLORS["muted"], "lineHeight": "1.8"}),
        ])),
    ])


# ── Tab 4: Sensitivity Analysis ─────────────────────────────────────────────


def render_sensitivity_tab(params):
    appreciation_range = np.arange(0.0, 0.101, 0.01)
    discount_range = np.arange(0.03, 0.121, 0.01)

    target_years = [2027.0, 2028.0, 2029.0, 2030.0, 2032.0]
    colors = ["#1a73e8", "#0d9488", "#f59e0b", "#dc2626", "#6366f1"]

    fig_app = go.Figure()
    for yr, clr in zip(target_years, colors):
        npvs = []
        for app in appreciation_range:
            price = project_property_value(CURRENT_ESTIMATE, 2026.0, np.array([yr]), app)[0]
            npv = calc_npv_of_selling(yr, price, 0.07, params)
            npvs.append(npv)
        fig_app.add_trace(go.Scatter(
            x=appreciation_range * 100, y=npvs,
            name=f"Sell {yr:.0f}",
            mode="lines",
            line=dict(color=clr, width=2),
        ))
    fig_app.update_layout(
        title="NPV Sensitivity to Appreciation Rate (discount=7%)",
        xaxis_title="Annual Appreciation (%)",
        yaxis_title="NPV of Selling ($)",
        yaxis_tickformat="$,.0f",
        template="plotly_white",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=60, b=50),
    )

    fig_disc = go.Figure()
    for yr, clr in zip(target_years, colors):
        npvs = []
        for dr in discount_range:
            price = project_property_value(CURRENT_ESTIMATE, 2026.0, np.array([yr]), 0.035)[0]
            npv = calc_npv_of_selling(yr, price, dr, params)
            npvs.append(npv)
        fig_disc.add_trace(go.Scatter(
            x=discount_range * 100, y=npvs,
            name=f"Sell {yr:.0f}",
            mode="lines",
            line=dict(color=clr, width=2),
        ))
    fig_disc.update_layout(
        title="NPV Sensitivity to Discount Rate (appreciation=3.5%)",
        xaxis_title="Discount Rate (%)",
        yaxis_title="NPV of Selling ($)",
        yaxis_tickformat="$,.0f",
        template="plotly_white",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=60, b=50),
    )

    # Heatmap: optimal year by appreciation × discount
    app_grid = np.arange(0.0, 0.081, 0.01)
    disc_grid = np.arange(0.03, 0.111, 0.01)
    optimal_grid = np.zeros((len(disc_grid), len(app_grid)))

    for i, dr in enumerate(disc_grid):
        for j, ap in enumerate(app_grid):
            best_npv = -np.inf
            best_yr = 2027
            for yr in PROJECTION_FULL_YEARS:
                price = project_property_value(CURRENT_ESTIMATE, 2026.0, np.array([yr]), ap)[0]
                npv = calc_npv_of_selling(yr, price, dr, params)
                if npv > best_npv:
                    best_npv = npv
                    best_yr = yr
            optimal_grid[i, j] = best_yr

    fig_heat = go.Figure(go.Heatmap(
        z=optimal_grid,
        x=[f"{a:.0%}" for a in app_grid],
        y=[f"{d:.0%}" for d in disc_grid],
        colorscale="Viridis",
        colorbar=dict(title="Optimal<br>Sale Year"),
        hovertemplate="Appreciation: %{x}<br>Discount: %{y}<br>Optimal Year: %{z:.1f}<extra></extra>",
    ))
    fig_heat.update_layout(
        title="Optimal Sale Year Heatmap (Appreciation × Discount Rate)",
        xaxis_title="Annual Appreciation Rate",
        yaxis_title="Discount Rate",
        template="plotly_white",
        height=400,
        margin=dict(t=60, b=50),
    )

    return html.Div([
        dcc.Graph(figure=fig_app),
        dcc.Graph(figure=fig_disc),
        dcc.Graph(figure=fig_heat),
    ])


# ── Tab 5: Monte Carlo ──────────────────────────────────────────────────────


def render_monte_carlo_tab(discount_rate, params):
    projection_years = np.arange(2027.0, 2036.0, 1.0)
    mc_df, sims = get_monte_carlo_summary(
        CURRENT_ESTIMATE, 2026.0, 2036.0, 0.035, 0.06, 5000
    )
    # Map simulation columns to full-year indices
    all_mc_years = np.arange(2026.5, 2036.5, 0.5)
    full_year_mask = np.isin(np.round(all_mc_years, 1), np.round(projection_years, 1))
    sims_annual = sims[:, full_year_mask]

    optimal_years = run_monte_carlo_optimization(
        sims_annual, projection_years, discount_rate, params
    )

    fig_hist = go.Figure()
    fig_hist.add_trace(go.Histogram(
        x=optimal_years,
        nbinsx=len(projection_years),
        marker_color=COLORS["primary"],
        opacity=0.8,
        hovertemplate="Year: %{x:.0f}<br>Count: %{y}<extra></extra>",
    ))
    fig_hist.add_vline(
        x=SEC121_DEADLINE, line=dict(color=COLORS["deadline"], width=2, dash="dash"),
        annotation_text="Sec 121 Deadline",
        annotation_font_color=COLORS["deadline"],
    )
    fig_hist.update_layout(
        title="Monte Carlo: Distribution of Optimal Sale Years (5,000 simulations)",
        xaxis_title="Optimal Sale Year",
        yaxis_title="Number of Simulations",
        template="plotly_white",
        height=420,
        margin=dict(t=60, b=50),
    )

    # Percentile table
    pcts = [10, 25, 50, 75, 90]
    pct_values = [np.percentile(optimal_years, p) for p in pcts]
    pct_121 = [qualifies_for_121(y, params) for y in pct_values]

    pct_table = html.Table(
        [
            html.Thead(html.Tr([
                html.Th("Percentile", style={"padding": "8px 16px", "textAlign": "left"}),
                html.Th("Optimal Year", style={"padding": "8px 16px"}),
                html.Th("Sec 121?", style={"padding": "8px 16px"}),
            ])),
            html.Tbody([
                html.Tr([
                    html.Td(f"P{p}", style={"padding": "8px 16px", "fontWeight": "600"}),
                    html.Td(f"{v:.1f}", style={"padding": "8px 16px", "textAlign": "center"}),
                    html.Td(
                        "Yes" if q else "No",
                        style={
                            "padding": "8px 16px",
                            "textAlign": "center",
                            "color": COLORS["tax_121"] if q else COLORS["tax_no121"],
                            "fontWeight": "600",
                        },
                    ),
                ])
                for p, v, q in zip(pcts, pct_values, pct_121)
            ]),
        ],
        style={
            "borderCollapse": "collapse",
            "width": "100%",
            "fontSize": "14px",
            "border": "1px solid #e2e8f0",
        },
    )

    before_deadline = np.sum(optimal_years <= SEC121_DEADLINE)
    pct_before = before_deadline / len(optimal_years)

    fig_value_fan = go.Figure()
    mc_years_plot = np.arange(2026.5, 2036.5, 0.5)
    for p, label, color in [
        (10, "P10 (pessimistic)", COLORS["bear"]),
        (50, "P50 (median)", COLORS["primary"]),
        (90, "P90 (optimistic)", COLORS["bull"]),
    ]:
        path = np.percentile(sims, p, axis=0)
        fig_value_fan.add_trace(go.Scatter(
            x=mc_years_plot, y=path,
            name=label, mode="lines",
            line=dict(color=color, width=2),
        ))

    p10_path = np.percentile(sims, 10, axis=0)
    p90_path = np.percentile(sims, 90, axis=0)
    fig_value_fan.add_trace(go.Scatter(
        x=np.concatenate([mc_years_plot, mc_years_plot[::-1]]),
        y=np.concatenate([p10_path, p90_path[::-1]]),
        fill="toself",
        fillcolor="rgba(26,115,232,0.1)",
        line=dict(width=0),
        name="P10-P90 Range",
        hoverinfo="skip",
    ))
    fig_value_fan.add_vline(
        x=SEC121_DEADLINE, line=dict(color=COLORS["deadline"], width=2, dash="dash"),
        annotation_text="Sec 121 Deadline",
        annotation_font_color=COLORS["deadline"],
    )
    fig_value_fan.update_layout(
        title="Monte Carlo: Property Value Fan Chart (5,000 simulations)",
        xaxis_title="Year",
        yaxis_title="Property Value ($)",
        yaxis_tickformat="$,.0f",
        template="plotly_white",
        height=400,
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
        margin=dict(t=60, b=50),
    )

    return html.Div([
        dcc.Graph(figure=fig_hist),
        make_card("Simulation Summary", html.Div([
            html.P([
                html.Strong(f"{pct_before:.0%}"),
                f" of simulations recommend selling BEFORE the Section 121 deadline",
            ], style={"fontSize": "15px"}),
            html.P(f"Median optimal year: {np.median(optimal_years):.1f}", style={"color": COLORS["muted"]}),
            pct_table,
        ])),
        dcc.Graph(figure=fig_value_fan),
    ])


# ── Tab 6: Recommendation ───────────────────────────────────────────────────


def render_recommendation_tab(appreciation, discount_rate, params):
    years = PROJECTION_FULL_YEARS
    prices = project_property_value(CURRENT_ESTIMATE, 2026.0, years, appreciation)
    price_dict = dict(zip(years, prices))
    price_dict[params.current_year] = CURRENT_ESTIMATE

    comp = build_comparison_table(price_dict, discount_rate, params)
    opt = find_optimal_sale_year(comp)

    # Compute key metrics for each major scenario
    scenarios_data = []
    for scenario_key, sp in SCENARIOS.items():
        s_prices = project_property_value(CURRENT_ESTIMATE, 2026.0, years, sp.annual_appreciation)
        s_price_dict = dict(zip(years, s_prices))
        s_price_dict[params.current_year] = CURRENT_ESTIMATE
        s_comp = build_comparison_table(s_price_dict, discount_rate, params)
        s_opt = find_optimal_sale_year(s_comp)
        scenarios_data.append({
            "scenario": sp.name,
            "appreciation": sp.annual_appreciation,
            "optimal_year": s_opt["optimal_year"],
            "optimal_npv": s_opt["optimal_npv"],
            "best_121_year": s_opt["best_with_121_year"],
            "description": sp.description,
        })

    # Tax savings from Section 121
    if opt["best_with_121_year"]:
        just_before = opt["best_with_121_year"]
        just_after_candidates = comp[~comp["section_121"]]["year"]
        just_after = just_after_candidates.min() if not just_after_candidates.empty else just_before + 1
        tax_before = comp[comp["year"] == just_before]["total_tax"].values[0] if just_before in comp["year"].values else 0
        tax_after = comp[comp["year"] == just_after]["total_tax"].values[0] if just_after in comp["year"].values else 0
        tax_savings_121 = tax_after - tax_before
    else:
        tax_savings_121 = 0

    # Annual holding cost
    cf = calc_annual_cashflow(2027.0, params)
    annual_net = cf["net_cashflow"]

    # Build recommendation
    rec_items = []

    rec_items.append(html.Div([
        html.H3("Primary Recommendation", style={"color": COLORS["primary"], "marginBottom": "8px", "fontSize": "18px"}),
        html.P([
            "Based on your current parameters, the optimal strategy is to ",
            html.Strong(f"sell in {opt['optimal_year']:.1f}"),
            f" with an estimated NPV of ",
            html.Strong(fmt_currency(opt['optimal_npv'])),
            ".",
        ], style={"fontSize": "15px", "lineHeight": "1.6"}),
    ], style={"marginBottom": "20px"}))

    rec_items.append(html.Div([
        html.H3("Section 121 Tax Exclusion", style={"color": COLORS["deadline"], "marginBottom": "8px", "fontSize": "18px"}),
        html.P([
            f"Your deadline to use the $500K capital gains exclusion is approximately ",
            html.Strong(sec121_year),
            ". Selling after this date costs an estimated ",
            html.Strong(fmt_currency(tax_savings_121)),
            " more in taxes.",
        ], style={"fontSize": "15px", "lineHeight": "1.6"}),
        html.P([
            "This is the single most important factor in your decision. ",
            "The tax savings from Section 121 likely outweigh an additional 1-2 years of appreciation.",
        ], style={"fontSize": "14px", "color": COLORS["muted"], "lineHeight": "1.6"}),
    ], style={"marginBottom": "20px"}))

    # Scenario table
    scenario_table = html.Table(
        [
            html.Thead(html.Tr([
                html.Th("Scenario", style={"padding": "10px 16px", "textAlign": "left"}),
                html.Th("Appreciation", style={"padding": "10px 16px"}),
                html.Th("Optimal Year", style={"padding": "10px 16px"}),
                html.Th("Best w/ Sec 121", style={"padding": "10px 16px"}),
                html.Th("Max NPV", style={"padding": "10px 16px"}),
            ], style={"background": "#f1f5f9"})),
            html.Tbody([
                html.Tr([
                    html.Td(s["scenario"], style={"padding": "10px 16px", "fontWeight": "600"}),
                    html.Td(f"{s['appreciation']:.1%}", style={"padding": "10px 16px", "textAlign": "center"}),
                    html.Td(f"{s['optimal_year']:.1f}", style={"padding": "10px 16px", "textAlign": "center"}),
                    html.Td(f"{s['best_121_year']:.1f}" if s["best_121_year"] else "N/A", style={"padding": "10px 16px", "textAlign": "center"}),
                    html.Td(fmt_currency(s["optimal_npv"]), style={"padding": "10px 16px", "textAlign": "center"}),
                ])
                for s in scenarios_data
            ]),
        ],
        style={"borderCollapse": "collapse", "width": "100%", "fontSize": "14px", "border": "1px solid #e2e8f0"},
    )

    rec_items.append(make_card("Scenario Analysis", html.Div([
        scenario_table,
        html.P([
            html.Em("In all three scenarios, the Section 121 deadline is the dominant factor."),
        ], style={"marginTop": "12px", "fontSize": "13px", "color": COLORS["muted"]}),
    ])))

    # Key considerations
    rec_items.append(make_card("Additional Considerations", html.Div([
        html.Ul([
            html.Li([
                html.Strong("Cash flow gap: "),
                f"You're losing ~${-annual_net:,.0f}/year holding this property (mortgage + tax − net rent). ",
                f"That's {fmt_currency(-annual_net)} annually out of pocket.",
            ]),
            html.Li([
                html.Strong("New baby: "),
                "With a baby coming in 2026, reducing monthly obligations by ~$3,065/month ",
                "provides financial flexibility. Selling frees up ~",
                fmt_currency(comp.iloc[0]["cash_after_mortgage"] if not comp.empty else 0),
                " in cash equity.",
            ]),
            html.Li([
                html.Strong("Opportunity cost: "),
                f"Your equity (~{fmt_currency(CURRENT_ESTIMATE - DEFAULT_PARAMS.mortgage_balance)}) is locked in real estate. ",
                f"At {discount_rate:.0%} market return, the opportunity cost is ~{fmt_currency((CURRENT_ESTIMATE - DEFAULT_PARAMS.mortgage_balance) * discount_rate)}/year.",
            ]),
            html.Li([
                html.Strong("Depreciation recapture: "),
                f"Each year you hold adds ~{fmt_currency(calc_annual_depreciation(params))} in depreciation recapture (taxed at 25%). ",
                "This erodes some of the appreciation gains.",
            ]),
            html.Li([
                html.Strong("Market tailwinds: "),
                "Somerset is a high-demand neighborhood with strong tech sector support. "
                "Amazon, OpenAI, xAI expansion supports demand. Supply remains constrained.",
            ]),
            html.Li([
                html.Strong("Passive loss limitation: "),
                "At $1M household income, rental losses are fully suspended (no current tax benefit). "
                "These suspended losses can only be used when you sell.",
            ]),
        ], style={"fontSize": "14px", "lineHeight": "2.0"}),
    ])))

    # Bottom line
    rec_items.append(html.Div([
        html.H3("Bottom Line", style={"marginBottom": "8px", "fontSize": "18px"}),
        html.Div([
            html.P([
                "Sell before the Section 121 deadline (~mid-2028) to capture the $500K tax exclusion. ",
                "The ideal window is ",
                html.Strong("late 2027 to early 2028"),
                ", which maximizes appreciation while preserving the tax benefit. ",
                "Waiting past mid-2028 only makes sense if you expect >6% annual appreciation, ",
                "which would need to offset ~$100K+ in additional taxes.",
            ], style={"fontSize": "15px", "lineHeight": "1.7"}),
        ], style={
            "background": "#f0fdf4",
            "border": "2px solid #22c55e",
            "borderRadius": "8px",
            "padding": "16px",
        }),
    ], style={"marginTop": "8px"}))

    return html.Div(rec_items)


# ── Run ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import os
    port = int(os.environ.get("PORT", 8050))
    debug = os.environ.get("RENDER") is None
    print("\n  Bellevue Property Sale Optimizer")
    print(f"  Estimated current value: {fmt_currency(CURRENT_ESTIMATE)}")
    print(f"  Section 121 deadline: ~{sec121_year}")
    print(f"\n  Open http://127.0.0.1:{port} in your browser\n")
    app.run(debug=debug, host="0.0.0.0", port=port)
