"""Diverse, publication-grade Plotly visualizations across every analytical lens."""

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from dashboard.config import DAY_HOUR_COLS, EDU_ORDER, KEY_EDU_TIERS, PALETTE


def _style(fig: go.Figure, title: str, height: int = 390, show_legend: bool = True) -> go.Figure:
    """Apply crisp uniform minimalist layout across all charts."""
    fig.update_layout(
        title=dict(text=title, font=dict(size=14.5, color="#0f172a"), x=0.01),
        height=height,
        template="plotly_white",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#ffffff",
        font=dict(family="Inter, -apple-system, sans-serif", size=12, color="#1e293b"),
        showlegend=show_legend,
        margin=dict(l=16, r=22, t=54, b=30),
        hoverlabel=dict(bgcolor="#0f172a", font_color="#ffffff", font_size=12),
    )
    fig.update_xaxes(showgrid=True, gridcolor="#eef2f6", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#eef2f6", zeroline=False)
    return fig


def chart_workforce_donut(df: pd.DataFrame) -> go.Figure:
    """Donut chart showing India salaried workforce makeup by Sector & Gender."""
    grp = (
        df.assign(Segment=df["Sector"].astype(str) + " " + df["Gender"].astype(str))
        .groupby("Segment", observed=True)["Real_Hourly_Wage"]
        .agg(Workers="count", Median_Hourly="median")
        .reset_index()
    )
    seg_colors = {
        "Urban Male": PALETTE["navy"],
        "Rural Male": PALETTE["sky"],
        "Urban Female": PALETTE["orange"],
        "Rural Female": PALETTE["amber"],
    }
    fig = go.Figure(
        go.Pie(
            labels=grp["Segment"],
            values=grp["Workers"],
            hole=0.58,
            marker=dict(colors=[seg_colors.get(s, PALETTE["slate"]) for s in grp["Segment"]], line=dict(color="#ffffff", width=2)),
            textinfo="label+percent",
            textposition="outside",
            customdata=grp["Median_Hourly"].values,
            hovertemplate="<b>%{label}</b><br>Workers: %{value:,} (%{percent})<br>Median Hourly: ₹%{customdata:.1f}/hr<extra></extra>",
        )
    )
    fig.add_annotation(
        text=f"<b>{len(df):,}</b><br><span style='font-size:11px;color:#64748b'>Workers</span>",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=15, color="#0f172a"),
    )
    return _style(fig, "Workforce Composition (Sector × Gender)", height=380, show_legend=False)


def chart_key_wage_gaps_dumbbell(df: pd.DataFrame) -> go.Figure:
    """Dumbbell comparison summarizing the 4 largest solved wage gaps on one canvas."""
    pairs = []
    sec_med = df[df["Education"] == "Secondary"]["Real_Hourly_Wage"].median()
    grad_med = df[df["Education"] == "Graduate"]["Real_Hourly_Wage"].median()
    if pd.notna(sec_med) and pd.notna(grad_med):
        pairs.append(("College Degree<br>(Secondary vs Graduate)", float(sec_med), float(grad_med)))

    ot_med = df[df["Hours_Tier"] == "Overtime (>60h)"]["Real_Hourly_Wage"].median()
    std_med = df[df["Hours_Tier"] == "Standard (35-48h)"]["Real_Hourly_Wage"].median()
    if pd.notna(ot_med) and pd.notna(std_med):
        pairs.append(("Work Schedule<br>(>60h vs 35–48h)", float(ot_med), float(std_med)))

    rur_med = df[df["Sector"] == "Rural"]["Real_Hourly_Wage"].median()
    urb_med = df[df["Sector"] == "Urban"]["Real_Hourly_Wage"].median()
    if pd.notna(rur_med) and pd.notna(urb_med):
        pairs.append(("Geography<br>(Rural vs Urban)", float(rur_med), float(urb_med)))

    fem_med = df[df["Gender"] == "Female"]["Real_Hourly_Wage"].median()
    male_med = df[df["Gender"] == "Male"]["Real_Hourly_Wage"].median()
    if pd.notna(fem_med) and pd.notna(male_med):
        pairs.append(("Gender<br>(Female vs Male)", float(fem_med), float(male_med)))

    fig = go.Figure()
    for lbl, low_v, high_v in reversed(pairs):
        fig.add_trace(
            go.Scatter(
                x=[low_v, high_v],
                y=[lbl, lbl],
                mode="lines",
                line=dict(color="#cbd5e1", width=4),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    if pairs:
        rev_pairs = list(reversed(pairs))
        y_vals = [p[0] for p in rev_pairs]
        lows = [p[1] for p in rev_pairs]
        highs = [p[2] for p in rev_pairs]
        fig.add_trace(
            go.Scatter(
                x=lows,
                y=y_vals,
                mode="markers+text",
                name="Lower-Earning Group",
                marker=dict(color=PALETTE["orange"], size=13),
                text=[f"₹{v:.0f}" for v in lows],
                textposition="middle left",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=highs,
                y=y_vals,
                mode="markers+text",
                name="Higher-Earning Group",
                marker=dict(color=PALETTE["navy"], size=13),
                text=[f"₹{h:.0f} (+{(h / l - 1) * 100:.0f}%)" if l > 0 else f"₹{h:.0f}" for l, h in zip(lows, highs)],
                textposition="middle right",
            )
        )
        max_h = max(highs)
        fig.update_xaxes(title_text="Median Hourly Wage (INR/hr)", range=[max(min(lows) - 20, 0), max_h * 1.32])
    fig.update_layout(legend=dict(orientation="h", y=1.10, x=0))
    return _style(fig, "Solved Wage Divides Compared (Dumbbell Gap View)", height=380, show_legend=True)


def chart_degree_sector_heatmap(df: pd.DataFrame) -> go.Figure:
    """2D Heatmap of Median Hourly Pay across Education Tiers x Sector-Gender."""
    sub = df[df["Education"].isin(KEY_EDU_TIERS)].copy()
    sub["Cohort"] = sub["Sector"].astype(str) + " " + sub["Gender"].astype(str)
    piv = (
        sub.groupby(["Education", "Cohort"], observed=True)["Real_Hourly_Wage"]
        .median()
        .unstack()
        .reindex([e for e in reversed(KEY_EDU_TIERS) if e in sub["Education"].unique()])
    )
    col_order = [c for c in ["Rural Female", "Urban Female", "Rural Male", "Urban Male"] if c in piv.columns]
    piv = piv[col_order].round(1)

    fig = px.imshow(
        piv,
        text_auto=".0f",
        color_continuous_scale="YlGnBu",
        aspect="auto",
        labels=dict(color="₹ / hr"),
    )
    fig.update_traces(hovertemplate="<b>%{y}</b> • %{x}<br>Median Wage: ₹%{z:.1f}/hr<extra></extra>")
    return _style(fig, "Hourly Wage Matrix: Education × Location × Gender (₹/hr)", height=390, show_legend=False)


def chart_inflation_shaded_area(df: pd.DataFrame, use_monthly: bool = True) -> go.Figure:
    """Shaded wedge chart showing inflation erosion between nominal and real pay."""
    if use_monthly:
        yr = (
            df.groupby("Year", observed=True)
            .agg(Nominal=("Monthly_Salary", "median"), Real=("Real_Monthly_Salary", "median"))
            .reset_index()
        )
        y_title = "Median Monthly Salary (INR)"
        title = "Inflation Wedge: Nominal Paycheck vs Real 2021 Value"
    else:
        yr = (
            df.groupby("Year", observed=True)
            .agg(Nominal=("Hourly_Wage", "mean"), Real=("Real_Hourly_Wage", "mean"))
            .reset_index()
        )
        y_title = "Mean Hourly Wage (INR/hr)"
        title = "Inflation Wedge: Nominal Hourly Pay vs Real Buying Power"

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=yr["Year"],
            y=yr["Nominal"],
            mode="lines+markers+text",
            name="Paycheck in Current ₹",
            line=dict(color=PALETTE["blue"], width=3),
            text=[f"₹{v:,.0f}" if use_monthly else f"₹{v:.1f}" for v in yr["Nominal"]],
            textposition="top center",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=yr["Year"],
            y=yr["Real"],
            mode="lines+markers+text",
            name="Real Buying Power (2021 ₹)",
            line=dict(color=PALETTE["red"], width=2.8, dash="dash"),
            fill="tonexty",
            fillcolor="rgba(220, 38, 38, 0.12)",
            text=[f"₹{v:,.0f}" if use_monthly else f"₹{v:.1f}" for v in yr["Real"]],
            textposition="bottom center",
        )
    )
    fig.update_xaxes(dtick=1, title_text="Year")
    fig.update_yaxes(title_text=y_title)
    fig.update_layout(legend=dict(orientation="h", y=1.12, x=0))
    return _style(fig, title, height=390, show_legend=True)


def chart_gender_box_spread(df: pd.DataFrame) -> go.Figure:
    """Pre-computed percentile Box Plot (P10-P25-P50-P75-P90) across Gender x Sector."""
    fig = go.Figure()
    cohorts = [
        ("Rural Female", PALETTE["amber"]),
        ("Rural Male", PALETTE["sky"]),
        ("Urban Female", PALETTE["orange"]),
        ("Urban Male", PALETTE["navy"]),
    ]
    sub_df = df.assign(Cohort=df["Sector"].astype(str) + " " + df["Gender"].astype(str))
    for label, col in cohorts:
        vals = sub_df.loc[sub_df["Cohort"] == label, "Real_Hourly_Wage"].dropna().to_numpy()
        if len(vals) >= 10:
            p10, p25, p50, p75, p90 = np.percentile(vals, [10, 25, 50, 75, 90])
            fig.add_trace(
                go.Box(
                    x=[label],
                    lowerfence=[float(p10)],
                    q1=[float(p25)],
                    median=[float(p50)],
                    q3=[float(p75)],
                    upperfence=[float(p90)],
                    name=label,
                    marker_color=col,
                    boxpoints=False,
                    hoverinfo="y",
                )
            )
    fig.update_yaxes(title_text="Real Hourly Wage (INR/hr, P10 to P90 Range)")
    return _style(fig, "Hourly Wage Spread Across Gender & Location (Box Summary)", height=420, show_legend=False)


def chart_gender_education_dumbbell(df: pd.DataFrame) -> go.Figure:
    """Dumbbell connector plot showing the Female-to-Male gap inside every degree tier."""
    sub = df[df["Education"].isin(KEY_EDU_TIERS)]
    piv = (
        sub.groupby(["Education", "Gender"], observed=True)["Real_Hourly_Wage"]
        .median()
        .unstack()
        .reindex(KEY_EDU_TIERS)
        .dropna()
    )
    fig = go.Figure()
    for edu_lvl, row in piv.iterrows():
        if "Male" in row and "Female" in row:
            fig.add_trace(
                go.Scatter(
                    x=[row["Female"], row["Male"]],
                    y=[edu_lvl, edu_lvl],
                    mode="lines",
                    line=dict(color="#cbd5e1", width=4),
                    showlegend=False,
                    hoverinfo="skip",
                )
            )
    if "Female" in piv.columns and "Male" in piv.columns and len(piv):
        fig.add_trace(
            go.Scatter(
                x=piv["Female"],
                y=piv.index,
                mode="markers+text",
                name="Female Median",
                marker=dict(color=PALETTE["orange"], size=12),
                text=[f"₹{v:.0f}" for v in piv["Female"]],
                textposition="middle left",
            )
        )
        fig.add_trace(
            go.Scatter(
                x=piv["Male"],
                y=piv.index,
                mode="markers+text",
                name="Male Median",
                marker=dict(color=PALETTE["navy"], size=12),
                text=[f"₹{m:.0f} ({(f / m - 1) * 100:.0f}%)" if m > 0 else f"₹{m:.0f}" for f, m in zip(piv["Female"], piv["Male"])],
                textposition="middle right",
            )
        )
        fig.update_xaxes(title_text="Median Hourly Wage (INR/hr)", range=[0, float(piv["Male"].max()) * 1.28])
    fig.update_layout(legend=dict(orientation="h", y=1.10, x=0))
    return _style(fig, "Gender Wage Gap Persists Inside Every Degree (Dumbbell View)", height=420, show_legend=True)


def chart_education_lollipop(df: pd.DataFrame) -> go.Figure:
    """Crisp Lollipop stem plot across all 11 Education qualifications."""
    edu_df = (
        df.groupby("Education", observed=True)
        .agg(
            Workers=("Real_Hourly_Wage", "count"),
            Median_Hourly=("Real_Hourly_Wage", "median"),
            Median_Monthly=("Monthly_Salary", "median"),
        )
        .reindex([e for e in EDU_ORDER if e in df["Education"].unique()])
        .dropna(subset=["Median_Hourly"])
        .reset_index()
    )
    fig = go.Figure()
    for _, r in edu_df.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[0, r["Median_Hourly"]],
                y=[r["Education"], r["Education"]],
                mode="lines",
                line=dict(color="#94a3b8", width=2.5),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=edu_df["Median_Hourly"],
            y=edu_df["Education"],
            mode="markers+text",
            marker=dict(color=PALETTE["navy"], size=13),
            text=[f"₹{h:.0f}/hr (₹{int(m):,}/mo)" for h, m in zip(edu_df["Median_Hourly"], edu_df["Median_Monthly"])],
            textposition="middle right",
            customdata=edu_df[["Workers", "Median_Monthly"]].values,
            hovertemplate="<b>%{y}</b><br>Hourly: ₹%{x:.1f}/hr<br>Monthly: ₹%{customdata[1]:,.0f}<br>Workers: %{customdata[0]:,}<extra></extra>",
        )
    )
    max_x = max(float(edu_df["Median_Hourly"].max()) * 1.38, 60) if len(edu_df) else 200
    fig.update_xaxes(title_text="Median Real Hourly Wage (INR/hr)", range=[0, max_x])
    return _style(fig, "All 11 Education Levels Ranked (Lollipop Chart)", height=440, show_legend=False)


def chart_education_treemap(df: pd.DataFrame) -> go.Figure:
    """Treemap showing workforce volume (area) vs wage rate (color) per degree."""
    edu_df = (
        df.groupby("Education", observed=True)
        .agg(
            Workers=("Real_Hourly_Wage", "count"),
            Median_Hourly=("Real_Hourly_Wage", "median"),
            Median_Monthly=("Monthly_Salary", "median"),
        )
        .dropna(subset=["Median_Hourly"])
        .reset_index()
    )
    edu_df["Education"] = edu_df["Education"].astype(str)
    fig = px.treemap(
        edu_df,
        path=[px.Constant("All Workers"), "Education"],
        values="Workers",
        color="Median_Hourly",
        color_continuous_scale="Blues",
        custom_data=["Median_Monthly", "Median_Hourly"],
    )
    fig.update_traces(
        texttemplate="<b>%{label}</b><br>%{value:,} workers<br>₹%{customdata[1]:.0f}/hr",
        hovertemplate="<b>%{label}</b><br>Workers: %{value:,}<br>Median Hourly: ₹%{customdata[1]:.1f}/hr<br>Median Monthly: ₹%{customdata[0]:,.0f}<extra></extra>",
    )
    return _style(fig, "Education Workforce Share (Box Size) & Hourly Pay (Color)", height=440, show_legend=False)


def chart_career_heatmap_and_gender(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Return Career Stage x Degree Heatmap and Gender Career Divergence Lines."""
    sub = df[df["Education"].isin(["Post Graduate & Above", "Graduate", "Higher Secondary", "Secondary", "Primary", "Not Literate"])]
    piv = (
        sub.groupby(["Education", "Career_Stage"], observed=True)["Real_Hourly_Wage"]
        .median()
        .unstack()
        .reindex(["Not Literate", "Primary", "Secondary", "Higher Secondary", "Graduate", "Post Graduate & Above"])
        .dropna(how="all")
        .round(1)
    )
    fig_heat = px.imshow(
        piv,
        text_auto=".0f",
        color_continuous_scale="Teal",
        aspect="auto",
        labels=dict(color="₹ / hr"),
    )
    fig_heat.update_xaxes(title_text="Career Stage")
    fig_heat.update_yaxes(title_text="")
    _style(fig_heat, "Experience Pay Surge Within Degrees (Heatmap ₹/hr)", height=390, show_legend=False)

    fig_gen = go.Figure()
    stage_gen = df.groupby(["Career_Stage", "Gender"], observed=True)["Real_Hourly_Wage"].median().unstack()
    for gen, col in [("Male", PALETTE["navy"]), ("Female", PALETTE["orange"])]:
        if gen in stage_gen.columns and stage_gen[gen].notna().any():
            vals = stage_gen[gen]
            fig_gen.add_trace(
                go.Scatter(
                    x=vals.index.astype(str),
                    y=vals.values,
                    mode="lines+markers+text",
                    name=gen,
                    line=dict(color=col, width=3),
                    text=[f"₹{v:.1f}" if pd.notna(v) else "" for v in vals.values],
                    textposition="top center" if gen == "Male" else "bottom center",
                )
            )
    fig_gen.update_yaxes(title_text="Median Real Hourly Wage (INR/hr)")
    fig_gen.update_layout(legend=dict(orientation="h", y=1.10, x=0))
    _style(fig_gen, "Career Earnings Trajectory: Women vs Men", height=390, show_legend=True)
    return fig_heat, fig_gen


def chart_india_choropleth(
    state_df: pd.DataFrame, geojson: dict, metric: str = "Median_Monthly_INR"
) -> go.Figure:
    """True 36-State filled-polygon India Choropleth map with zero external network calls."""
    metric_meta = {
        "Median_Monthly_INR": ("Median Monthly Salary Across All 36 States & UTs", "₹ / mo", "YlGnBu"),
        "Median_Hourly_INR": ("Median Hourly Wage Across All 36 States & UTs", "₹ / hr", "Viridis"),
        "Gender_Gap_Pct": ("Gender Hourly Pay Gap Across All 36 States & UTs", "Gap %", "YlOrRd"),
    }
    title_txt, bar_lbl, scale_name = metric_meta[metric]

    fig = px.choropleth(
        state_df,
        geojson=geojson,
        locations="State",
        featureidkey="id",
        color=metric,
        color_continuous_scale=scale_name,
        hover_name="State",
        custom_data=["Median_Monthly_INR", "Median_Hourly_INR", "Gender_Gap_Pct", "Urban_Share_Pct", "Workers"],
    )
    fig.update_geos(
        fitbounds="locations",
        visible=False,
        bgcolor="rgba(0,0,0,0)",
    )
    fig.update_traces(
        marker_line_color="#ffffff",
        marker_line_width=0.9,
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "Median Monthly: ₹%{customdata[0]:,.0f}<br>"
            "Median Hourly: ₹%{customdata[1]:.1f}/hr<br>"
            "Gender Pay Gap: %{customdata[2]:.1f}%<br>"
            "Urban Share: %{customdata[3]:.0f}% | Sample: %{customdata[4]:,}"
            "<extra></extra>"
        ),
    )
    fig.update_layout(coloraxis_colorbar=dict(title=bar_lbl, len=0.72, thickness=14))
    return _style(fig, title_txt, height=560, show_legend=False)


def chart_state_lollipop(
    state_df: pd.DataFrame, mode: str = "Top 10 Highest", metric: str = "Median_Monthly_INR"
) -> go.Figure:
    """Clean 10-state Lollipop chart paired alongside the India Choropleth map."""
    clean_df = state_df.dropna(subset=[metric]).sort_values(metric, ascending=False)
    if len(clean_df) <= 10:
        subset = clean_df.sort_values(metric, ascending=True)
        col = PALETTE["blue"]
        title = "Selected States Ranking"
    elif mode == "Top 10 Highest":
        subset = clean_df.head(10).sort_values(metric, ascending=True)
        col = PALETTE["navy"] if metric != "Gender_Gap_Pct" else PALETTE["red"]
        title = "Top 10 Highest" if metric != "Gender_Gap_Pct" else "Top 10 Widest Gender Gaps"
    else:
        subset = clean_df.tail(10).sort_values(metric, ascending=True)
        col = "#64748b" if metric != "Gender_Gap_Pct" else PALETTE["green"]
        title = "Bottom 10 Regions" if metric != "Gender_Gap_Pct" else "Top 10 Smallest Gender Gaps"

    if metric == "Median_Monthly_INR":
        txt = [f"₹{int(v):,}" for v in subset[metric]]
        xlabel = "Median Monthly Salary (INR)"
    elif metric == "Median_Hourly_INR":
        txt = [f"₹{v:.1f}/hr" for v in subset[metric]]
        xlabel = "Median Hourly Wage (INR/hr)"
    else:
        txt = [f"{v:.1f}%" for v in subset[metric]]
        xlabel = "Gender Gap (%)"

    fig = go.Figure()
    for _, r in subset.iterrows():
        fig.add_trace(
            go.Scatter(
                x=[0, r[metric]],
                y=[r["State"], r["State"]],
                mode="lines",
                line=dict(color="#cbd5e1", width=2.5),
                showlegend=False,
                hoverinfo="skip",
            )
        )
    fig.add_trace(
        go.Scatter(
            x=subset[metric],
            y=subset["State"],
            mode="markers+text",
            marker=dict(color=col, size=11),
            text=txt,
            textposition="middle right",
            customdata=subset[["Workers", "Median_Monthly_INR", "Median_Hourly_INR"]].values,
            hovertemplate="<b>%{y}</b><br>Monthly: ₹%{customdata[1]:,.0f}<br>Hourly: ₹%{customdata[2]:.1f}/hr<br>Sample: %{customdata[0]:,}<extra></extra>",
        )
    )
    max_val = float(subset[metric].max()) if len(subset) else 100
    fig.update_xaxes(title_text=xlabel, range=[0, max(max_val * 1.28, 15)])
    return _style(fig, title, height=560, show_legend=False)


def chart_overtime_and_schedule(df: pd.DataFrame) -> tuple[go.Figure, go.Figure]:
    """Return Work Hours Tier chart and 7-day daily hours schedule."""
    hr_tbl = (
        df.groupby("Hours_Tier", observed=True)
        .agg(
            Workers=("Real_Hourly_Wage", "count"),
            Median_Hourly=("Real_Hourly_Wage", "median"),
            Median_Monthly=("Monthly_Salary", "median"),
        )
        .dropna(subset=["Median_Hourly"])
        .reset_index()
    )
    tier_cols = [PALETTE["sky"], PALETTE["green"], PALETTE["amber"], PALETTE["red"]]
    fig_hr = go.Figure(
        go.Bar(
            x=hr_tbl["Hours_Tier"].astype(str),
            y=hr_tbl["Median_Hourly"],
            marker_color=tier_cols[: len(hr_tbl)],
            text=[f"₹{h:.1f}/hr<br>(₹{int(m):,}/mo)" for h, m in zip(hr_tbl["Median_Hourly"], hr_tbl["Median_Monthly"])],
            textposition="outside",
            customdata=hr_tbl[["Workers", "Median_Monthly"]].values,
            hovertemplate="<b>%{x}</b><br>Hourly: ₹%{y:.1f}/hr<br>Monthly: ₹%{customdata[1]:,.0f}<br>Workers: %{customdata[0]:,}<extra></extra>",
        )
    )
    max_y = max(hr_tbl["Median_Hourly"].max() * 1.28, 40) if len(hr_tbl) else 95
    fig_hr.update_yaxes(title_text="Median Hourly Wage (INR/hr)", range=[0, max_y])
    _style(fig_hr, "Overtime Paradox: Why 35–48h Jobs Out-Earn >60h Shifts", height=400, show_legend=False)

    daily = df.groupby("Gender", observed=True)[DAY_HOUR_COLS].mean().T
    daily.index = [f"Day {i}" for i in range(1, 8)]
    fig_day = go.Figure()
    for gen, col in [("Male", PALETTE["navy"]), ("Female", PALETTE["orange"])]:
        if gen in daily.columns and daily[gen].notna().any():
            fig_day.add_trace(
                go.Scatter(
                    x=daily.index,
                    y=daily[gen],
                    mode="lines+markers+text",
                    name=gen,
                    line=dict(color=col, width=2.8),
                    text=[f"{v:.1f}h" for v in daily[gen]],
                    textposition="top center" if gen == "Male" else "bottom center",
                )
            )
    fig_day.update_yaxes(title_text="Average Hours Worked per Day", range=[4.5, 8.8])
    fig_day.update_layout(legend=dict(orientation="h", y=1.10, x=0))
    _style(fig_day, "Daily Work Hours Across 7 Survey Days", height=400, show_legend=True)
    return fig_hr, fig_day


def chart_five_year_slope(df: pd.DataFrame) -> go.Figure:
    """Clean 2021-vs-2025 Slope Chart across Urban, Rural, Male, and Female real wages."""
    sub = df[df["Year"].isin([2021, 2025])]
    sec = sub.groupby(["Year", "Sector"], observed=True)["Real_Hourly_Wage"].median().unstack()
    gen = sub.groupby(["Year", "Gender"], observed=True)["Real_Hourly_Wage"].median().unstack()
    lines = [
        ("Urban", sec.get("Urban"), PALETTE["navy"]),
        ("Male", gen.get("Male"), PALETTE["blue"]),
        ("Rural", sec.get("Rural"), PALETTE["sky"]),
        ("Female", gen.get("Female"), PALETTE["orange"]),
    ]
    fig = go.Figure()
    for lbl, s, col in lines:
        if s is not None and 2021 in s.index and 2025 in s.index:
            v21, v25 = float(s.loc[2021]), float(s.loc[2025])
            fig.add_trace(
                go.Scatter(
                    x=["2021", "2025"],
                    y=[v21, v25],
                    mode="lines+markers+text",
                    name=lbl,
                    line=dict(color=col, width=3),
                    marker=dict(size=10),
                    text=[f"{lbl}: ₹{v21:.1f}", f"₹{v25:.1f} ({(v25 / v21 - 1) * 100:+.1f}%)"],
                    textposition=["middle left", "middle right"],
                )
            )
    fig.update_yaxes(title_text="Median Real Hourly Wage (2021 INR/hr)")
    return _style(fig, "5-Year Real Pay Shift (2021 → 2025)", height=390, show_legend=False)


def chart_percentile_gauge(nat_pct: float) -> go.Figure:
    """Speedometer dial showing where the estimated salary sits nationally (0-100th %ile)."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=nat_pct,
            number={"suffix": "th %ile", "font": {"size": 28, "color": "#0f172a"}},
            title={"text": "National Salary Percentile", "font": {"size": 14, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748b"},
                "bar": {"color": "#1f4e78", "thickness": 0.35},
                "bgcolor": "#f1f5f9",
                "steps": [
                    {"range": [0, 33], "color": "#fee2e2"},
                    {"range": [33, 66], "color": "#fef3c7"},
                    {"range": [66, 100], "color": "#dcfce7"},
                ],
                "threshold": {"line": {"color": "#0f172a", "width": 3}, "thickness": 0.75, "value": nat_pct},
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=25, r=25, t=45, b=15),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, -apple-system, sans-serif"),
    )
    return fig


def chart_multi_state_predictions(grid_df: pd.DataFrame, selected_state: str) -> go.Figure:
    """Compare expected monthly pay for entered worker across major Indian states."""
    fig = go.Figure()
    profiles = [
        ("Rural Male", PALETTE["sky"]),
        ("Urban Female", PALETTE["orange"]),
        ("Urban Male", PALETTE["navy"]),
    ]
    for col_name, color in profiles:
        if col_name in grid_df.columns:
            fig.add_trace(
                go.Bar(
                    x=grid_df[col_name],
                    y=[f"★ {s}" if s == selected_state else s for s in grid_df.index],
                    orientation="h",
                    name=col_name,
                    marker_color=color,
                    text=[f"₹{int(v):,}" for v in grid_df[col_name]],
                    textposition="outside",
                )
            )
    max_x = max(grid_df.max().max() * 1.18, 25000) if len(grid_df) else 40000
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=1.08, x=0))
    fig.update_xaxes(title_text="Expected Monthly Salary (INR)", range=[0, max_x])
    return _style(fig, "What This Exact Profile Earns Across India (★ = Selected State)", height=500, show_legend=True)


def chart_feature_importance(group_imp_df: pd.DataFrame) -> go.Figure:
    """Model driver importance bar chart."""
    fig = go.Figure(
        go.Bar(
            x=group_imp_df["R2_Drop"],
            y=group_imp_df["Feature_Group"],
            orientation="h",
            marker_color=PALETTE["blue"],
            text=[f"{v:.3f}" for v in group_imp_df["R2_Drop"]],
            textposition="outside",
        )
    )
    fig.update_xaxes(title_text="Predictive Importance (Test R² Drop)", range=[0, 0.70])
    return _style(fig, "Factors Driving Predictions Most", height=340, show_legend=False)


def chart_decile_calibration(decile_df: pd.DataFrame) -> go.Figure:
    """Actual vs predicted calibration curve across 10 wage brackets."""
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=decile_df["Decile"],
            y=decile_df["Actual_INR"],
            mode="lines+markers",
            name="Actual Median",
            line=dict(color=PALETTE["navy"], width=3),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=decile_df["Decile"],
            y=decile_df["Pred_INR"],
            mode="lines+markers",
            name="Model Predicted",
            line=dict(color=PALETTE["amber"], width=2.8, dash="dash"),
        )
    )
    fig.update_xaxes(title_text="Salary Bracket (Lowest 10% to Top 10%)")
    fig.update_yaxes(title_text="Median Hourly Wage (INR/hr)")
    fig.update_layout(legend=dict(orientation="h", y=1.10, x=0))
    return _style(fig, "Model Accuracy Across Wage Brackets", height=340, show_legend=True)
