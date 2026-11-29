"""Clean 6-page executive Streamlit + Plotly dashboard using st.navigation."""

import pandas as pd
import streamlit as st

from dashboard.charts import (
    chart_career_heatmap_and_gender,
    chart_decile_calibration,
    chart_degree_sector_heatmap,
    chart_education_lollipop,
    chart_education_treemap,
    chart_feature_importance,
    chart_five_year_slope,
    chart_gender_box_spread,
    chart_gender_education_dumbbell,
    chart_india_choropleth,
    chart_inflation_shaded_area,
    chart_key_wage_gaps_dumbbell,
    chart_multi_state_predictions,
    chart_overtime_and_schedule,
    chart_percentile_gauge,
    chart_state_lollipop,
    chart_workforce_donut,
)
from dashboard.config import EDU_ORDER, STATE_COORDS
from dashboard.data_loader import (
    build_state_comparison,
    compute_state_summary,
    load_clean_data,
    load_india_geojson,
    load_model_bundle,
    predict_batch_profiles,
)

st.set_page_config(
    page_title="India Wage & Salary Analytics (2021–2025)",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _inject_css() -> None:
    """Apply clean SaaS-style executive card styling and compact top spacing."""
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2rem;
            max-width: 1380px;
        }
        div[data-testid="stMetric"] {
            background-color: #ffffff;
            border: 1px solid #e2e8f0;
            padding: 0.9rem 1.05rem;
            border-radius: 10px;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.03);
        }
        .section-caption {
            color: #475569;
            font-size: 0.94rem;
            margin-top: -0.4rem;
            margin-bottom: 0.9rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _reset_filters() -> None:
    """Reset shared data filters cleanly back to national defaults."""
    st.session_state["f_years"] = [2021, 2022, 2023, 2024, 2025]
    st.session_state["f_states"] = []
    st.session_state["f_sector"] = "All"
    st.session_state["f_gender"] = "All"
    st.session_state["f_edu"] = []


def _get_filtered_data(df_all: pd.DataFrame) -> pd.DataFrame:
    """Render shared top filter popover cleanly and return active data slice."""
    all_years = sorted(df_all["Year"].unique().tolist())
    all_states = sorted(df_all["State"].astype(str).unique().tolist())
    avail_edu = [e for e in EDU_ORDER if e in df_all["Education"].unique()]

    if "f_years" not in st.session_state:
        _reset_filters()

    col_title, col_filter = st.columns([3.4, 1.0])
    with col_title:
        st.title("India Salary & Wage Analytics")
    with col_filter:
        st.write("")
        with st.popover("Filter Data", use_container_width=True):
            sel_years = st.multiselect("Survey Years", all_years, key="f_years")
            sel_states = st.multiselect("States / UTs", all_states, key="f_states")
            sel_sector = st.radio("Sector", ["All", "Urban", "Rural"], horizontal=True, key="f_sector")
            sel_gender = st.radio("Gender", ["All", "Male", "Female"], horizontal=True, key="f_gender")
            sel_edu = st.multiselect("Education", avail_edu, key="f_edu")
            st.button("Reset to All India", on_click=_reset_filters, use_container_width=True)

    mask = pd.Series(True, index=df_all.index)
    if sel_years:
        mask &= df_all["Year"].isin(sel_years)
    if sel_states:
        mask &= df_all["State"].isin(sel_states)
    if sel_sector != "All":
        mask &= df_all["Sector"] == sel_sector
    if sel_gender != "All":
        mask &= df_all["Gender"] == sel_gender
    if sel_edu:
        mask &= df_all["Education"].isin(sel_edu)

    filtered = df_all.loc[mask]
    if len(filtered) == 0:
        st.warning("No workers match these filters. Open 'Filter Data' and click 'Reset to All India'.")
        st.stop()
    return filtered


def _render_kpi_strip(df: pd.DataFrame) -> None:
    """Render 4 clean headline KPIs."""
    c1, c2, c3, c4 = st.columns(4)
    med_mo = float(df["Monthly_Salary"].median())
    med_hr = float(df["Real_Hourly_Wage"].median())

    m_s = df.loc[df["Gender"] == "Male", "Real_Hourly_Wage"]
    f_s = df.loc[df["Gender"] == "Female", "Real_Hourly_Wage"]
    gap_txt = f"{(1 - f_s.median() / m_s.median()) * 100:.1f}%" if len(m_s) and len(f_s) and m_s.median() > 0 else "—"

    u_s = df.loc[df["Sector"] == "Urban", "Real_Hourly_Wage"]
    r_s = df.loc[df["Sector"] == "Rural", "Real_Hourly_Wage"]
    urb_txt = f"+{(u_s.median() / r_s.median() - 1) * 100:.1f}%" if len(u_s) and len(r_s) and r_s.median() > 0 else "—"

    c1.metric("Active Workers", f"{len(df):,}", f"{df['Weekly_Hours'].median():.0f} hrs/wk median")
    c2.metric("Median Monthly Pay", f"₹{med_mo:,.0f}", f"₹{med_hr:.1f}/hr (2021 base)")
    c3.metric("Gender Pay Gap", gap_txt, "Female vs Male hourly pay")
    c4.metric("Urban City Bonus", urb_txt, "Urban vs Rural hourly pay")


def page_overview() -> None:
    """Executive overview summarizing all solved research questions across distinct chart types."""
    df = _get_filtered_data(load_clean_data())
    st.markdown("<p class='section-caption'>Executive Summary across 2021–2025 MoSPI Labour Survey records. Use the left menu to explore any topic deeply.</p>", unsafe_allow_html=True)
    _render_kpi_strip(df)

    st.write("")
    r1_l, r1_r = st.columns([0.92, 1.08])
    with r1_l:
        st.plotly_chart(chart_workforce_donut(df), use_container_width=True, key="ov_donut")
    with r1_r:
        st.plotly_chart(chart_key_wage_gaps_dumbbell(df), use_container_width=True, key="ov_dumbbell")

    r2_l, r2_r = st.columns([1.05, 0.95])
    with r2_l:
        st.plotly_chart(chart_degree_sector_heatmap(df), use_container_width=True, key="ov_heatmap")
    with r2_r:
        st.plotly_chart(chart_inflation_shaded_area(df, use_monthly=True), use_container_width=True, key="ov_inflation")


def page_gender_gap() -> None:
    """Question 1: Deep Male vs Female wage disparity analysis."""
    df = _get_filtered_data(load_clean_data())
    st.subheader("Gender Pay Comparison (Male vs Female)")
    st.markdown("<p class='section-caption'>Comparing hourly pay fairly across genders, locations, and education degrees.</p>", unsafe_allow_html=True)

    m_s = df.loc[df["Gender"] == "Male"]
    f_s = df.loc[df["Gender"] == "Female"]
    k1, k2, k3 = st.columns(3)
    k1.metric("Male Median Pay", f"₹{m_s['Real_Hourly_Wage'].median():.1f}/hr" if len(m_s) else "—", f"₹{int(m_s['Monthly_Salary'].median()):,}/mo • {m_s['Weekly_Hours'].mean():.1f}h/wk" if len(m_s) else "")
    k2.metric("Female Median Pay", f"₹{f_s['Real_Hourly_Wage'].median():.1f}/hr" if len(f_s) else "—", f"₹{int(f_s['Monthly_Salary'].median()):,}/mo • {f_s['Weekly_Hours'].mean():.1f}h/wk" if len(f_s) else "")
    gap_pct = (1 - f_s["Real_Hourly_Wage"].median() / m_s["Real_Hourly_Wage"].median()) * 100 if len(m_s) and len(f_s) and m_s["Real_Hourly_Wage"].median() > 0 else None
    k3.metric("Hourly Gender Gap", f"{gap_pct:.1f}%" if gap_pct is not None else "—", "Persists across every degree tier")

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_gender_box_spread(df), use_container_width=True, key="gen_box")
    with c2:
        st.plotly_chart(chart_gender_education_dumbbell(df), use_container_width=True, key="gen_dumb")


def page_education_career() -> None:
    """Questions 2 & 4: Education wage ladder, workforce footprint, and career growth."""
    df = _get_filtered_data(load_clean_data())
    st.subheader("Education Premium & Career Growth")
    st.markdown("<p class='section-caption'>How formal qualifications drive starting pay and unlock steep career wage growth.</p>", unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(chart_education_lollipop(df), use_container_width=True, key="edu_lolli")
    with c2:
        st.plotly_chart(chart_education_treemap(df), use_container_width=True, key="edu_tree")

    st.divider()
    fig_heat, fig_gen = chart_career_heatmap_and_gender(df)
    b1, b2 = st.columns(2)
    with b1:
        st.plotly_chart(fig_heat, use_container_width=True, key="car_heat")
    with b2:
        st.plotly_chart(fig_gen, use_container_width=True, key="car_gen")


def page_geography_map() -> None:
    """Question 3: Dedicated filled-polygon 36-State India Choropleth Map & State lookup."""
    df = _get_filtered_data(load_clean_data())
    geojson = load_india_geojson()
    state_df = compute_state_summary(df)

    st.subheader("India Geography & State-by-State Map")
    st.markdown("<p class='section-caption'>Interactive 36-State & UT Choropleth Map comparing regional wages and gender gaps across India.</p>", unsafe_allow_html=True)

    c_ctrl1, c_ctrl2 = st.columns([1.4, 1.0])
    with c_ctrl1:
        map_metric = st.radio(
            "Map Metric",
            ["Median Monthly Salary (₹)", "Median Hourly Wage (₹/hr)", "Gender Pay Gap (%)"],
            horizontal=True,
            key="geo_metric",
        )
    with c_ctrl2:
        rank_mode = st.radio(
            "Ranking View",
            ["Top 10 Highest", "Bottom 10"],
            horizontal=True,
            key="geo_rank",
        )

    metric_key = {
        "Median Monthly Salary (₹)": "Median_Monthly_INR",
        "Median Hourly Wage (₹/hr)": "Median_Hourly_INR",
        "Gender Pay Gap (%)": "Gender_Gap_Pct",
    }.get(map_metric, "Median_Monthly_INR")

    m1, m2 = st.columns([1.32, 0.98])
    with m1:
        st.plotly_chart(chart_india_choropleth(state_df, geojson, metric=metric_key), use_container_width=True, key="geo_choro")
    with m2:
        st.plotly_chart(chart_state_lollipop(state_df, mode=rank_mode or "Top 10 Highest", metric=metric_key), use_container_width=True, key="geo_lolli")

    st.divider()
    search_q = st.text_input("Search State / UT", placeholder="Filter table (e.g., Gujarat, Maharashtra, Delhi)...", key="geo_search")
    view_df = state_df if not search_q else state_df[state_df["State"].str.contains(search_q, case=False, na=False)]
    show_cols = ["State", "Workers", "Median_Monthly_INR", "Median_Hourly_INR", "Male_Hourly_INR", "Female_Hourly_INR", "Gender_Gap_Pct", "Urban_Share_Pct"]
    clean_tbl = view_df[[c for c in show_cols if c in view_df.columns]].round(1).rename(
        columns={
            "Median_Monthly_INR": "Median Monthly (₹)",
            "Median_Hourly_INR": "Median Hourly (₹/hr)",
            "Male_Hourly_INR": "Male (₹/hr)",
            "Female_Hourly_INR": "Female (₹/hr)",
            "Gender_Gap_Pct": "Gender Gap (%)",
            "Urban_Share_Pct": "Urban Share (%)",
        }
    )
    st.dataframe(clean_tbl, use_container_width=True, hide_index=True)
    st.download_button(
        "Download State Report (CSV)",
        data=clean_tbl.to_csv(index=False).encode("utf-8"),
        file_name="india_state_wage_report.csv",
        mime="text/csv",
        key="dl_geo_csv",
    )


def page_hours_inflation() -> None:
    """Question 5: Work schedule overtime paradox and 5-year inflation impact."""
    df = _get_filtered_data(load_clean_data())
    st.subheader("Work Hours & 5-Year Inflation Impact")
    st.markdown("<p class='section-caption'>Why standard 35–48 hr salaried jobs out-earn 60+ hr shift overtime, and how inflation eroded 2021–2025 pay.</p>", unsafe_allow_html=True)

    fig_hr, fig_day = chart_overtime_and_schedule(df)
    h1, h2 = st.columns(2)
    with h1:
        st.plotly_chart(fig_hr, use_container_width=True, key="hr_tier")
    with h2:
        st.plotly_chart(fig_day, use_container_width=True, key="hr_daily")

    st.divider()
    inf_mode = st.radio("Inflation Scale", ["Monthly Paycheck (₹/mo)", "Hourly Wage (₹/hr)"], horizontal=True, key="hi_scale")
    t1, t2 = st.columns(2)
    with t1:
        st.plotly_chart(chart_inflation_shaded_area(df, use_monthly=(inf_mode != "Hourly Wage (₹/hr)")), use_container_width=True, key="hi_area")
    with t2:
        st.plotly_chart(chart_five_year_slope(df), use_container_width=True, key="hi_slope")


def page_salary_predictor() -> None:
    """Question 6: Clean interactive salary predictor + multi-state comparison."""
    bundle = load_model_bundle()
    st.title("Salary Predictor")
    st.markdown("<p class='section-caption'>Estimate expected monthly and hourly wages for any location and worker profile in India.</p>", unsafe_allow_html=True)

    all_states = sorted(STATE_COORDS.keys())
    in_col, out_col = st.columns([0.95, 1.25], gap="large")

    with in_col:
        st_in = st.selectbox("State / Union Territory", all_states, index=all_states.index("Gujarat"), key="pr_state")
        sec_in = st.radio("Work Sector", ["Urban", "Rural"], horizontal=True, key="pr_sector")
        gen_in = st.radio("Gender", ["Male", "Female"], horizontal=True, key="pr_gender")
        edu_in = st.selectbox("Education Qualification", EDU_ORDER, index=EDU_ORDER.index("Graduate"), key="pr_edu")
        age_in = st.slider("Age (Years)", 18, 65, 28, key="pr_age")
        hrs_in = st.slider("Weekly Work Hours", 10, 80, 48, key="pr_hours")
        yr_in = st.select_slider("Price Year", options=[2021, 2022, 2023, 2024, 2025], value=2025, key="pr_year")

    base_prof = {
        "Label": "Your Profile",
        "state": st_in,
        "sector": sec_in,
        "gender": gen_in,
        "age": age_in,
        "education": edu_in,
        "weekly_hours": hrs_in,
        "year": yr_in,
    }
    opp_gender = "Female" if gen_in == "Male" else "Male"
    opp_sector = "Rural" if sec_in == "Urban" else "Urban"
    next_edu = EDU_ORDER[min(EDU_ORDER.index(edu_in) + 1, len(EDU_ORDER) - 1)]

    whatif_inputs = [
        base_prof,
        {**base_prof, "Label": f"If {opp_gender}", "gender": opp_gender},
        {**base_prof, "Label": f"If {opp_sector}", "sector": opp_sector},
    ]
    if next_edu != edu_in:
        whatif_inputs.append({**base_prof, "Label": f"If {next_edu}", "education": next_edu})

    preds = predict_batch_profiles(bundle, whatif_inputs)
    res = preds[0]

    with out_col:
        k1, k2 = st.columns(2)
        k1.metric(f"Expected Monthly Pay ({yr_in})", f"₹{res['Expected_Monthly_INR']:,}", f"₹{res['Expected_Hourly_INR']:.1f} / hour")
        k2.metric(f"{st_in} State Median", f"₹{res['State_Median_Monthly_INR']:,}", f"{res['Vs_State_Median_Pct']:+.1f}% vs state median")

        st.plotly_chart(chart_percentile_gauge(res["National_Percentile"]), use_container_width=True, key="pr_gauge")

        whatif_df = pd.DataFrame(preds)[
            ["Label", "Expected_Hourly_INR", "Expected_Monthly_INR", "National_Percentile"]
        ].rename(
            columns={
                "Label": "Scenario",
                "Expected_Hourly_INR": "Hourly (₹)",
                "Expected_Monthly_INR": "Monthly (₹)",
                "National_Percentile": "National %ile",
            }
        )
        st.dataframe(whatif_df, use_container_width=True, hide_index=True)

    st.divider()
    state_grid = build_state_comparison(bundle, st_in, age_in, edu_in, hrs_in, yr_in)
    st.plotly_chart(chart_multi_state_predictions(state_grid, st_in), use_container_width=True, key="pr_states")

    with st.expander("Model Calibration & Accuracy Diagnostics"):
        d1, d2 = st.columns(2)
        with d1:
            st.plotly_chart(chart_feature_importance(bundle["group_imp_df"]), use_container_width=True, key="pr_imp")
        with d2:
            st.plotly_chart(chart_decile_calibration(bundle["decile_df"]), use_container_width=True, key="pr_cal")
        st.dataframe(bundle["benchmark_df"], use_container_width=True, hide_index=True)


def main() -> None:
    """Configure sidebar navigation across the 6 clean pages."""
    _inject_css()
    pg = st.navigation(
        [
            st.Page(page_overview, title="Executive Overview", icon="📊", default=True),
            st.Page(page_gender_gap, title="Gender Pay Gap", icon="⚖️"),
            st.Page(page_education_career, title="Education & Career", icon="🎓"),
            st.Page(page_geography_map, title="India Map & States", icon="🗺️"),
            st.Page(page_hours_inflation, title="Work Hours & Inflation", icon="⏳"),
            st.Page(page_salary_predictor, title="Salary Predictor", icon="💰"),
        ]
    )
    with st.sidebar:
        st.caption("MoSPI PLFS Data • 2021–2025 • 290,952 Active Workers")
    pg.run()


if __name__ == "__main__":
    main()
