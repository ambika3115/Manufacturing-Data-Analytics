"""Streamlit dashboard: production KPIs, OEE, downtime, anomalies & actionable insights."""
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.database import get_engine

st.set_page_config(page_title="Manufacturing Analytics & Anomaly Detection", layout="wide")
st.title("🏭 Manufacturing Analytics & Anomaly Detection")
st.caption("Synthetic manufacturing dataset modelled on UCI AI4I 2020 Predictive Maintenance (10 machines · 90 days · 3 shifts/day).")

SHIFT_LABELS = {
    "A": "Shift A (00:00–08:00 Night)",
    "B": "Shift B (08:00–16:00 Day)",
    "C": "Shift C (16:00–24:00 Swing)",
}


@st.cache_data(ttl=300)
def load():
    e = get_engine()
    machines_df = pd.read_sql("SELECT * FROM dim_machine", e)
    prod = pd.read_sql("SELECT * FROM production_summary", e, parse_dates=["date"])
    sens = pd.read_sql("SELECT * FROM sensor_readings", e, parse_dates=["timestamp"])
    prod = prod.merge(machines_df, on="machine_id", how="left")
    sens = sens.merge(machines_df, on="machine_id", how="left")
    sens["shift"] = pd.cut(
        sens["timestamp"].dt.hour, [-1, 7, 15, 23], labels=["A", "B", "C"]
    ).astype(str)
    return prod, sens, machines_df


def classify_anomaly_cause(df: pd.DataFrame) -> pd.Series:
    """Tag each reading with its dominant physical anomaly driver."""
    overheat = (df["temp_diff_k"] > 14.0) | (df["process_temp_k"] > 318.0)
    overload = (df["torque_nm"] > 58.0) & (df["rot_speed_rpm"] < 1380.0)
    wear_spike = (df["tool_wear_min"] > 215.0) | (df["rot_speed_rpm"] > 2100.0)
    return np.select(
        [overheat & ~overload, overload, wear_spike],
        ["Overheating (High ΔT)", "Torque Overload (Low RPM)", "Tool Wear / Overspeed"],
        default="Combined / Drift",
    )


prod, sens, machines_df = load()

# ---------- sidebar filters ----------
st.sidebar.header("Filters")
machines = sorted(prod["machine_id"].unique())
sel_machines = st.sidebar.multiselect("Machines", machines, default=machines)
shifts = ["A", "B", "C"]
sel_shifts = st.sidebar.multiselect(
    "Shifts", shifts, default=shifts, format_func=lambda x: SHIFT_LABELS.get(x, x)
)
d0, d1 = prod["date"].min().date(), prod["date"].max().date()
dr = st.sidebar.date_input("Date range", (d0, d1), min_value=d0, max_value=d1)
if len(dr) == 2:
    start, end = pd.Timestamp(dr[0]), pd.Timestamp(dr[1])
else:
    start, end = pd.Timestamp(d0), pd.Timestamp(d1)

p = prod[
    prod["machine_id"].isin(sel_machines)
    & prod["shift"].isin(sel_shifts)
    & prod["date"].between(start, end)
].copy()
s = sens[
    sens["machine_id"].isin(sel_machines)
    & sens["shift"].isin(sel_shifts)
    & sens["timestamp"].between(start, end + pd.Timedelta(days=1))
].copy()

if p.empty or s.empty:
    st.warning("No data matches the selected filters. Adjust your sidebar selection.")
    st.stop()

s["root_cause"] = classify_anomaly_cause(s)

# ---------- Aggregate KPIs ----------
units = int(p.units_produced.sum())
defects = int(p.defective_units.sum())
good_units = int(p.good_units.sum())
planned_min = float(p.planned_minutes.sum())
downtime_min = float(p.downtime_minutes.sum())

defect_rate_pct = 100.0 * defects / max(units, 1)
yield_pct = 100.0 * good_units / max(units, 1)
availability_pct = 100.0 * (1.0 - downtime_min / max(planned_min, 1.0))
oee_pct = (availability_pct / 100.0) * (yield_pct / 100.0) * 100.0

n_anom = int(s.is_anomaly.sum())
anom_pct = 100.0 * s.is_anomaly.mean()
n_fail = int(s.machine_failure.sum())
caught_fail = int(((s.is_anomaly == 1) & (s.machine_failure == 1)).sum())
fail_recall_pct = 100.0 * caught_fail / max(n_fail, 1)

k = st.columns(6)
k[0].metric("Units Produced", f"{units:,}", f"{good_units:,} good units")
k[1].metric("Defect Rate", f"{defect_rate_pct:.2f}%", f"{defects:,} defective", delta_color="inverse")
k[2].metric("First-Pass Yield", f"{yield_pct:.2f}%", f"{yield_pct - 97.0:+.2f}% vs 97% target")
k[3].metric("Availability", f"{availability_pct:.2f}%", f"{downtime_min / 60:,.1f} hrs downtime")
k[4].metric("Est. OEE", f"{oee_pct:.2f}%", "Availability × Yield")
k[5].metric("Anomalies Flagged", f"{n_anom:,} ({anom_pct:.2f}%)", f"Caught {caught_fail}/{n_fail} failures ({fail_recall_pct:.1f}%)")

# ---------- Automated Executive Insights ----------
bym_ins = p.groupby("machine_id").agg(
    units=("units_produced", "sum"),
    defects=("defective_units", "sum"),
    good=("good_units", "sum"),
    planned=("planned_minutes", "sum"),
    downtime=("downtime_minutes", "sum"),
).reset_index()
bym_ins["defect_rate_pct"] = 100.0 * bym_ins["defects"] / bym_ins["units"].clip(lower=1)
bym_ins["yield_pct"] = 100.0 * bym_ins["good"] / bym_ins["units"].clip(lower=1)
bym_ins["availability_pct"] = 100.0 * (1.0 - bym_ins["downtime"] / bym_ins["planned"].clip(lower=1))
bym_ins["oee_pct"] = bym_ins["availability_pct"] * bym_ins["yield_pct"] / 100.0

worst_m = bym_ins.loc[bym_ins["defect_rate_pct"].idxmax()]
best_m = bym_ins.loc[bym_ins["defect_rate_pct"].idxmin()]
shift_ins = p.groupby("shift").agg(
    units=("units_produced", "sum"),
    defects=("defective_units", "sum"),
    downtime=("downtime_minutes", "sum"),
).reset_index()
shift_ins["defect_rate_pct"] = 100.0 * shift_ins["defects"] / shift_ins["units"].clip(lower=1)
worst_shift = shift_ins.loc[shift_ins["defect_rate_pct"].idxmax()]
best_shift = shift_ins.loc[shift_ins["defect_rate_pct"].idxmin()]

anom_only = s[s.is_anomaly == 1]
top_cause = anom_only["root_cause"].value_counts().index[0] if len(anom_only) else "N/A"
top_cause_pct = 100.0 * anom_only["root_cause"].value_counts().iloc[0] / len(anom_only) if len(anom_only) else 0.0

high_wear_fail = 100.0 * s.loc[s["tool_wear_min"] > 200, "machine_failure"].mean() if (s["tool_wear_min"] > 200).any() else 0.0
low_wear_fail = 100.0 * s.loc[s["tool_wear_min"] <= 200, "machine_failure"].mean() if (s["tool_wear_min"] <= 200).any() else 0.0
wear_ratio = high_wear_fail / max(low_wear_fail, 0.01)

with st.expander("💡 Key Operational Insights (Auto-Generated from Current Selection)", expanded=True):
    st.markdown(
        f"""
- **Critical Bottleneck Machine — `{worst_m['machine_id']}`:** Highest defect rate at **{worst_m['defect_rate_pct']:.2f}%** (Yield **{worst_m['yield_pct']:.2f}%**, OEE **{worst_m['oee_pct']:.2f}%**, Downtime **{worst_m['downtime']/60:.1f} hrs**) — **{worst_m['defect_rate_pct']/max(best_m['defect_rate_pct'], 0.01):.1f}×** the defect rate of top performer **`{best_m['machine_id']}`** (**{best_m['defect_rate_pct']:.2f}%** defects, **{best_m['yield_pct']:.2f}%** yield).
- **Shift Performance Gap:** **Shift {worst_shift['shift']}** averages **{worst_shift['defect_rate_pct']:.2f}%** defect rate vs **Shift {best_shift['shift']}** at **{best_shift['defect_rate_pct']:.2f}%** (**{worst_shift['defect_rate_pct'] - best_shift['defect_rate_pct']:+.2f} pp** difference).
- **Tool Wear Failure Cliff:** Beyond **200 min** tool wear, machine failure rate jumps from **{low_wear_fail:.2f}%** to **{high_wear_fail:.2f}%** (**{wear_ratio:.1f}× higher risk**) — replacing tools at ~190 min prevents most wear-induced failures.
- **Top Anomaly Driver:** **{top_cause}** accounts for **{top_cause_pct:.1f}%** of flagged anomalies; Isolation Forest captures **{fail_recall_pct:.1f}%** ({caught_fail} of {n_fail}) of all machine failures.
"""
    )

tab1, tab2, tab3 = st.tabs(["📦 Production & Quality (%)", "⏱️ Downtime & OEE", "🚨 Anomalies & Root Cause"])

# ==============================================================================
# TAB 1: PRODUCTION & QUALITY
# ==============================================================================
with tab1:
    view_mode = st.radio(
        "Time-series granularity",
        ["Daily + 7-Day Moving Avg", "Weekly Summary"],
        horizontal=True,
    )

    daily = p.groupby("date").agg(
        units=("units_produced", "sum"),
        good=("good_units", "sum"),
        defects=("defective_units", "sum"),
    ).reset_index().sort_values("date")
    daily["defect_rate_pct"] = 100.0 * daily["defects"] / daily["units"].clip(lower=1)
    daily["yield_pct"] = 100.0 * daily["good"] / daily["units"].clip(lower=1)
    daily["units_ma7"] = daily["units"].rolling(7, min_periods=1).mean()
    daily["defect_ma7"] = daily["defect_rate_pct"].rolling(7, min_periods=1).mean()
    daily["yield_ma7"] = daily["yield_pct"].rolling(7, min_periods=1).mean()

    c1, c2 = st.columns(2)
    if view_mode == "Daily + 7-Day Moving Avg":
        fig_prod = go.Figure()
        fig_prod.add_trace(go.Scatter(
            x=daily["date"], y=daily["units"], mode="lines",
            name="Daily Units", line=dict(color="#93c5fd", width=1.5),
            fill="tozeroy", fillcolor="rgba(59, 130, 246, 0.12)",
            hovertemplate="Date: %{x}<br>Units: %{y:,.0f}<extra></extra>",
        ))
        fig_prod.add_trace(go.Scatter(
            x=daily["date"], y=daily["units_ma7"], mode="lines",
            name="7-Day Avg", line=dict(color="#1d4ed8", width=3),
            hovertemplate="7-Day Avg: %{y:,.0f} units<extra></extra>",
        ))
        fig_prod.update_layout(
            title="Production Output Trend (Daily vs 7-Day Moving Avg)",
            yaxis_title="Units Produced", xaxis_title="Date",
            legend=dict(orientation="h", y=1.08),
            yaxis=dict(rangemode="tozero"),
        )
        c1.plotly_chart(fig_prod, width="stretch")

        fig_qual = go.Figure()
        fig_qual.add_trace(go.Scatter(
            x=daily["date"], y=daily["defect_rate_pct"], mode="lines",
            name="Daily Defect %", line=dict(color="#fca5a5", width=1.5),
            hovertemplate="Date: %{x}<br>Defect Rate: %{y:.2f}%<extra></extra>",
        ))
        fig_qual.add_trace(go.Scatter(
            x=daily["date"], y=daily["defect_ma7"], mode="lines",
            name="7-Day Avg Defect %", line=dict(color="#dc2626", width=3),
            hovertemplate="7-Day Avg Defect: %{y:.2f}%<extra></extra>",
        ))
        fig_qual.add_hline(y=3.0, line_dash="dash", line_color="#6b7280", annotation_text="3.0% SLA Limit")
        fig_qual.update_layout(
            title="Daily Defect Rate (%) Trend",
            yaxis_title="Defect Rate (%)", xaxis_title="Date",
            yaxis=dict(ticksuffix="%", rangemode="tozero"),
            legend=dict(orientation="h", y=1.08),
        )
        c2.plotly_chart(fig_qual, width="stretch")
    else:
        weekly = daily.set_index("date").resample("W-MON").agg(
            units=("units", "sum"), good=("good", "sum"), defects=("defects", "sum")
        ).reset_index()
        weekly["defect_rate_pct"] = 100.0 * weekly["defects"] / weekly["units"].clip(lower=1)
        weekly["yield_pct"] = 100.0 * weekly["good"] / weekly["units"].clip(lower=1)

        fig_wprod = px.bar(
            weekly, x="date", y="units", text="units",
            title="Weekly Production Volume (Units)",
        )
        fig_wprod.update_traces(texttemplate="%{text:,.0f}", textposition="outside", marker_color="#2563eb")
        fig_wprod.update_layout(yaxis_title="Units Produced", xaxis_title="Week Starting")
        c1.plotly_chart(fig_wprod, width="stretch")

        fig_wdef = px.bar(
            weekly, x="date", y="defect_rate_pct", text="defect_rate_pct",
            title="Weekly Defect Rate (%)", color="defect_rate_pct",
            color_continuous_scale="Reds",
        )
        fig_wdef.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
        fig_wdef.add_hline(y=3.0, line_dash="dash", line_color="#6b7280", annotation_text="3.0% SLA Limit")
        fig_wdef.update_layout(yaxis=dict(ticksuffix="%", title="Defect Rate (%)"), xaxis_title="Week Starting")
        c2.plotly_chart(fig_wdef, width="stretch")

    # Machine comparison with % labels & zoomed yield axis
    bym = bym_ins.merge(machines_df, on="machine_id", how="left")
    bym["label"] = bym["machine_id"] + " (" + bym["product_type"].fillna("?") + ")"
    bym_def_sorted = bym.sort_values("defect_rate_pct", ascending=False)
    bym_yld_sorted = bym.sort_values("yield_pct", ascending=True)

    c3, c4 = st.columns(2)
    fig_mdef = px.bar(
        bym_def_sorted, x="label", y="defect_rate_pct", text="defect_rate_pct",
        color="defect_rate_pct", color_continuous_scale="Reds",
        title="Defect Rate by Machine (%) — Worst to Best",
        hover_data={"units": ":,", "defects": ":,", "oee_pct": ":.2f"},
    )
    fig_mdef.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_mdef.add_hline(
        y=defect_rate_pct, line_dash="dash", line_color="#374151",
        annotation_text=f"Fleet Avg: {defect_rate_pct:.2f}%",
    )
    fig_mdef.update_layout(
        xaxis_title="Machine (Product Type)",
        yaxis=dict(title="Defect Rate (%)", ticksuffix="%", range=[0, bym_def_sorted["defect_rate_pct"].max() * 1.18]),
        coloraxis_showscale=False,
    )
    c3.plotly_chart(fig_mdef, width="stretch")

    ymin = max(0.0, bym_yld_sorted["yield_pct"].min() - 1.5)
    fig_myld = px.bar(
        bym_yld_sorted, x="label", y="yield_pct", text="yield_pct",
        color="yield_pct", color_continuous_scale="Greens",
        title="First-Pass Yield by Machine (%) — Zoomed Scale",
        hover_data={"units": ":,", "good": ":,", "oee_pct": ":.2f"},
    )
    fig_myld.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_myld.add_hline(
        y=97.0, line_dash="dash", line_color="#dc2626",
        annotation_text="97.0% Target",
    )
    fig_myld.update_layout(
        xaxis_title="Machine (Product Type)",
        yaxis=dict(title="Yield (%)", ticksuffix="%", range=[ymin, 100.8]),
        coloraxis_showscale=False,
    )
    c4.plotly_chart(fig_myld, width="stretch")

    # Shift & Product Type Breakdown (%)
    c5, c6 = st.columns(2)
    sh = p.groupby("shift").agg(
        units=("units_produced", "sum"),
        defects=("defective_units", "sum"),
        good=("good_units", "sum"),
        planned=("planned_minutes", "sum"),
        downtime=("downtime_minutes", "sum"),
    ).reset_index()
    sh["defect_rate_pct"] = 100.0 * sh["defects"] / sh["units"].clip(lower=1)
    sh["yield_pct"] = 100.0 * sh["good"] / sh["units"].clip(lower=1)
    sh["availability_pct"] = 100.0 * (1.0 - sh["downtime"] / sh["planned"].clip(lower=1))
    sh["shift_name"] = sh["shift"].map(SHIFT_LABELS)

    fig_sh = px.bar(
        sh, x="shift_name", y="defect_rate_pct", text="defect_rate_pct",
        color="defect_rate_pct", color_continuous_scale="OrRd",
        title="Defect Rate by Shift (%)",
        hover_data={"yield_pct": ":.2f", "availability_pct": ":.2f", "units": ":,"},
    )
    fig_sh.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_sh.update_layout(
        xaxis_title="", coloraxis_showscale=False,
        yaxis=dict(title="Defect Rate (%)", ticksuffix="%", range=[0, sh["defect_rate_pct"].max() * 1.2]),
    )
    c5.plotly_chart(fig_sh, width="stretch")

    pt = p.groupby("product_type").agg(
        units=("units_produced", "sum"),
        defects=("defective_units", "sum"),
        good=("good_units", "sum"),
    ).reset_index()
    pt["defect_rate_pct"] = 100.0 * pt["defects"] / pt["units"].clip(lower=1)
    pt["yield_pct"] = 100.0 * pt["good"] / pt["units"].clip(lower=1)
    pt["product_label"] = pt["product_type"].map({"L": "L (Low Precision)", "M": "M (Medium)", "H": "H (High Precision)"}).fillna(pt["product_type"])

    fig_pt = px.bar(
        pt.sort_values("defect_rate_pct", ascending=False),
        x="product_label", y="defect_rate_pct", text="defect_rate_pct",
        color="defect_rate_pct", color_continuous_scale="Reds",
        title="Defect Rate by Product Complexity (%)",
        hover_data={"yield_pct": ":.2f", "units": ":,"},
    )
    fig_pt.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_pt.update_layout(
        xaxis_title="", coloraxis_showscale=False,
        yaxis=dict(title="Defect Rate (%)", ticksuffix="%", range=[0, pt["defect_rate_pct"].max() * 1.2]),
    )
    c6.plotly_chart(fig_pt, width="stretch")


# ==============================================================================
# TAB 2: DOWNTIME & OEE
# ==============================================================================
with tab2:
    # Machine Health Scorecard Table
    sens_m = s.groupby("machine_id").agg(
        readings=("reading_id", "count"),
        failures=("machine_failure", "sum"),
        anomalies=("is_anomaly", "sum"),
    ).reset_index()
    sens_m["failure_rate_pct"] = 100.0 * sens_m["failures"] / sens_m["readings"].clip(lower=1)
    sens_m["anomaly_rate_pct"] = 100.0 * sens_m["anomalies"] / sens_m["readings"].clip(lower=1)

    scorecard = bym_ins.merge(machines_df, on="machine_id", how="left").merge(sens_m, on="machine_id", how="left")
    scorecard["downtime_hrs"] = scorecard["downtime"] / 60.0
    scorecard["downtime_pct"] = 100.0 * scorecard["downtime"] / scorecard["planned"].clip(lower=1)
    scorecard = scorecard.sort_values("oee_pct", ascending=True)

    c1, c2 = st.columns(2)
    dm_sorted = scorecard.sort_values("downtime_hrs", ascending=False)
    fig_dm = px.bar(
        dm_sorted, x="machine_id", y="downtime_hrs",
        text=dm_sorted.apply(lambda r: f"{r['downtime_hrs']:.1f}h ({r['downtime_pct']:.1f}%)", axis=1),
        color="downtime_pct", color_continuous_scale="Oranges",
        title="Downtime by Machine (Hours & % of Planned Time)",
    )
    fig_dm.update_traces(textposition="outside")
    fig_dm.add_hline(
        y=dm_sorted["downtime_hrs"].mean(), line_dash="dash", line_color="#374151",
        annotation_text=f"Avg: {dm_sorted['downtime_hrs'].mean():.1f}h",
    )
    fig_dm.update_layout(
        xaxis_title="Machine", coloraxis_showscale=False,
        yaxis=dict(title="Downtime (hrs)", range=[0, dm_sorted["downtime_hrs"].max() * 1.18]),
    )
    c1.plotly_chart(fig_dm, width="stretch")

    dd = p.groupby("date").agg(
        downtime=("downtime_minutes", "sum"),
        planned=("planned_minutes", "sum"),
    ).reset_index().sort_values("date")
    dd["downtime_hrs"] = dd["downtime"] / 60.0
    dd["downtime_ma7"] = dd["downtime_hrs"].rolling(7, min_periods=1).mean()

    fig_dd = go.Figure()
    fig_dd.add_trace(go.Scatter(
        x=dd["date"], y=dd["downtime_hrs"], mode="lines",
        name="Daily Downtime (hrs)", line=dict(color="#fdba74", width=1.5),
        hovertemplate="Date: %{x}<br>Downtime: %{y:.1f} hrs<extra></extra>",
    ))
    fig_dd.add_trace(go.Scatter(
        x=dd["date"], y=dd["downtime_ma7"], mode="lines",
        name="7-Day Avg (hrs)", line=dict(color="#c2410c", width=3),
        hovertemplate="7-Day Avg: %{y:.1f} hrs<extra></extra>",
    ))
    fig_dd.update_layout(
        title="Daily Fleet Downtime Trend (Hours vs 7-Day Avg)",
        yaxis_title="Downtime (hrs)", xaxis_title="Date",
        legend=dict(orientation="h", y=1.08),
    )
    c2.plotly_chart(fig_dd, width="stretch")

    # OEE by Machine (%) + Shift x Machine Downtime Heatmap
    c3, c4 = st.columns(2)
    fig_oee = px.bar(
        scorecard, x="machine_id", y="oee_pct", text="oee_pct",
        color="oee_pct", color_continuous_scale="RdYlGn",
        title="Overall Equipment Effectiveness (OEE %) by Machine",
        hover_data={"availability_pct": ":.2f", "yield_pct": ":.2f", "defect_rate_pct": ":.2f"},
    )
    fig_oee.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_oee.add_hline(y=85.0, line_dash="dash", line_color="#15803d", annotation_text="85% World-Class OEE")
    fig_oee.update_layout(
        xaxis_title="Machine (Sorted Lowest to Highest OEE)", coloraxis_showscale=False,
        yaxis=dict(title="OEE (%)", ticksuffix="%", range=[max(0, scorecard["oee_pct"].min() - 4), 102]),
    )
    c3.plotly_chart(fig_oee, width="stretch")

    ds = p.groupby(["shift", "machine_id"]).agg(
        downtime=("downtime_minutes", "sum"),
        planned=("planned_minutes", "sum"),
    ).reset_index()
    ds["downtime_pct"] = 100.0 * ds["downtime"] / ds["planned"].clip(lower=1)
    piv = ds.pivot(index="shift", columns="machine_id", values="downtime_pct").fillna(0)
    fig_hm = px.imshow(
        piv, text_auto=".1f", aspect="auto", color_continuous_scale="YlOrRd",
        title="Downtime % of Planned Time: Shift × Machine",
        labels=dict(x="Machine", y="Shift", color="Downtime %"),
    )
    c4.plotly_chart(fig_hm, width="stretch")

    st.subheader("📋 Machine Health & OEE Scorecard")
    display_sc = scorecard[[
        "machine_id", "product_type", "units", "defect_rate_pct", "yield_pct",
        "availability_pct", "oee_pct", "downtime_hrs", "failures", "failure_rate_pct", "anomaly_rate_pct"
    ]].rename(columns={
        "machine_id": "Machine", "product_type": "Type", "units": "Units",
        "defect_rate_pct": "Defect %", "yield_pct": "Yield %",
        "availability_pct": "Availability %", "oee_pct": "OEE %",
        "downtime_hrs": "Downtime (hrs)", "failures": "Failures",
        "failure_rate_pct": "Failure %", "anomaly_rate_pct": "Anomaly %",
    })
    st.dataframe(
        display_sc.style.format({
            "Units": "{:,.0f}", "Defect %": "{:.2f}%", "Yield %": "{:.2f}%",
            "Availability %": "{:.2f}%", "OEE %": "{:.2f}%", "Downtime (hrs)": "{:.1f}",
            "Failures": "{:,.0f}", "Failure %": "{:.2f}%", "Anomaly %": "{:.2f}%",
        }),
        width="stretch",
        hide_index=True,
    )


# ==============================================================================
# TAB 3: ANOMALIES & ROOT CAUSE
# ==============================================================================
with tab3:
    # Row 1: Root-Cause Breakdown (%) & Tool Wear Risk Curve (%)
    c1, c2 = st.columns(2)
    if len(anom_only) > 0:
        rc = anom_only["root_cause"].value_counts().reset_index()
        rc.columns = ["root_cause", "count"]
        rc["share_pct"] = 100.0 * rc["count"] / rc["count"].sum()
        fig_rc = px.bar(
            rc, x="share_pct", y="root_cause", orientation="h", text="share_pct",
            color="share_pct", color_continuous_scale="Reds",
            title="Flagged Anomalies by Root-Cause Category (%)",
            hover_data={"count": ":,"},
        )
        fig_rc.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig_rc.update_layout(
            yaxis_title="", coloraxis_showscale=False,
            xaxis=dict(title="Share of Anomalies (%)", ticksuffix="%", range=[0, rc["share_pct"].max() * 1.2]),
        )
        c1.plotly_chart(fig_rc, width="stretch")

    wear_bins = pd.cut(s["tool_wear_min"], bins=[0, 50, 100, 150, 200, 240, 400],
                       labels=["0–50", "50–100", "100–150", "150–200", "200–240", "240+"])
    wb = s.groupby(wear_bins, observed=False).agg(
        readings=("reading_id", "count"),
        fail_pct=("machine_failure", lambda x: 100.0 * x.mean()),
        anom_pct=("is_anomaly", lambda x: 100.0 * x.mean()),
    ).reset_index()
    wb.columns = ["wear_bin", "readings", "Failure Rate (%)", "Anomaly Rate (%)"]
    wb_melt = wb.melt(id_vars=["wear_bin", "readings"], value_vars=["Failure Rate (%)", "Anomaly Rate (%)"],
                      var_name="Metric", value_name="Rate (%)")
    fig_wb = px.bar(
        wb_melt, x="wear_bin", y="Rate (%)", color="Metric", barmode="group", text="Rate (%)",
        color_discrete_map={"Failure Rate (%)": "#dc2626", "Anomaly Rate (%)": "#f59e0b"},
        title="Tool Wear Threshold Insight: Failure & Anomaly Rate (%)",
    )
    fig_wb.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig_wb.update_layout(
        xaxis_title="Tool Wear Bucket (min)",
        yaxis=dict(title="Rate (%)", ticksuffix="%", range=[0, wb_melt["Rate (%)"].max() * 1.22]),
        legend=dict(orientation="h", y=1.08),
    )
    c2.plotly_chart(fig_wb, width="stretch")

    # Row 2: Scatter plots showing Normal vs Anomaly + Actual Failures
    s_plot = s.copy()
    s_plot["status"] = np.where(
        (s_plot.is_anomaly == 1) & (s_plot.machine_failure == 1), "Anomaly + Failure",
        np.where(s_plot.is_anomaly == 1, "Anomaly (No Failure)",
                 np.where(s_plot.machine_failure == 1, "Missed Failure", "Normal"))
    )
    normal_sample = s_plot[s_plot.status == "Normal"].sample(
        min(3500, (s_plot.status == "Normal").sum()), random_state=1
    )
    sample = pd.concat([s_plot[s_plot.status != "Normal"], normal_sample])
    color_map = {
        "Normal": "#cbd5e1",
        "Anomaly (No Failure)": "#f59e0b",
        "Anomaly + Failure": "#dc2626",
        "Missed Failure": "#7c3aed",
    }

    c3, c4 = st.columns(2)
    fig_sc1 = px.scatter(
        sample, x="rot_speed_rpm", y="torque_nm", color="status",
        color_discrete_map=color_map, opacity=0.65,
        hover_data=["machine_id", "tool_wear_min", "root_cause"],
        title="Rotational Speed vs Torque (Overload & Overspeed Zones)",
    )
    fig_sc1.add_hline(y=58, line_dash="dot", line_color="#dc2626", annotation_text="High Torque (58 Nm)")
    c3.plotly_chart(fig_sc1, width="stretch")

    fig_sc2 = px.scatter(
        sample, x="tool_wear_min", y="process_temp_k", color="status",
        color_discrete_map=color_map, opacity=0.65,
        hover_data=["machine_id", "temp_diff_k", "root_cause"],
        title="Tool Wear vs Process Temperature (Thermal & Wear Zones)",
    )
    fig_sc2.add_vline(x=200, line_dash="dot", line_color="#dc2626", annotation_text="Wear Threshold (200m)")
    c4.plotly_chart(fig_sc2, width="stretch")

    # Row 3: Anomaly & Failure Rate (%) per Machine + Daily Anomalies
    c5, c6 = st.columns(2)
    sm_melt = sens_m.sort_values("anomaly_rate_pct", ascending=False).melt(
        id_vars="machine_id", value_vars=["anomaly_rate_pct", "failure_rate_pct"],
        var_name="Metric", value_name="Rate (%)"
    )
    sm_melt["Metric"] = sm_melt["Metric"].map({
        "anomaly_rate_pct": "Anomaly Rate (%)", "failure_rate_pct": "Failure Rate (%)"
    })
    fig_am = px.bar(
        sm_melt, x="machine_id", y="Rate (%)", color="Metric", barmode="group", text="Rate (%)",
        color_discrete_map={"Anomaly Rate (%)": "#f59e0b", "Failure Rate (%)": "#dc2626"},
        title="Anomaly Rate vs Failure Rate by Machine (%)",
    )
    fig_am.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
    fig_am.update_layout(
        xaxis_title="Machine",
        yaxis=dict(title="Rate (%)", ticksuffix="%", range=[0, sm_melt["Rate (%)"].max() * 1.2]),
        legend=dict(orientation="h", y=1.08),
    )
    c5.plotly_chart(fig_am, width="stretch")

    ad = s.groupby(s.timestamp.dt.date).agg(
        anomalies=("is_anomaly", "sum"),
        failures=("machine_failure", "sum"),
        readings=("reading_id", "count"),
    ).reset_index()
    ad["anomaly_rate_pct"] = 100.0 * ad["anomalies"] / ad["readings"].clip(lower=1)
    fig_ad = go.Figure()
    fig_ad.add_trace(go.Bar(
        x=ad["timestamp"], y=ad["anomalies"], name="Anomalies (count)", marker_color="#f59e0b",
    ))
    fig_ad.add_trace(go.Scatter(
        x=ad["timestamp"], y=ad["failures"], name="Recorded Failures", mode="lines+markers",
        line=dict(color="#dc2626", width=2),
    ))
    fig_ad.update_layout(
        title="Daily Anomalies vs Recorded Machine Failures",
        xaxis_title="Date", yaxis_title="Count",
        legend=dict(orientation="h", y=1.08),
    )
    c6.plotly_chart(fig_ad, width="stretch")

    st.subheader("🔍 Top 25 Most Anomalous Readings (With Root-Cause Tag)")
    top25 = s.nlargest(25, "anomaly_score")[[
        "timestamp", "machine_id", "product_type", "root_cause",
        "air_temp_k", "process_temp_k", "temp_diff_k",
        "rot_speed_rpm", "torque_nm", "tool_wear_min",
        "anomaly_score", "machine_failure",
    ]]
    st.dataframe(
        top25.style.format({
            "air_temp_k": "{:.1f}", "process_temp_k": "{:.1f}", "temp_diff_k": "{:.1f}",
            "rot_speed_rpm": "{:.0f}", "torque_nm": "{:.1f}", "tool_wear_min": "{:.0f}",
            "anomaly_score": "{:.3f}",
        }),
        width="stretch",
        hide_index=True,
    )
