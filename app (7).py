"""
Tricycle Passenger Demand Dashboard - Bunawan, Agusan del Sur
K-Means Clustering | Data Mining-Driven Decision Support System

Run:  streamlit run app.py
"""
import streamlit as st

try:
    import numpy as np
    import pandas as pd
    import plotly.express as px
    import tabulate  # noqa: F401  (needed by DataFrame.to_markdown)
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    from sklearn.preprocessing import StandardScaler
except ModuleNotFoundError as e:
    st.error(
        f"Kulang ang library: **{e.name}**. Siguroha nga naay `requirements.txt` "
        "sa root sa imong GitHub repo nga naay: streamlit, pandas, numpy, plotly, "
        "scikit-learn, tabulate. Unya i-Reboot ang app."
    )
    st.stop()

st.set_page_config(page_title="Tricycle Demand Dashboard", page_icon="🛺", layout="wide")

REQUIRED = ["observation_id", "date", "area", "time_period",
            "observation_interval", "passenger_count", "trip_count"]
FEATURES = ["passenger_count", "trip_count"]
TIME_ORDER = ["Morning", "Afternoon", "Evening"]


# ---------------------------------------------------------------- data
@st.cache_data
def make_demo_data(n=240, seed=42):
    """SAMPLE (synthetic) data only - replace with your real observations."""
    rng = np.random.default_rng(seed)
    areas = {"Poblacion": 1.6, "Imelda": 1.0, "Mambalili": 0.8,
             "San Andres": 0.7, "Consuelo": 0.5}
    tmult = {"Morning": 1.3, "Afternoon": 0.9, "Evening": 0.6}
    intervals = {"Morning": "6:00-8:00 AM", "Afternoon": "1:00-3:00 PM",
                 "Evening": "5:00-7:00 PM"}
    dates = pd.date_range("2026-10-05", periods=28, freq="D")
    rows = []
    for i in range(n):
        a = rng.choice(list(areas))
        t = rng.choice(TIME_ORDER)
        d = rng.choice(dates)
        base = 22 * areas[a] * tmult[t] * (1.15 if pd.Timestamp(d).dayofweek >= 5 else 1)
        pax = max(2, int(rng.normal(base, 4)))
        trips = max(1, int(pax / rng.uniform(1.4, 2.2)))
        rows.append([f"OBS-{i+1:03d}", pd.Timestamp(d).date(), a, t, intervals[t], pax, trips])
    df = pd.DataFrame(rows, columns=REQUIRED)
    # a few missing values so the missing-value module has something to show
    idx = rng.choice(df.index, 4, replace=False)
    df.loc[idx[:2], "passenger_count"] = np.nan
    df.loc[idx[2:], "trip_count"] = np.nan
    return df


def prepare(df):
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    missing_cols = [c for c in REQUIRED if c not in df.columns]
    if missing_cols:
        st.error(f"Kulang ang columns: {missing_cols}. Required: {REQUIRED}")
        st.stop()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["time_period"] = df["time_period"].astype(str).str.strip().str.title()
    df["area"] = df["area"].astype(str).str.strip()
    for c in FEATURES:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def level_labels(k):
    if k == 2:
        return ["Low Demand", "High Demand"]
    if k == 3:
        return ["Low Demand", "Moderate Demand", "High Demand"]
    return [f"Level {i+1} (1 = lowest)" for i in range(k)]


@st.cache_data
def elbow_silhouette(X, kmax):
    ks, inertias, sils = [], [], []
    for k in range(2, kmax + 1):
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
        ks.append(k)
        inertias.append(km.inertia_)
        sils.append(silhouette_score(X, km.labels_))
    return ks, inertias, sils


def run_kmeans(clean, k):
    scaler = StandardScaler().fit(clean[FEATURES])
    X = scaler.transform(clean[FEATURES])
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    out = clean.copy()
    out["_raw"] = km.labels_
    # rank clusters by mean passenger count so labels are meaningful
    order = out.groupby("_raw")["passenger_count"].mean().sort_values().index.tolist()
    names = level_labels(k)
    mapping = {raw: names[i] for i, raw in enumerate(order)}
    out["cluster"] = out["_raw"].map(mapping)
    return out.drop(columns="_raw"), km, scaler, X, names


# ---------------------------------------------------------------- sidebar
st.sidebar.title("🛺 Filters & Settings")
source = st.sidebar.radio("Data source", ["Sample data (demo)", "Upload CSV"])
if source == "Upload CSV":
    up = st.sidebar.file_uploader("CSV file", type="csv")
    if up is None:
        st.info("Mag-upload ug CSV sa sidebar, o gamita ang Sample data (demo).")
        st.stop()
    raw = prepare(pd.read_csv(up))
else:
    raw = prepare(make_demo_data())
    st.sidebar.warning("Synthetic sample data ni. Ilisan ug imong tinuod nga observations.")

clean = raw.dropna(subset=FEATURES + ["date"]).drop_duplicates("observation_id").reset_index(drop=True)
if len(clean) < 10:
    st.error("Kulang ang valid records (minimum 10) para sa clustering.")
    st.stop()

kmax = min(8, len(clean) - 1)
ks, inertias, sils = elbow_silhouette(
    StandardScaler().fit_transform(clean[FEATURES]), kmax)
best_k = ks[int(np.argmax(sils))]

st.sidebar.markdown("---")
k_mode = st.sidebar.radio("Number of clusters (k)", ["Auto (best Silhouette)", "Manual"])
k = best_k if k_mode.startswith("Auto") else st.sidebar.slider("k", 2, kmax, min(3, kmax))

result, km, scaler, X, cluster_names = run_kmeans(clean, k)

st.sidebar.markdown("---")
areas = sorted(result["area"].unique())
sel_areas = st.sidebar.multiselect("Area", areas, default=areas)
periods = [p for p in TIME_ORDER if p in result["time_period"].unique()] or \
    sorted(result["time_period"].unique())
sel_periods = st.sidebar.multiselect("Time period", periods, default=periods)
dmin, dmax = result["date"].min().date(), result["date"].max().date()
sel_dates = st.sidebar.date_input("Date range", (dmin, dmax), min_value=dmin, max_value=dmax)
sel_clusters = st.sidebar.multiselect("Cluster", cluster_names, default=cluster_names)

d0, d1 = (sel_dates if isinstance(sel_dates, tuple) and len(sel_dates) == 2
          else (dmin, dmax))
f = result[
    result["area"].isin(sel_areas)
    & result["time_period"].isin(sel_periods)
    & result["cluster"].isin(sel_clusters)
    & result["date"].between(pd.Timestamp(d0), pd.Timestamp(d1))
]

# ---------------------------------------------------------------- header
st.title("🛺 Tricycle Passenger Demand Dashboard")
st.caption("Bunawan, Agusan del Sur · K-Means Clustering · Decision Support System")
m1, m2, m3, m4 = st.columns(4)
m1.metric("Observations", f"{len(f):,}")
m2.metric("Total passengers", f"{int(f['passenger_count'].sum()):,}")
m3.metric("Total trips", f"{int(f['trip_count'].sum()):,}")
m4.metric("Clusters (k)", k)

if f.empty:
    st.warning("Walay data nga mu-match sa filters.")
    st.stop()

tabs = st.tabs(["1 Data Exploration", "2 Data Mining Analysis",
                "3 Interactive Visualization", "4 Interpretation & Insights",
                "5 Decision Support", "6 Reporting"])

# ---------------------------------------------------------------- 1
with tabs[0]:
    st.subheader("Dataset overview")
    c1, c2, c3 = st.columns(3)
    c1.metric("Raw records", len(raw))
    c2.metric("Valid records used", len(clean))
    c3.metric("Removed (missing/duplicate)", len(raw) - len(clean))
    st.dataframe(raw.head(20), use_container_width=True)

    st.subheader("Summary statistics")
    st.dataframe(f[FEATURES].describe().round(2), use_container_width=True)

    st.subheader("Missing-value analysis")
    miss = raw.isna().sum().rename("missing").to_frame()
    miss["percent"] = (miss["missing"] / len(raw) * 100).round(2)
    a, b = st.columns([1, 2])
    a.dataframe(miss, use_container_width=True)
    b.plotly_chart(px.bar(miss.reset_index(), x="index", y="missing",
                          labels={"index": "Column"}, title="Missing values per column"),
                   use_container_width=True)

    st.subheader("Trends")
    trend = f.groupby("date")[["passenger_count", "trip_count"]].sum().reset_index()
    st.plotly_chart(px.line(trend, x="date", y=["passenger_count", "trip_count"],
                            markers=True, title="Daily passengers and trips"),
                    use_container_width=True)

    st.subheader("Distributions")
    d1c, d2c = st.columns(2)
    d1c.plotly_chart(px.histogram(f, x="passenger_count", nbins=20,
                                  title="Passenger count distribution"), use_container_width=True)
    d2c.plotly_chart(px.histogram(f, x="trip_count", nbins=20,
                                  title="Trip count distribution"), use_container_width=True)

# ---------------------------------------------------------------- 2
with tabs[1]:
    st.subheader("Algorithm: K-Means Clustering")
    st.write("Features: **passenger_count** and **trip_count** (standardized with StandardScaler). "
             "Ang area ug time period gi-gamit ra isip descriptive info.")
    e1, e2 = st.columns(2)
    e1.plotly_chart(px.line(x=ks, y=inertias, markers=True,
                            labels={"x": "k", "y": "Inertia (WCSS)"},
                            title="Elbow Method"), use_container_width=True)
    e2.plotly_chart(px.line(x=ks, y=sils, markers=True,
                            labels={"x": "k", "y": "Silhouette score"},
                            title="Silhouette Score per k"), use_container_width=True)
    sil_k = silhouette_score(X, km.labels_)
    st.success(f"Best k by Silhouette: **{best_k}** · Gamit karon: **k = {k}** · "
               f"Silhouette = **{sil_k:.3f}** · Inertia = **{km.inertia_:.2f}**")
    st.caption("Silhouette guide: >0.70 strong, 0.50-0.70 reasonable, 0.25-0.50 weak, <0.25 no substantial structure.")

    st.subheader("Cluster profiles")
    prof = (result.groupby("cluster")
            .agg(observations=("observation_id", "count"),
                 avg_passengers=("passenger_count", "mean"),
                 avg_trips=("trip_count", "mean"))
            .round(2).reindex(cluster_names))
    st.dataframe(prof, use_container_width=True)
    st.plotly_chart(px.scatter(f, x="trip_count", y="passenger_count", color="cluster",
                               symbol="cluster", hover_data=["area", "time_period", "date"],
                               category_orders={"cluster": cluster_names},
                               title="K-Means cluster visualization"),
                    use_container_width=True)

# ---------------------------------------------------------------- 3
with tabs[2]:
    st.subheader("Comparisons")
    v1, v2 = st.columns(2)
    by_area = f.groupby("area")["passenger_count"].mean().reset_index().sort_values(
        "passenger_count", ascending=False)
    v1.plotly_chart(px.bar(by_area, x="area", y="passenger_count",
                           title="Average passengers per observation by area"),
                    use_container_width=True)
    by_t = f.groupby("time_period")["passenger_count"].mean().reindex(
        [p for p in TIME_ORDER if p in f["time_period"].unique()]).reset_index()
    v2.plotly_chart(px.bar(by_t, x="time_period", y="passenger_count",
                           title="Average passengers by time period"),
                    use_container_width=True)

    heat = f.pivot_table(index="area", columns="time_period",
                         values="passenger_count", aggfunc="mean").round(1)
    st.plotly_chart(px.imshow(heat, text_auto=True, aspect="auto", color_continuous_scale="YlOrRd",
                              title="Area × Time period (avg passengers)"),
                    use_container_width=True)

    st.subheader("Drill-down: Area → Time period → Observations")
    da = st.selectbox("Area", sorted(f["area"].unique()))
    sub_a = f[f["area"] == da]
    st.plotly_chart(px.bar(sub_a.groupby(["time_period", "cluster"]).size().reset_index(name="count"),
                           x="time_period", y="count", color="cluster",
                           title=f"{da}: observations by time period and cluster"),
                    use_container_width=True)
    dt = st.selectbox("Time period", sorted(sub_a["time_period"].unique()))
    st.dataframe(sub_a[sub_a["time_period"] == dt]
                 [["observation_id", "date", "observation_interval",
                   "passenger_count", "trip_count", "cluster"]],
                 use_container_width=True)

# ---------------------------------------------------------------- insights helpers
area_time = (result.groupby(["area", "time_period"])
             .agg(avg_passengers=("passenger_count", "mean"),
                  avg_trips=("trip_count", "mean"),
                  obs=("observation_id", "count"),
                  high_share=("cluster", lambda s: (s == cluster_names[-1]).mean()))
             .reset_index())
area_time["pax_per_trip"] = (area_time["avg_passengers"] / area_time["avg_trips"]).round(2)
area_time["priority"] = pd.cut(area_time["high_share"], [-0.01, 0.25, 0.5, 1.0],
                               labels=["Low", "Medium", "High"])
area_time = area_time.sort_values(["high_share", "avg_passengers"], ascending=False)

top_area = result.groupby("area")["passenger_count"].mean().idxmax()
low_area = result.groupby("area")["passenger_count"].mean().idxmin()
top_time = result.groupby("time_period")["passenger_count"].mean().idxmax()
low_time = result.groupby("time_period")["passenger_count"].mean().idxmin()


def recommend(row):
    where = f"{row['area']} ({row['time_period']})"
    if row["priority"] == "High":
        return (f"Mag-deploy ug dugang tricycles / unahon ang monitoring sa {where}; "
                "i-consider ang waiting-area/terminal improvement.")
    if row["priority"] == "Medium":
        return f"Ipadayon ang regular nga deployment sa {where} ug i-monitor ang pagbag-o sa demand."
    return (f"Pwede nga ipakunhod ang deployment sa {where} o ibalhin ang tricycles "
            "ngadto sa High-priority nga lugar/oras.")


area_time["recommended_action"] = area_time.apply(recommend, axis=1)

# ---------------------------------------------------------------- 4
with tabs[3]:
    st.subheader("Discovered patterns")
    st.markdown(f"""
- Pinakataas nga average passenger count: **{top_area}**; pinakaubos: **{low_area}**.
- Pinakadaghan ang pasahero sa **{top_time}**; pinakadyutay sa **{low_time}**.
- Ang K-Means nakahimo ug **{k} ka clusters**: {", ".join(cluster_names)}.
""")
    for name in cluster_names:
        sub = result[result["cluster"] == name]
        top_a = sub["area"].mode().iat[0]
        top_t = sub["time_period"].mode().iat[0]
        st.markdown(f"**{name}** ({len(sub)} obs): avg **{sub['passenger_count'].mean():.1f}** pasahero ug "
                    f"**{sub['trip_count'].mean():.1f}** trips. Kasagaran naa sa **{top_a}** panahon sa **{top_t}**.")

    st.subheader("Predict demand level")
    p1, p2, p3 = st.columns(3)
    in_p = p1.number_input("Passenger count", 0, 500, int(result["passenger_count"].median()))
    in_t = p2.number_input("Number of trips", 0, 500, int(result["trip_count"].median()))
    if p3.button("Predict cluster"):
        raw_label = km.predict(scaler.transform(pd.DataFrame([[in_p, in_t]], columns=FEATURES)))[0]
        centers = scaler.inverse_transform(km.cluster_centers_)
        order = np.argsort(centers[:, 0])
        label = cluster_names[int(np.where(order == raw_label)[0][0])]
        st.success(f"Predicted: **{label}**")
    st.caption("Ang prediction kay base sa pinakaduol nga cluster center.")

# ---------------------------------------------------------------- 5
with tabs[4]:
    st.subheader("Priority indicators (Area × Time period)")
    st.write("**Priority** = bahin sa observations nga naa sa highest-demand cluster: "
             "High ≥ 50%, Medium 25-50%, Low < 25%.")
    show = area_time.copy()
    show["high_share"] = (show["high_share"] * 100).round(1)
    show = show.rename(columns={"high_share": "high_demand_%"})
    st.dataframe(show[["area", "time_period", "avg_passengers", "avg_trips",
                       "pax_per_trip", "high_demand_%", "priority"]].round(2),
                 use_container_width=True)
    st.plotly_chart(px.bar(area_time.assign(label=area_time["area"] + " · " + area_time["time_period"]),
                           x="label", y="avg_passengers", color="priority",
                           color_discrete_map={"High": "#d62728", "Medium": "#ff7f0e", "Low": "#2ca02c"},
                           title="Priority by area and time period"),
                    use_container_width=True)

    st.subheader("Recommended management actions")
    who = st.selectbox("Decision-maker", ["Drivers / Operators",
                                          "Municipal Government / Traffic Personnel",
                                          "Barangay Officials"])
    hi = area_time[area_time["priority"] == "High"]
    lo = area_time[area_time["priority"] == "Low"]
    if who == "Drivers / Operators":
        st.markdown("**Decision:** Asa ug unsang orasa mag-concentrate o mu-reduce ug tricycles.")
        st.markdown("**High-priority (concentrate):**")
        for _, r in hi.head(5).iterrows():
            st.markdown(f"- {r['area']} · {r['time_period']} (avg {r['avg_passengers']:.1f} pax)")
        st.markdown("**Low-priority (reduce / relocate):**")
        for _, r in lo.tail(5).iterrows():
            st.markdown(f"- {r['area']} · {r['time_period']} (avg {r['avg_passengers']:.1f} pax)")
    elif who == "Municipal Government / Traffic Personnel":
        st.markdown("**Decision:** Asa nga areas ug oras ang unahon sa traffic monitoring ug route planning.")
        for _, r in hi.head(5).iterrows():
            st.markdown(f"- {r['recommended_action']}")
        if hi.empty:
            st.info("Walay High-priority sa karon nga data.")
    else:
        st.markdown("**Decision:** Asa nga barangay ang unahon sa waiting-area / terminal improvements.")
        ranked = (result.groupby("area")["passenger_count"].mean().sort_values(ascending=False).round(1))
        for a, v in ranked.head(3).items():
            st.markdown(f"- **{a}** (avg {v} pasahero kada observation)")

# ---------------------------------------------------------------- 6
with tabs[5]:
    st.subheader("Downloadable reports")
    report = f"""# Tricycle Passenger Demand Report - Bunawan, Agusan del Sur

## Summary
- Valid observations: {len(clean)}
- Date coverage: {dmin} to {dmax}
- Total passengers: {int(clean['passenger_count'].sum())}
- Total trips: {int(clean['trip_count'].sum())}

## K-Means Results
- k = {k} (best Silhouette k = {best_k})
- Silhouette score = {sil_k:.3f}
- Inertia = {km.inertia_:.2f}

## Cluster Profiles
{prof.to_markdown()}

## Key Findings
- Highest-demand area: {top_area}; lowest: {low_area}
- Highest-demand time period: {top_time}; lowest: {low_time}

## Recommended Actions (High priority)
""" + "\n".join(f"- {r['recommended_action']}" for _, r in hi.iterrows()) + \
        "\n\n## Recommended Actions (Low priority)\n" + \
        "\n".join(f"- {r['recommended_action']}" for _, r in lo.iterrows()) + "\n"

    st.text_area("Report preview", report, height=300)
    r1, r2, r3 = st.columns(3)
    r1.download_button("⬇ Summary report (.md)", report, "demand_report.md", "text/markdown")
    r2.download_button("⬇ Clustered data (.csv)", f.to_csv(index=False).encode("utf-8"),
                       "clustered_observations.csv", "text/csv")
    r3.download_button("⬇ Priority & actions (.csv)",
                       area_time.to_csv(index=False).encode("utf-8"),
                       "priority_actions.csv", "text/csv")
