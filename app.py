import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from step1_data_pipeline import build_master_dataset
from step2_ml_models import train_models
from step3_recommender import explore_by_country, recommend_for_user

st.set_page_config(page_title="WanderLens AI ✈️", page_icon="✈️", layout="wide")

# Strict Polarity Contrast CSS:
# Light/White Backgrounds -> Pure Black Text (#000000)
# Dark/Black Backgrounds (Dropdown popovers, dark headers, tooltips, dark buttons) -> Pure White Text (#FFFFFF)
st.markdown(
    """
<style>
    /* 1. Light/White Surfaces -> Pure Black Font (#000000) */
    .stApp,
    [data-testid="stAppViewContainer"],
    [data-testid="stMain"],
    [data-testid="stSidebar"],
    [data-testid="stSidebarContent"],
    [data-testid="stHeader"] {
        background-color: #F0F9FF !important;
        color: #000000 !important;
    }

    .stApp p, .stApp span, .stApp label, .stApp li, .stApp div,
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] span, [data-testid="stSidebar"] label,
    [data-testid="stWidgetLabel"] p, [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li, [data-testid="stMarkdownContainer"] span {
        color: #000000 !important;
    }

    h1, h2, h3, h4, h5, h6 {
        color: #000000 !important;
        font-weight: 800 !important;
    }

    /* White Cards & Metric Containers -> Pure Black Text */
    div[data-testid="metric-container"],
    .card,
    [data-testid="stExpander"] {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.08);
    }

    div[data-testid="metric-container"] {
        border-left: 5px solid #005F73;
        padding: 14px 18px;
    }

    [data-testid="stMetricValue"],
    [data-testid="stMetricValue"] div,
    [data-testid="stMetricLabel"],
    [data-testid="stMetricLabel"] p,
    .card h4, .card p, .card strong, .card span,
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        color: #000000 !important;
    }

    .card {
        padding: 1.15rem;
        border-top: 5px solid #005F73;
        margin-bottom: 1rem;
    }

    /* Light Inputs & Selectboxes -> White Background + Black Text */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    input, textarea {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #94A3B8 !important;
    }

    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #000000 !important;
    }

    /* Dataframes / Tables -> White Background + Black Text */
    [data-testid="stDataFrame"],
    [data-testid="stTable"],
    table, thead, tbody, tr, th, td {
        background-color: #FFFFFF !important;
        color: #000000 !important;
    }

    /* 2. Dark / Black Surfaces -> Pure White Font (#FFFFFF) */
    .banner {
        background-color: #0F172A !important;
        padding: 1.6rem;
        border-radius: 14px;
        text-align: center;
        margin-bottom: 1.2rem;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.25);
    }

    .banner h1, .banner p, .banner span {
        color: #FFFFFF !important;
    }

    /* Dark Primary Buttons -> Black/Dark Teal Background + Pure White Text */
    .stButton > button {
        background-color: #0F172A !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 10px;
        padding: 0.6rem 1.4rem;
        font-weight: 700;
    }

    .stButton > button p,
    .stButton > button span,
    .stButton > button div {
        color: #FFFFFF !important;
    }

    .stButton > button:hover {
        background-color: #005F73 !important;
        color: #FFFFFF !important;
    }

    /* Dark Dropdown Menus / Popovers / Tooltips -> Dark Background + White Text */
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] ul,
    ul[role="listbox"],
    li[role="option"],
    [data-baseweb="tooltip"] {
        background-color: #0F172A !important;
        color: #FFFFFF !important;
    }

    div[data-baseweb="popover"] li,
    div[data-baseweb="popover"] span,
    div[data-baseweb="popover"] div,
    ul[role="listbox"] li,
    li[role="option"] span,
    [data-baseweb="tooltip"] div {
        color: #FFFFFF !important;
    }

    li[role="option"]:hover,
    li[role="option"][aria-selected="true"] {
        background-color: #005F73 !important;
        color: #FFFFFF !important;
    }

    /* High-Contrast Badges on White Cards */
    .badge-price {
        display: inline-block;
        background-color: #0F172A !important;
        color: #FFFFFF !important;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.88rem;
        margin-top: 4px;
    }

    .badge-transit {
        display: inline-block;
        background-color: #E2E8F0 !important;
        color: #000000 !important;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.88rem;
        margin-top: 4px;
    }
</style>
<div class="banner">
    <h1>✈️ WanderLens AI: Smart Country & Trip Explorer 🪂</h1>
    <p>Discover Places by Country & Category • Ratings • Travel Cost Estimator • Best Transit Mode 🚝🚃</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("🧭 Navigation")
    tab = st.radio(
        "Choose Module:",
        [
            "🌍 1. Country Trip & Price Explorer",
            "📊 2. Tourism Insights (EDA)",
            "⭐ 3. Satisfaction Predictor",
            "🧳 4. Traveler Mode Classifier",
        ],
    )
    with st.expander("📂 Upload CSVs (if not in ./data/)"):
        uploads = {
            k: st.file_uploader(f"{k}.csv", type="csv")
            for k in ["transaction", "user", "item", "city", "country", "region", "continent", "mode", "type"]
        }


@st.cache_data
def get_data(up):
    return build_master_dataset(up)


@st.cache_resource
def get_models(df):
    return train_models(df)


master_df, tables, missing = get_data(uploads)
if missing:
    st.error(f"Missing files: {', '.join(missing)}. Add them to `data/` or upload in the sidebar.")
    st.stop()

reg_model, clf_model, encoders, reg_metrics, clf_metrics = get_models(master_df)

# -----------------------------------------------------------------------------
# MODULE 1: EASY COUNTRY, CATEGORY, RATING, PRICE & TRANSPORT EXPLORER
# -----------------------------------------------------------------------------
if tab == "🌍 1. Country Trip & Price Explorer":
    st.subheader("🗺️ Explore Places by Country, Category, Rating, Cost & Best Transit")
    st.write(
        "Select where you are traveling from and the destination country you want to explore. "
        "We will list matching attractions sorted by rating, estimated travel budget, and the best mode of transport."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        origin_countries = sorted(master_df["Country"].unique())
        default_origin = origin_countries.index("India") if "India" in origin_countries else 0
        origin_country = st.selectbox("🏠 Your Starting Country", origin_countries, index=default_origin)
        origin_continent = master_df[master_df["Country"] == origin_country]["Continent"].iloc[0]

        dest_countries = ["All Destination Countries 🌍"] + sorted(
            [c for c in master_df["DestinationCountry"].unique() if c != "Unknown"]
        )
        dest_country = st.selectbox("✈️ Destination Country to Visit", dest_countries)

    with c2:
        categories = ["All Categories ✨"] + sorted(master_df["AttractionTypeName"].unique())
        sel_category = st.selectbox("🎡 Attraction Category", categories)

        visit_modes = sorted(master_df["VisitModeLabel"].unique())
        sel_mode = st.selectbox("🧳 Traveling With (Visit Mode)", visit_modes)

    with c3:
        min_rating = st.slider("⭐ Minimum Rating Filter", 1.0, 5.0, 3.5, 0.1)
        currency = st.radio("💱 Display Price In:", ["USD ($)", "INR (₹)"], horizontal=True)

    results_df = explore_by_country(
        master_df, origin_country, origin_continent, dest_country, sel_category, min_rating, sel_mode
    )

    st.markdown("---")
    if results_df.empty:
        st.warning("No attractions found matching those exact filters. Try lowering the Minimum Rating or selecting 'All Categories ✨'.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("🏛️ Matching Places", f"{len(results_df)}")
        k2.metric("⭐ Avg Place Rating", f"{results_df['AvgRating'].mean():.2f} / 5.0")
        if currency == "USD ($)":
            k3.metric("💰 Avg Est. Trip Cost", f"${int(results_df['EstCostUSD'].mean()):,}")
        else:
            k3.metric("💰 Avg Est. Trip Cost", f"₹{int(results_df['EstCostINR'].mean()):,}")
        top_transit = results_df["BestTransport"].mode()[0]
        k4.metric("🚀 Top Transit Mode", top_transit.split("+")[0].strip())

        with st.expander("📋 View Full Comparison Table (Places, Categories, Ratings, Prices & Transport)", expanded=True):
            display_cols = pd.DataFrame({
                "Attraction": results_df["Attraction"],
                "City": results_df["DestinationCity"],
                "Country": results_df["DestinationCountry"],
                "Category": results_df["AttractionTypeName"],
                "Rating ⭐": results_df["AvgRating"].round(2),
                "Reviews": results_df["TotalVisits"],
                "Est. Travel Cost": (
                    results_df["EstCostUSD"].apply(lambda x: f"${x:,}")
                    if currency == "USD ($)"
                    else results_df["EstCostINR"].apply(lambda x: f"₹{x:,}")
                ),
                "Best Mode of Transport": results_df["BestTransport"],
            })
            st.dataframe(display_cols, use_container_width=True, hide_index=True)

        st.markdown("### 🌟 Top Recommended Places & Travel Plan")
        cols = st.columns(3)
        for idx, (_, row) in enumerate(results_df.head(9).iterrows()):
            price_str = f"${row['EstCostUSD']:,} USD" if currency == "USD ($)" else f"₹{row['EstCostINR']:,} INR"
            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="card">
                        <h4>{row['Attraction']}</h4>
                        <p><strong>📍 Location:</strong> {row['DestinationCity']}, {row['DestinationCountry']}</p>
                        <p><strong>🎡 Category:</strong> {row['AttractionTypeName']}</p>
                        <p><strong>⭐ Rating:</strong> {row['AvgRating']:.2f} / 5.0 ({int(row['TotalVisits'])} traveler reviews)</p>
                        <div><span class="badge-price">💰 Est. Cost: {price_str}</span></div>
                        <div><span class="badge-transit">{row['BestTransport']}</span></div>
                        <p style="font-size:0.84rem; margin-top:0.5rem;">📌 {row['AttractionAddress']}</p>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

# -----------------------------------------------------------------------------
# MODULE 2: TOURISM INSIGHTS (EDA)
# -----------------------------------------------------------------------------
elif tab == "📊 2. Tourism Insights (EDA)":
    st.subheader("📊 Global Traveler & Destination Analytics")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🧾 Total Trips", f"{len(master_df):,}")
    c2.metric("👤 Unique Travelers", f"{master_df['UserId'].nunique():,}")
    c3.metric("🏛️ Attractions", f"{master_df['AttractionId'].nunique():,}")
    c4.metric("⭐ Global Avg Rating", f"{master_df['Rating'].mean():.2f} / 5.0")

    col1, col2 = st.columns(2)
    with col1:
        top_types = master_df["AttractionTypeName"].value_counts().head(10).reset_index()
        top_types.columns = ["Type", "Visits"]
        fig1 = px.bar(top_types, x="Visits", y="Type", orientation="h", title="🪂 Most Visited Categories", color="Visits", color_continuous_scale="Teal")
        fig1.update_layout(font=dict(color="#000000"), title_font=dict(color="#000000"), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        fig1.update_xaxes(tickfont=dict(color="#000000"), title_font=dict(color="#000000"))
        fig1.update_yaxes(tickfont=dict(color="#000000"), title_font=dict(color="#000000"))
        st.plotly_chart(fig1, use_container_width=True)
    with col2:
        modes = master_df["VisitModeLabel"].value_counts().reset_index()
        modes.columns = ["Mode", "Count"]
        fig2 = px.pie(modes, names="Mode", values="Count", hole=0.45, title="🚃 Traveler Visit Modes")
        fig2.update_layout(font=dict(color="#000000"), title_font=dict(color="#000000"), paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------------------------------------------------
# MODULE 3: SATISFACTION PREDICTOR (REGRESSION)
# -----------------------------------------------------------------------------
elif tab == "⭐ 3. Satisfaction Predictor":
    st.subheader("⭐ Predict User Satisfaction Rating")
    m1, m2 = st.columns(2)
    m1.metric("📉 Model RMSE", reg_metrics["RMSE"])
    m2.metric("📈 Model R² Score", reg_metrics["R2"])

    c1, c2, c3 = st.columns(3)
    cont = c1.selectbox("🌍 Origin Continent", sorted(encoders["Continent"].classes_))
    reg = c1.selectbox("🗺️ Origin Region", sorted(master_df[master_df["Continent"] == cont]["Region"].unique()))
    coun = c1.selectbox("🏳️ Origin Country", sorted(master_df[master_df["Region"] == reg]["Country"].unique()))
    dest = c2.selectbox("✈️ Destination City", sorted(encoders["DestinationCity"].classes_))
    atype = c2.selectbox("🎡 Attraction Category", sorted(encoders["AttractionTypeName"].classes_))
    month = c3.slider("📅 Travel Month", 1, 12, 7)
    u_avg = c3.slider("👤 Traveler Avg Rating", 1.0, 5.0, float(master_df["Rating"].mean()), 0.1)

    if st.button("🚀 Forecast Satisfaction Score"):
        X_in = pd.DataFrame({
            "Continent": [encoders["Continent"].transform([cont])[0]],
            "Region": [encoders["Region"].transform([reg])[0]],
            "Country": [encoders["Country"].transform([coun])[0]],
            "DestinationCity": [encoders["DestinationCity"].transform([dest])[0]],
            "AttractionTypeName": [encoders["AttractionTypeName"].transform([atype])[0]],
            "VisitMonth": [month],
            "UserAvgRating": [u_avg],
            "ItemAvgRating": [master_df["Rating"].mean()],
        })
        pred = reg_model.predict(X_in)[0]
        st.success(f"🎯 Predicted Satisfaction Score: **{pred:.2f} / 5.00 ⭐**")

# -----------------------------------------------------------------------------
# MODULE 4: TRAVELER MODE CLASSIFIER
# -----------------------------------------------------------------------------
elif tab == "🧳 4. Traveler Mode Classifier":
    st.subheader("🧳 Predict Traveler Segment & Behavior")
    m1, m2 = st.columns(2)
    m1.metric("🎯 Model Accuracy", f"{clf_metrics['Accuracy']}%")
    m2.metric("⚖️ Balanced Macro F1", clf_metrics["F1"])

    c1, c2 = st.columns(2)
    cont = c1.selectbox("🌍 Continent", sorted(encoders["Continent"].classes_), key="c_cont")
    reg = c1.selectbox("🗺️ Region", sorted(master_df[master_df["Continent"] == cont]["Region"].unique()), key="c_reg")
    coun = c1.selectbox("🏳️ Country", sorted(master_df[master_df["Region"] == reg]["Country"].unique()), key="c_coun")
    dest = c2.selectbox("🏝️ Destination City", sorted(encoders["DestinationCity"].classes_), key="c_dest")
    atype = c2.selectbox("🪂 Attraction Category", sorted(encoders["AttractionTypeName"].classes_), key="c_type")
    month = c2.slider("🗓️ Travel Month", 1, 12, 8, key="c_month")

    if st.button("🔍 Classify Traveler"):
        X_in = pd.DataFrame({
            "Continent": [encoders["Continent"].transform([cont])[0]],
            "Region": [encoders["Region"].transform([reg])[0]],
            "Country": [encoders["Country"].transform([coun])[0]],
            "DestinationCity": [encoders["DestinationCity"].transform([dest])[0]],
            "AttractionTypeName": [encoders["AttractionTypeName"].transform([atype])[0]],
            "VisitMonth": [month],
            "UserAvgRating": [master_df["Rating"].mean()],
            "ItemAvgRating": [master_df["Rating"].mean()],
        })
        idx = clf_model.predict(X_in)[0]
        probs = clf_model.predict_proba(X_in)[0]
        label = encoders["VisitModeLabel"].inverse_transform([idx])[0]
        st.success(f"🏷️ Predicted Visit Mode: **{label}**")

        prob_df = pd.DataFrame({"Mode": encoders["VisitModeLabel"].classes_, "Probability (%)": np.round(probs * 100, 1)})
        fig_p = px.bar(prob_df, x="Probability (%)", y="Mode", orientation="h", color="Probability (%)", color_continuous_scale="Teal")
        fig_p.update_layout(font=dict(color="#000000"), title_font=dict(color="#000000"), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        fig_p.update_xaxes(tickfont=dict(color="#000000"), title_font=dict(color="#000000"))
        fig_p.update_yaxes(tickfont=dict(color="#000000"), title_font=dict(color="#000000"))
        st.plotly_chart(fig_p, use_container_width=True)
