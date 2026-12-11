import datetime
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from step1_data_pipeline import build_master_dataset
from step2_ml_models import train_models
from step3_recommender import explore_by_country, recommend_for_user

st.set_page_config(
    page_title="MakeMyTrip AI Clone | Flights, Holidays & Experiences ✈️",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# MakeMyTrip-Inspired UI + Strict Polarity Contrast:
# White / Light Surfaces -> Pure Black Font (#000000)
# Dark / Black / Deep Navy Surfaces -> Pure White Font (#FFFFFF)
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
        background-color: #F2F5F9 !important;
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

    /* MakeMyTrip Top Dark Navy Hero Header -> White Text */
    .mmt-navbar {
        background: linear-gradient(90deg, #051322 0%, #0A2540 60%, #103A63 100%) !important;
        padding: 1.4rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        box-shadow: 0 8px 24px rgba(5, 19, 34, 0.25);
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .mmt-logo {
        font-size: 1.9rem;
        font-weight: 900;
        color: #FFFFFF !important;
        letter-spacing: -0.5px;
    }
    .mmt-logo span {
        background-color: #E73C3E !important;
        color: #FFFFFF !important;
        padding: 2px 8px;
        border-radius: 6px;
        margin-right: 4px;
    }
    .mmt-tagline {
        color: #FFFFFF !important;
        font-size: 0.95rem;
        font-weight: 600;
    }

    /* MakeMyTrip Floating White Search Widget Box -> Black Text */
    .mmt-search-box {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        padding: 1.4rem 1.6rem;
        border-radius: 16px;
        border: 1px solid #DCE3EC;
        box-shadow: 0 10px 28px rgba(0, 0, 0, 0.08);
        margin-bottom: 1.5rem;
    }

    /* White Deal / Package Cards -> Black Text */
    .mmt-card {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border-radius: 14px;
        padding: 1.2rem;
        border: 1px solid #E2E8F0;
        border-top: 5px solid #008CFF;
        box-shadow: 0 6px 18px rgba(0, 0, 0, 0.06);
        margin-bottom: 1.1rem;
    }
    .mmt-card h4, .mmt-card p, .mmt-card span, .mmt-card strong {
        color: #000000 !important;
    }

    /* Rating Pill (MMT Green Badge) -> Dark Green Bg + White Text */
    .mmt-rating-badge {
        display: inline-block;
        background-color: #0E6245 !important;
        color: #FFFFFF !important;
        font-weight: 800;
        padding: 3px 9px;
        border-radius: 6px;
        font-size: 0.85rem;
    }

    /* Dark Price Tag -> Black/Navy Bg + White Text */
    .mmt-price-box {
        background-color: #051322 !important;
        color: #FFFFFF !important;
        padding: 8px 12px;
        border-radius: 10px;
        margin-top: 8px;
        font-weight: 800;
        font-size: 1.05rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .mmt-price-box span {
        color: #FFFFFF !important;
    }

    /* Transit Pill -> Light Gray Bg + Black Text */
    .mmt-transit-pill {
        display: inline-block;
        background-color: #E8F3FF !important;
        color: #000000 !important;
        border: 1px solid #B6D8FF;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 8px;
        font-size: 0.85rem;
        margin-top: 6px;
    }

    /* Metric Boxes -> White Bg + Black Text */
    div[data-testid="metric-container"] {
        background-color: #FFFFFF !important;
        border-left: 5px solid #008CFF;
        padding: 14px 18px;
        border-radius: 12px;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.06);
    }
    [data-testid="stMetricValue"], [data-testid="stMetricValue"] div,
    [data-testid="stMetricLabel"], [data-testid="stMetricLabel"] p {
        color: #000000 !important;
        font-weight: 800 !important;
    }

    /* White Inputs & Selectboxes -> Black Text */
    div[data-baseweb="select"] > div,
    div[data-baseweb="input"] > div,
    input, textarea {
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 8px !important;
    }
    div[data-baseweb="select"] span,
    div[data-baseweb="select"] div {
        color: #000000 !important;
    }

    /* MakeMyTrip Iconic Blue-Gradient CTA Button -> White Text */
    .stButton > button {
        background: linear-gradient(90deg, #008CFF 0%, #0055D4 100%) !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 25px !important;
        padding: 0.65rem 2rem !important;
        font-weight: 800 !important;
        font-size: 1rem !important;
        box-shadow: 0 4px 14px rgba(0, 140, 255, 0.35);
    }
    .stButton > button p, .stButton > button span, .stButton > button div {
        color: #FFFFFF !important;
    }

    /* Dark Dropdown Menus & Tooltips -> Dark Bg + White Text */
    div[data-baseweb="popover"],
    div[data-baseweb="popover"] ul,
    ul[role="listbox"],
    li[role="option"],
    [data-baseweb="tooltip"] {
        background-color: #051322 !important;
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
        background-color: #008CFF !important;
        color: #FFFFFF !important;
    }

    /* Expanders & DataFrames -> White Bg + Black Text */
    [data-testid="stExpander"],
    [data-testid="stDataFrame"],
    table, thead, tbody, tr, th, td {
        background-color: #FFFFFF !important;
        color: #000000 !important;
    }
    [data-testid="stExpander"] summary, [data-testid="stExpander"] summary p {
        color: #000000 !important;
        font-weight: 700 !important;
    }
</style>

<div class="mmt-navbar">
    <div class="mmt-logo"><span>my</span>trip AI</div>
    <div class="mmt-tagline">✈️ Flights • 🏖️ Holiday Packages • 🚝 Trains • 🪂 Activities & Experiences</div>
</div>
""",
    unsafe_allow_html=True,
)

# Optional Sidebar for CSV Upload
with st.sidebar:
    st.header("📂 Dataset Manager")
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
    st.error(f"Missing files: {', '.join(missing)}. Add them to `data/` or open the sidebar (`>`) to upload.")
    st.stop()

reg_model, clf_model, encoders, reg_metrics, clf_metrics = get_models(master_df)

# Initialize session state for "My Bookings / Shortlist"
if "shortlist" not in st.session_state:
    st.session_state.shortlist = []

# Top MakeMyTrip Category Tabs
tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "🏖️ Holiday & Country Packages",
        "✈️ Smart Fare & Rating Predictor",
        "🧳 Traveler Persona AI",
        "📊 Market & Route Trends",
        f"🎒 My Trips ({len(st.session_state.shortlist)})",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: MAKEMYTRIP SEARCH WIDGET + HOLIDAY PACKAGE CARDS
# -----------------------------------------------------------------------------
with tab1:
    st.markdown('<div class="mmt-search-box">', unsafe_allow_html=True)
    st.markdown("#### 🔍 Search Holiday Packages, Attractions & Best Transit Routes")

    col1, col2, col3, col4, col5 = st.columns([1.3, 1.3, 1.3, 1.1, 1.0])
    with col1:
        origin_countries = sorted(master_df["Country"].unique())
        default_idx = origin_countries.index("India") if "India" in origin_countries else 0
        from_country = st.selectbox("🛫 FROM (Origin Country)", origin_countries, index=default_idx)
        from_continent = master_df[master_df["Country"] == from_country]["Continent"].iloc[0]

    with col2:
        dest_countries = ["All Destination Countries 🌍"] + sorted(
            [c for c in master_df["DestinationCountry"].unique() if c != "Unknown"]
        )
        to_country = st.selectbox("🛬 TO (Destination Country)", dest_countries)

    with col3:
        categories = ["All Categories ✨"] + sorted(master_df["AttractionTypeName"].unique())
        sel_cat = st.selectbox("🎡 EXPERIENCE CATEGORY", categories)

    with col4:
        visit_modes = sorted(master_df["VisitModeLabel"].unique())
        travelers_mode = st.selectbox("👥 TRAVELLERS & CLASS", visit_modes)

    with col5:
        currency = st.selectbox("💱 CURRENCY", ["INR (₹)", "USD ($)"])

    f1, f2, f3 = st.columns([1.5, 1.5, 1.2])
    with f1:
        min_rating = st.slider("⭐ Minimum Traveler Rating", 1.0, 5.0, 3.5, 0.1)
    with f2:
        num_days = st.slider("📅 Trip Duration (Days)", 1, 10, 3)
    with f3:
        sort_by = st.selectbox("🔃 Sort Packages By", ["Highest Rated ⭐", "Lowest Price 💰", "Most Popular 🔥"])

    st.markdown("</div>", unsafe_allow_html=True)

    # Query Matching Packages
    packages_df = explore_by_country(
        master_df, from_country, from_continent, to_country, sel_cat, min_rating, travelers_mode
    )

    if packages_df.empty:
        st.warning("No packages found for this route & filter. Try selecting 'All Destination Countries 🌍' or lowering the rating filter.")
    else:
        # Scale local stay/activity cost by number of days
        daily_addon_usd = (num_days - 1) * 45
        packages_df["PackageUSD"] = packages_df["EstCostUSD"] + daily_addon_usd
        packages_df["PackageINR"] = packages_df["PackageUSD"] * 84

        if sort_by == "Lowest Price 💰":
            packages_df = packages_df.sort_values(by="PackageUSD", ascending=True)
        elif sort_by == "Most Popular 🔥":
            packages_df = packages_df.sort_values(by="TotalVisits", ascending=False)
        else:
            packages_df = packages_df.sort_values(by=["AvgRating", "TotalVisits"], ascending=False)

        # Summary Strip
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("📦 Available Packages", f"{len(packages_df)}")
        s2.metric("⭐ Avg Package Rating", f"{packages_df['AvgRating'].mean():.2f} / 5.0")
        if currency == "INR (₹)":
            s3.metric("🏷️ Starting From", f"₹{int(packages_df['PackageINR'].min()):,}")
        else:
            s3.metric("🏷️ Starting From", f"${int(packages_df['PackageUSD'].min()):,}")
        s4.metric("🚀 Recommended Transit", packages_df["BestTransport"].mode()[0].split("+")[0].strip())

        st.markdown(f"### 🔥 Best {num_days}-Day Packages from **{from_country}**")

        # Display Packages in MakeMyTrip 3-Column Grid
        cols = st.columns(3)
        for idx, (_, row) in enumerate(packages_df.head(12).iterrows()):
            price_display = (
                f"₹{int(row['PackageINR']):,}" if currency == "INR (₹)" else f"${int(row['PackageUSD']):,}"
            )
            with cols[idx % 3]:
                st.markdown(
                    f"""
                    <div class="mmt-card">
                        <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
                            <span style="font-size:0.82rem; font-weight:700;">{row['AttractionTypeName']}</span>
                            <span class="mmt-rating-badge">★ {row['AvgRating']:.1f} / 5 ({int(row['TotalVisits'])})</span>
                        </div>
                        <h4>{row['Attraction']}</h4>
                        <p>📍 <strong>{row['DestinationCity']}, {row['DestinationCountry']}</strong> • {num_days}D/{max(1, num_days-1)}N</p>
                        <div><span class="mmt-transit-pill">{row['BestTransport']}</span></div>
                        <p style="font-size:0.84rem; margin-top:6px;">📌 {row['AttractionAddress']}</p>
                        <div class="mmt-price-box">
                            <span>{price_display} <small style="font-weight:400; color:#FFFFFF !important;">/ person</small></span>
                            <span>✈️ Included</span>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
                if st.button(f"➕ Add to My Trips", key=f"book_{row['AttractionId']}_{idx}"):
                    st.session_state.shortlist.append(
                        {
                            "Attraction": row["Attraction"],
                            "Destination": f"{row['DestinationCity']}, {row['DestinationCountry']}",
                            "Category": row["AttractionTypeName"],
                            "Days": num_days,
                            "Rating": round(row["AvgRating"], 2),
                            "Estimated Price": price_display,
                            "Best Transport": row["BestTransport"],
                        }
                    )
                    st.toast(f"✅ Added {row['Attraction']} to My Trips!")

        with st.expander("📊 View All Matching Packages in Full Table"):
            tbl = pd.DataFrame({
                "Place / Attraction": packages_df["Attraction"],
                "City": packages_df["DestinationCity"],
                "Country": packages_df["DestinationCountry"],
                "Category": packages_df["AttractionTypeName"],
                "Rating ⭐": packages_df["AvgRating"].round(2),
                "Reviews": packages_df["TotalVisits"],
                f"Price ({num_days} Days)": (
                    packages_df["PackageINR"].apply(lambda x: f"₹{int(x):,}")
                    if currency == "INR (₹)"
                    else packages_df["PackageUSD"].apply(lambda x: f"${int(x):,}")
                ),
                "Best Mode of Transport": packages_df["BestTransport"],
            })
            st.dataframe(tbl, use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# TAB 2: SMART SATISFACTION & RATING PREDICTOR (REGRESSION)
# -----------------------------------------------------------------------------
with tab2:
    st.subheader("✈️ AI Trip Experience & Satisfaction Predictor")
    st.write("Check expected traveler satisfaction before booking your flight and itinerary.")

    m1, m2 = st.columns(2)
    m1.metric("📉 Regression RMSE", reg_metrics["RMSE"])
    m2.metric("📈 Regression R² Score", reg_metrics["R2"])

    c1, c2, c3 = st.columns(3)
    cont = c1.selectbox("🌍 Origin Continent", sorted(encoders["Continent"].classes_))
    reg = c1.selectbox("🗺️ Origin Region", sorted(master_df[master_df["Continent"] == cont]["Region"].unique()))
    coun = c1.selectbox("🏳️ Origin Country", sorted(master_df[master_df["Region"] == reg]["Country"].unique()))
    dest = c2.selectbox("✈️ Destination City", sorted(encoders["DestinationCity"].classes_))
    atype = c2.selectbox("🎡 Attraction Category", sorted(encoders["AttractionTypeName"].classes_))
    month = c3.slider("📅 Travel Month", 1, 12, 12)
    u_avg = c3.slider("👤 Your Past Avg Rating", 1.0, 5.0, float(master_df["Rating"].mean()), 0.1)

    if st.button("🚀 Predict Trip Satisfaction"):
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
        st.success(f"🎯 Forecasted Traveler Rating: **{pred:.2f} / 5.00 ⭐**")

# -----------------------------------------------------------------------------
# TAB 3: TRAVELER PERSONA CLASSIFIER (CLASSIFICATION)
# -----------------------------------------------------------------------------
with tab3:
    st.subheader("🧳 Traveler Segment & Visit Mode Classifier")
    m1, m2 = st.columns(2)
    m1.metric("🎯 Classifier Accuracy", f"{clf_metrics['Accuracy']}%")
    m2.metric("⚖️ Macro F1 Score", clf_metrics["F1"])

    c1, c2 = st.columns(2)
    cont = c1.selectbox("🌍 Continent", sorted(encoders["Continent"].classes_), key="c_cont")
    reg = c1.selectbox("🗺️ Region", sorted(master_df[master_df["Continent"] == cont]["Region"].unique()), key="c_reg")
    coun = c1.selectbox("🏳️ Country", sorted(master_df[master_df["Region"] == reg]["Country"].unique()), key="c_coun")
    dest = c2.selectbox("🏝️ Destination City", sorted(encoders["DestinationCity"].classes_), key="c_dest")
    atype = c2.selectbox("🪂 Experience Category", sorted(encoders["AttractionTypeName"].classes_), key="c_type")
    month = c2.slider("🗓️ Month of Travel", 1, 12, 8, key="c_month")

    if st.button("🔍 Predict Traveler Type"):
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
        st.success(f"🏷️ Predicted Traveler Profile: **{label}**")

        prob_df = pd.DataFrame({"Mode": encoders["VisitModeLabel"].classes_, "Probability (%)": np.round(probs * 100, 1)})
        fig_p = px.bar(prob_df, x="Probability (%)", y="Mode", orientation="h", color="Probability (%)", color_continuous_scale="Blues")
        fig_p.update_layout(font=dict(color="#000000"), title_font=dict(color="#000000"), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        fig_p.update_xaxes(tickfont=dict(color="#000000"), title_font=dict(color="#000000"))
        fig_p.update_yaxes(tickfont=dict(color="#000000"), title_font=dict(color="#000000"))
        st.plotly_chart(fig_p, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: MARKET & ROUTE TRENDS (EDA)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("📊 Global Tourism Demand & Popular Categories")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("🧾 Total Bookings", f"{len(master_df):,}")
    k2.metric("👤 Active Travelers", f"{master_df['UserId'].nunique():,}")
    k3.metric("🏛️ Listed Places", f"{master_df['AttractionId'].nunique():,}")
    k4.metric("⭐ Platform Rating", f"{master_df['Rating'].mean():.2f} / 5.0")

    g1, g2 = st.columns(2)
    with g1:
        top_types = master_df["AttractionTypeName"].value_counts().head(10).reset_index()
        top_types.columns = ["Category", "Bookings"]
        fig1 = px.bar(top_types, x="Bookings", y="Category", orientation="h", title="🪂 Most Booked Categories", color="Bookings", color_continuous_scale="Blues")
        fig1.update_layout(font=dict(color="#000000"), title_font=dict(color="#000000"), paper_bgcolor="#FFFFFF", plot_bgcolor="#FFFFFF")
        fig1.update_xaxes(tickfont=dict(color="#000000"), title_font=dict(color="#000000"))
        fig1.update_yaxes(tickfont=dict(color="#000000"), title_font=dict(color="#000000"))
        st.plotly_chart(fig1, use_container_width=True)
    with g2:
        modes = master_df["VisitModeLabel"].value_counts().reset_index()
        modes.columns = ["Mode", "Count"]
        fig2 = px.pie(modes, names="Mode", values="Count", hole=0.45, title="🚃 Traveler Segment Share")
        fig2.update_layout(font=dict(color="#000000"), title_font=dict(color="#000000"), paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 5: MY TRIPS / SHORTLISTED ITINERARY
# -----------------------------------------------------------------------------
with tab5:
    st.subheader("🎒 My Saved Holiday Itinerary")
    if not st.session_state.shortlist:
        st.info("Your trip shortlist is empty! Go to **🏖️ Holiday & Country Packages** and click **➕ Add to My Trips** on any package.")
    else:
        saved_df = pd.DataFrame(st.session_state.shortlist)
        st.dataframe(saved_df, use_container_width=True, hide_index=True)

        col_a, col_b = st.columns([1, 4])
        with col_a:
            if st.button("🗑️ Clear My Trips"):
                st.session_state.shortlist = []
                st.rerun()
        with col_b:
            csv_data = saved_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "📥 Download Itinerary (CSV)",
                data=csv_data,
                file_name="mytrip_ai_itinerary.csv",
                mime="text/csv",
            )
