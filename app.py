import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from step1_data_pipeline import build_master_dataset
from step2_ml_models import train_models
from step3_recommender import recommend_by_persona, recommend_for_user

st.set_page_config(page_title="WanderLens AI ✈️", page_icon="✈️", layout="wide")

st.markdown(
    """
<style>
    .stApp { background: linear-gradient(135deg, #F0F9FF 0%, #E0F2FE 55%, #FFF7ED 100%); }
    .banner {
        background: linear-gradient(90deg, #006D77 0%, #028090 55%, #E29578 100%);
        padding: 1.6rem; border-radius: 14px; color: white; text-align: center; margin-bottom: 1.2rem;
    }
    .card {
        background: white; padding: 1rem; border-radius: 12px;
        border-top: 4px solid #E29578; box-shadow: 0 4px 10px rgba(0,0,0,0.06); margin-bottom: 1rem;
    }
</style>
<div class="banner">
    <h1>✈️ WanderLens AI: Tourism Experience Analytics 🪂</h1>
    <p>9-Table Relational Warehouse • Air ✈️ • Scenic Rail 🚝 • Heritage Trams 🚃 • Adventure 🪂</p>
</div>
""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("🧭 Navigation")
    tab = st.radio(
        "Choose Module:",
        ["📊 1. EDA & Schema", "⭐ 2. Rating Regression", "🧳 3. Mode Classifier", "🗺️ 4. Recommender"],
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

if tab == "📊 1. EDA & Schema":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🧾 Transactions", f"{len(master_df):,}")
    c2.metric("👤 Travelers", f"{master_df['UserId'].nunique():,}")
    c3.metric("🏛️ Attractions", f"{master_df['AttractionId'].nunique():,}")
    c4.metric("⭐ Avg Rating", f"{master_df['Rating'].mean():.2f} / 5.0")

    col1, col2 = st.columns(2)
    with col1:
        top_types = master_df["AttractionTypeName"].value_counts().head(10).reset_index()
        top_types.columns = ["Type", "Visits"]
        st.plotly_chart(
            px.bar(top_types, x="Visits", y="Type", orientation="h", title="🪂 Top Attraction Types"),
            use_container_width=True,
        )
    with col2:
        modes = master_df["VisitModeLabel"].value_counts().reset_index()
        modes.columns = ["Mode", "Count"]
        st.plotly_chart(
            px.pie(modes, names="Mode", values="Count", hole=0.45, title="🚃 Visit Modes"),
            use_container_width=True,
        )

elif tab == "⭐ 2. Rating Regression":
    m1, m2 = st.columns(2)
    m1.metric("📉 RMSE", reg_metrics["RMSE"])
    m2.metric("📈 R² Score", reg_metrics["R2"])

    c1, c2, c3 = st.columns(3)
    cont = c1.selectbox("🌍 Continent", sorted(encoders["Continent"].classes_))
    reg = c1.selectbox("🗺️ Region", sorted(master_df[master_df["Continent"] == cont]["Region"].unique()))
    coun = c1.selectbox("🏳️ Country", sorted(master_df[master_df["Region"] == reg]["Country"].unique()))
    dest = c2.selectbox("✈️ Destination City", sorted(encoders["DestinationCity"].classes_))
    atype = c2.selectbox("🎡 Attraction Type", sorted(encoders["AttractionTypeName"].classes_))
    month = c3.slider("📅 Month", 1, 12, 7)
    u_avg = c3.slider("👤 User Avg Rating", 1.0, 5.0, float(master_df["Rating"].mean()), 0.1)

    if st.button("🚀 Forecast Rating"):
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

elif tab == "🧳 3. Mode Classifier":
    m1, m2 = st.columns(2)
    m1.metric("🎯 Accuracy", f"{clf_metrics['Accuracy']}%")
    m2.metric("⚖️ Macro F1", clf_metrics["F1"])

    c1, c2 = st.columns(2)
    cont = c1.selectbox("🌍 Continent", sorted(encoders["Continent"].classes_), key="c_cont")
    reg = c1.selectbox("🗺️ Region", sorted(master_df[master_df["Continent"] == cont]["Region"].unique()), key="c_reg")
    coun = c1.selectbox("🏳️ Country", sorted(master_df[master_df["Region"] == reg]["Country"].unique()), key="c_coun")
    dest = c2.selectbox("🏝️ Destination City", sorted(encoders["DestinationCity"].classes_), key="c_dest")
    atype = c2.selectbox("🪂 Attraction Type", sorted(encoders["AttractionTypeName"].classes_), key="c_type")
    month = c2.slider("🗓️ Month", 1, 12, 8, key="c_month")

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

        prob_df = pd.DataFrame({"Mode": encoders["VisitModeLabel"].classes_, "Prob (%)": np.round(probs * 100, 1)})
        st.plotly_chart(px.bar(prob_df, x="Prob (%)", y="Mode", orientation="h"), use_container_width=True)

elif tab == "🗺️ 4. Recommender":
    rec_type = st.radio("Mode:", ["🎯 Persona Filter", "👤 User Collaborative Filter"], horizontal=True)

    if rec_type == "🎯 Persona Filter":
        c1, c2, c3 = st.columns(3)
        d_city = c1.selectbox("📍 City", ["All Cities 🌍"] + sorted(master_df["DestinationCity"].unique()))
        a_type = c2.selectbox("🎡 Type", ["All Types ✨"] + sorted(master_df["AttractionTypeName"].unique()))
        v_mode = c3.selectbox("🧳 Visit Mode", sorted(master_df["VisitModeLabel"].unique()))

        if st.button("✨ Recommend Attractions"):
            recs = recommend_by_persona(master_df, d_city, a_type, v_mode)
            cols = st.columns(3)
            for i, (_, row) in enumerate(recs.iterrows()):
                with cols[i % 3]:
                    st.markdown(
                        f"<div class='card'><h4>{row['Attraction']}</h4>"
                        f"<p>📍 {row['DestinationCity']} | 🎡 {row['AttractionTypeName']}<br>"
                        f"⭐ <b>{row['AvgRating']:.2f}/5.0</b> ({int(row['TotalVisits'])} visits)</p></div>",
                        unsafe_allow_html=True,
                    )
    else:
        users = sorted(master_df["UserId"].value_counts()[lambda x: x >= 2].index.tolist())
        uid = st.selectbox("👤 Select UserId:", users[:500])
        if st.button("🤝 Get Personalized Matches"):
            visited, recs = recommend_for_user(master_df, uid)
            st.write("**Past Visits:**")
            st.dataframe(visited, use_container_width=True)
            st.write("**Recommended Next Stops:**")
            cols = st.columns(3)
            for i, (_, row) in enumerate(recs.iterrows()):
                with cols[i % 3]:
                    st.markdown(
                        f"<div class='card'><h4>{row['Attraction']}</h4>"
                        f"<p>📍 {row['DestinationCity']} | 🔗 Match: <b>{row['MatchScore']*100:.1f}%</b><br>"
                        f"⭐ <b>{row['AvgRating']:.2f}/5.0</b></p></div>",
                        unsafe_allow_html=True,
                    )
