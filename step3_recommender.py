import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

CATEGORY_BASE_USD = {
    "Beaches": 45,
    "Temples": 35,
    "Ancient Ruins": 55,
    "Volcanoes": 95,
    "National Parks": 80,
    "Waterfalls": 40,
    "Caves": 75,
    "Water Parks": 65,
    "Museums": 30,
    "History Museums": 30,
    "Art Museums": 35,
    "Historic Sites": 40,
    "Points of Interest & Landmarks": 35,
    "Nature & Wildlife Areas": 70,
    "Spas": 85,
    "Ballets": 60,
    "Shopping": 50,
}

MODE_MULTIPLIER = {
    "💼 Business": 1.45,
    "💑 Couples": 1.25,
    "👨‍👩‍👧‍👦 Family": 1.60,
    "👯 Friends": 1.15,
    "🎒 Solo": 0.85,
}


def get_item_catalog(df):
    return (
        df.groupby(
            [
                "AttractionId",
                "Attraction",
                "DestinationCity",
                "DestinationCountry",
                "DestinationContinent",
                "AttractionTypeName",
                "AttractionAddress",
            ]
        )
        .agg(AvgRating=("Rating", "mean"), TotalVisits=("TransactionId", "count"))
        .reset_index()
    )


def estimate_trip_logistics(row, origin_country, origin_continent, visit_mode):
    dest_country = row["DestinationCountry"]
    dest_continent = row["DestinationContinent"]
    attr_type = row["AttractionTypeName"]

    # Determine transit distance tier & base flight/rail fare
    if origin_country == dest_country:
        transit_cost = 65
        if any(k in attr_type.lower() for k in ["national park", "volcano", "scenic", "nature"]):
            best_transport = "🚝 Scenic Express Rail + Local Jeep"
        elif any(k in attr_type.lower() for k in ["shopping", "museum", "historic", "ballet", "landmark"]):
            best_transport = "🚃 Heritage Tram / City Metro Pass"
        else:
            best_transport = "🚝 Intercity Train + Local Shuttle"
    elif origin_continent == dest_continent:
        transit_cost = 240
        if any(k in attr_type.lower() for k in ["cave", "volcano", "beach", "waterfall"]):
            best_transport = "✈️ Short-Haul Flight + 🪂 Adventure Transfer"
        else:
            best_transport = "✈️ Regional Flight + 🚝 Airport Express Rail"
    else:
        transit_cost = 780
        if any(k in attr_type.lower() for k in ["cave", "volcano", "national park", "nature"]):
            best_transport = "✈️ International Flight + 🪂 Guided Excursion"
        else:
            best_transport = "✈️ International Flight + 🚝 High-Speed Rail"

    local_exp_cost = CATEGORY_BASE_USD.get(attr_type, 50)
    multiplier = MODE_MULTIPLIER.get(visit_mode, 1.0)
    total_usd = round((transit_cost + local_exp_cost) * multiplier)
    total_inr = total_usd * 84

    return total_usd, total_inr, best_transport


def explore_by_country(df, origin_country, origin_continent, dest_country, category_filter, min_rating, visit_mode):
    catalog = get_item_catalog(df)

    if dest_country != "All Destination Countries 🌍":
        catalog = catalog[catalog["DestinationCountry"] == dest_country]

    if category_filter != "All Categories ✨":
        catalog = catalog[catalog["AttractionTypeName"] == category_filter]

    catalog = catalog[catalog["AvgRating"] >= min_rating].copy()
    if catalog.empty:
        return catalog

    costs_usd, costs_inr, transports = [], [], []
    for _, row in catalog.iterrows():
        usd, inr, mode_str = estimate_trip_logistics(row, origin_country, origin_continent, visit_mode)
        costs_usd.append(usd)
        costs_inr.append(inr)
        transports.append(mode_str)

    catalog["EstCostUSD"] = costs_usd
    catalog["EstCostINR"] = costs_inr
    catalog["BestTransport"] = transports
    return catalog.sort_values(by=["AvgRating", "TotalVisits"], ascending=False)


def recommend_for_user(df, user_id, top_n=6):
    catalog = get_item_catalog(df)
    user_item = df.pivot_table(index="UserId", columns="AttractionId", values="Rating").fillna(0)
    sim_matrix = pd.DataFrame(cosine_similarity(user_item.T), index=user_item.columns, columns=user_item.columns)

    visited = df[df["UserId"] == user_id][["AttractionId", "Attraction", "AttractionTypeName", "Rating"]]
    liked_ids = visited[visited["Rating"] >= 4.0]["AttractionId"].tolist() or visited["AttractionId"].tolist()

    scores = sim_matrix[liked_ids].mean(axis=1).drop(labels=visited["AttractionId"].tolist(), errors="ignore")
    top_ids = scores.sort_values(ascending=False).head(top_n).index.tolist()

    recs = catalog[catalog["AttractionId"].isin(top_ids)].copy()
    recs["MatchScore"] = recs["AttractionId"].map(scores)
    return visited, recs.sort_values(by="MatchScore", ascending=False)
