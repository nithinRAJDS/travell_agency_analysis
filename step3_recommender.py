import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity


def get_item_catalog(df):
    return (
        df.groupby(["AttractionId", "Attraction", "DestinationCity", "AttractionTypeName", "AttractionAddress"])
        .agg(AvgRating=("Rating", "mean"), TotalVisits=("TransactionId", "count"))
        .reset_index()
    )


def recommend_by_persona(df, dest_city, attr_type, visit_mode, top_n=6):
    catalog = get_item_catalog(df)
    mode_scores = (
        df[df["VisitModeLabel"] == visit_mode]
        .groupby("AttractionId")["Rating"]
        .mean()
        .reset_index()
        .rename(columns={"Rating": "ModeAvg"})
    )
    recs = catalog.merge(mode_scores, on="AttractionId", how="left")
    recs["ModeAvg"] = recs["ModeAvg"].fillna(recs["AvgRating"])

    if dest_city != "All Cities 🌍":
        recs = recs[recs["DestinationCity"] == dest_city]
    if attr_type != "All Types ✨":
        recs = recs[recs["AttractionTypeName"] == attr_type]

    recs["HybridScore"] = 0.65 * recs["ModeAvg"] + 0.35 * recs["AvgRating"]
    return recs.sort_values(by=["HybridScore", "TotalVisits"], ascending=False).head(top_n)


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
