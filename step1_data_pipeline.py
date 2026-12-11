import os
from pathlib import Path
import pandas as pd

MODE_EMOJI = {
    "Business": "💼 Business",
    "Couples": "💑 Couples",
    "Family": "👨‍👩‍👧‍👦 Family",
    "Friends": "👯 Friends",
    "Solo": "🎒 Solo",
}


def find_csv(base_name, uploaded_dict=None):
    key = base_name.lower()
    if uploaded_dict and uploaded_dict.get(key) is not None:
        return uploaded_dict[key]

    base_dir = Path(__file__).resolve().parent
    for search_dir in [base_dir / "data", base_dir]:
        if search_dir.exists():
            for fname in os.listdir(search_dir):
                if fname.lower() == f"{key}.csv":
                    return str(search_dir / fname)
    return None


def clean_table(source):
    df = None
    for enc in ["utf-8", "latin1", "cp1252"]:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            df = pd.read_csv(source, encoding=enc)
            break
        except UnicodeDecodeError:
            continue

    if df is None:
        if hasattr(source, "seek"):
            source.seek(0)
        df = pd.read_csv(source, encoding="utf-8", errors="replace")

    df.columns = [c.strip() for c in df.columns]
    df = df.dropna(how="all").copy()

    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].astype(str).str.strip()
            df = df[(df[col] != "-") & (df[col].str.lower() != "nan")]
        if col.endswith("Id") or col in ["Rating", "VisitYear", "VisitMonth", "VisitMode"]:
            num = pd.to_numeric(df[col], errors="coerce")
            if num.notna().sum() > len(df) * 0.5:
                df[col] = num
    return df


def build_master_dataset(uploaded_dict=None):
    required = ["transaction", "user", "item", "city", "country", "region", "continent", "mode", "type"]
    tables = {}
    missing = []

    for name in required:
        path = find_csv(name, uploaded_dict)
        if path is None:
            missing.append(f"{name}.csv")
        else:
            tables[name] = clean_table(path)

    if missing:
        return None, tables, missing

    tx = tables["transaction"].dropna(subset=["UserId", "AttractionId"]).copy()
    user = tables["user"].drop_duplicates(subset=["UserId"]).copy()
    item = tables["item"].drop_duplicates(subset=["AttractionId"]).copy()
    city = tables["city"].drop_duplicates(subset=["CityId"]).copy()
    country = tables["country"].drop_duplicates(subset=["CountryId"]).copy()
    region = tables["region"].drop_duplicates(subset=["RegionId"]).copy()
    continent = tables["continent"].drop_duplicates(subset=["ContinentId"]).copy()
    mode = tables["mode"].drop_duplicates().copy()
    atype = tables["type"].drop_duplicates().copy()

    m_id, m_name = mode.columns[0], mode.columns[1]
    mode = mode.rename(columns={m_id: "VisitModeId", m_name: "VisitModeName"})

    t_id, t_name = atype.columns[0], atype.columns[1]
    atype = atype.rename(columns={t_id: "AttractionTypeId", t_name: "AttractionTypeName"})

    if pd.api.types.is_numeric_dtype(tx["VisitMode"]):
        tx = tx.merge(mode, left_on="VisitMode", right_on="VisitModeId", how="left")
    else:
        tx["VisitModeName"] = tx["VisitMode"].astype(str)
    tx["VisitModeLabel"] = tx["VisitModeName"].map(MODE_EMOJI).fillna(tx["VisitModeName"])

    # User Origin Geography (City -> Country -> Region -> Continent)
    user_geo = (
        user.merge(city[["CityId", "CityName"]].rename(columns={"CityName": "UserCity"}), on="CityId", how="left")
        .merge(country[["CountryId", "Country"]], on="CountryId", how="left")
        .merge(region[["RegionId", "Region"]], on="RegionId", how="left")
        .merge(continent[["ContinentId", "Continent"]], on="ContinentId", how="left")
    )

    # Destination Geography (AttractionCityId -> City -> Country -> Continent)
    dest_geo = (
        city[["CityId", "CityName", "CountryId"]]
        .rename(columns={"CityId": "AttractionCityId", "CityName": "DestinationCity", "CountryId": "DestCountryId"})
        .merge(
            country[["CountryId", "Country", "RegionId"]].rename(
                columns={"CountryId": "DestCountryId", "Country": "DestinationCountry", "RegionId": "DestRegionId"}
            ),
            on="DestCountryId",
            how="left",
        )
        .merge(
            region[["RegionId", "ContinentId"]].rename(
                columns={"RegionId": "DestRegionId", "ContinentId": "DestContinentId"}
            ),
            on="DestRegionId",
            how="left",
        )
        .merge(
            continent[["ContinentId", "Continent"]].rename(
                columns={"ContinentId": "DestContinentId", "Continent": "DestinationContinent"}
            ),
            on="DestContinentId",
            how="left",
        )
    )

    item_full = item.merge(dest_geo, on="AttractionCityId", how="left").merge(
        atype, on="AttractionTypeId", how="left"
    )

    master = tx.merge(user_geo, on="UserId", how="inner").merge(item_full, on="AttractionId", how="inner")

    fill_cols = [
        "Continent",
        "Region",
        "Country",
        "UserCity",
        "DestinationCity",
        "DestinationCountry",
        "DestinationContinent",
        "AttractionTypeName",
        "VisitModeLabel",
    ]
    for col in fill_cols:
        master[col] = master[col].fillna("Unknown")

    master["Rating"] = pd.to_numeric(master["Rating"], errors="coerce")
    master = master.dropna(subset=["Rating"])
    master["VisitMonth"] = pd.to_numeric(master["VisitMonth"], errors="coerce").fillna(6).astype(int)

    u_stats = master.groupby("UserId")["Rating"].agg(UserAvgRating="mean", UserTrips="count").reset_index()
    i_stats = master.groupby("AttractionId")["Rating"].agg(ItemAvgRating="mean", ItemVisits="count").reset_index()
    master = master.merge(u_stats, on="UserId", how="left").merge(i_stats, on="AttractionId", how="left")

    return master, tables, []
