#!/usr/bin/env python3
"""
Таблиця поїздок для Tableau: 1 рядок = 1 поїздка (база аналізу, in_analysis = True).
Одне джерело для дашбордів з фільтрами: Tableau сам рахує точні медіани, частки й топи.

    pip install pantab
    python parquet_to_tableau.py                     # -> output/trips_tableau.hyper
    python parquet_to_tableau.py --csv               # -> output/trips_tableau.csv (якщо pantab не встановлюється)

Вхід: output/trips_clean.parquet (створює cyclistic_pipeline.py)
"""
import argparse
import os

import pandas as pd

CATEGORY_EN = {
    "Вокзал / транспортний вузол": "Transit hub",
    "Діловий центр": "Business district",
    "Адміністративний центр": "Civic center",
    "River North / Tech": "River North / Tech",
    "Культурний район": "Cultural district",
    "Magnificent Mile": "Magnificent Mile",
    "Gold Coast": "Gold Coast",
    "Набережна Мічиган": "Lakefront",
    "Музейний кампус": "Museum Campus",
}

COLUMNS = [
    "start_date", "month_num", "month_name", "season", "dow_num", "day_name", "day_type", "hour",
    "usertype", "gender_clean", "age", "age_group",
    "from_station_id", "from_station_name", "to_station_id", "to_station_name", "route_name",
    "is_round_trip", "duration_min", "duration_bucket",
]


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=os.path.join(here, "..", "output", "trips_clean.parquet"))
    p.add_argument("--categories", default=os.path.join(here, "..", "reference", "station_categories.csv"))
    p.add_argument("--csv", action="store_true", help="зберегти CSV замість .hyper")
    args = p.parse_args()

    df = pd.read_parquet(args.input, columns=COLUMNS + ["in_analysis"])
    df = df[df["in_analysis"]].drop(columns="in_analysis").rename(columns={"gender_clean": "gender"})

    # категорії станцій (англійською); станції поза довідником -> Other
    cats = pd.read_csv(args.categories)
    cat_map = dict(zip(cats["station_name"], cats["station_category"].map(CATEGORY_EN)))
    df["from_category"] = df["from_station_name"].map(cat_map).fillna("Other")
    df["to_category"] = df["to_station_name"].map(cat_map).fillna("Other")

    df["start_date"] = pd.to_datetime(df["start_date"])
    df["duration_min"] = df["duration_min"].round(2)
    df["age"] = df["age"].astype("float")  # NaN для невідомого віку
    for c in ["from_station_id", "to_station_id", "month_num", "dow_num", "hour"]:
        df[c] = df[c].astype("int32")
    for c in df.columns:
        if str(df[c].dtype) == "boolean":
            df[c] = df[c].fillna(False).astype(bool)
        elif df[c].dtype == object or str(df[c].dtype).startswith("str"):
            df[c] = df[c].astype(str)

    df = df.reset_index(drop=True)
    out_dir = os.path.normpath(os.path.dirname(args.input) or ".")
    if args.csv:
        out = os.path.join(out_dir, "trips_tableau.csv")
        df.to_csv(out, index=False, encoding="utf-8-sig")
    else:
        import pantab
        out = os.path.join(out_dir, "trips_tableau.hyper")
        pantab.frame_to_hyper(df, out, table="trips")
    print(f"Збережено {len(df):,} поїздок, {df.shape[1]} колонок -> {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
