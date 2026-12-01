#!/usr/bin/env python3
"""
Таблиця подій станцій для Tableau: баланс станцій з будь-якими фільтрами.

Кожна поїздка бази аналізу (in_analysis = True) дає 2 рядки:
    Departure — станція старту, час старту,      sign = -1
    Arrival   — станція фінішу, час завершення,  sign = +1
Баланс станції (прибуття − відправлення) у Tableau = SUM([Sign]).

    pip install pantab
    python station_events_tableau.py           # -> output/station_events.hyper
    python station_events_tableau.py --csv     # -> output/station_events.csv

Вхід: output/trips_clean.parquet (створює cyclistic_pipeline.py)
"""
import argparse
import os

import numpy as np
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
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


def period(hour: pd.Series) -> np.ndarray:
    return np.select([hour.between(6, 9), hour.between(10, 15), hour.between(16, 19)],
                     ["Morning 6-10", "Day 10-16", "Evening 16-20"], "Night 20-6")


def events(df: pd.DataFrame, side: str) -> pd.DataFrame:
    """side='from' -> відправлення (час старту), side='to' -> прибуття (час завершення)."""
    t = df["start_time"] if side == "from" else df["end_time"]
    e = pd.DataFrame({
        "event": "Departure" if side == "from" else "Arrival",
        "sign": -1 if side == "from" else 1,
        "station_id": df[f"{side}_station_id"].astype("int32"),
        "station_name": df[f"{side}_station_name"].astype(str),
        "event_date": t.dt.normalize(),
        "month_num": t.dt.month.astype("int32"),
        "month_name": t.dt.month_name(),
        "dow_num": (t.dt.dayofweek + 1).astype("int32"),   # 1 = Monday ... 7 = Sunday
        "day_name": t.dt.day_name(),
        "hour": t.dt.hour.astype("int32"),
        "usertype": df["usertype"].astype(str),
        "is_round_trip": df["is_round_trip"].fillna(False).astype(bool),
    })
    e["season"] = e["month_num"].map(SEASON)
    e["day_type"] = np.where(e["dow_num"] >= 6, "Weekend", "Weekday")
    e["period"] = period(e["hour"])
    return e


def main() -> None:
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--input", default=os.path.join(here, "..", "output", "trips_clean.parquet"))
    p.add_argument("--categories", default=os.path.join(here, "..", "reference", "station_categories.csv"))
    p.add_argument("--csv", action="store_true", help="зберегти CSV замість .hyper")
    args = p.parse_args()

    cols = ["start_time", "end_time", "from_station_id", "from_station_name",
            "to_station_id", "to_station_name", "usertype", "is_round_trip", "in_analysis"]
    df = pd.read_parquet(args.input, columns=cols)
    df = df[df["in_analysis"]]

    ev = pd.concat([events(df, "from"), events(df, "to")], ignore_index=True)

    cats = pd.read_csv(args.categories)
    cat_map = dict(zip(cats["station_name"], cats["station_category"].map(CATEGORY_EN)))
    ev["station_category"] = ev["station_name"].map(cat_map).fillna("Other")

    ev = ev[["event", "sign", "station_id", "station_name", "station_category",
             "event_date", "season", "month_num", "month_name", "dow_num", "day_name",
             "day_type", "hour", "period", "usertype", "is_round_trip"]].reset_index(drop=True)

    out_dir = os.path.normpath(os.path.dirname(args.input) or ".")
    if args.csv:
        out = os.path.join(out_dir, "station_events.csv")
        ev.to_csv(out, index=False, encoding="utf-8-sig")
    else:
        import pantab
        out = os.path.join(out_dir, "station_events.hyper")
        pantab.frame_to_hyper(ev, out, table="station_events")
    print(f"Збережено {len(ev):,} подій ({len(df):,} поїздок × 2), {ev.shape[1]} колонок "
          f"-> {out} ({os.path.getsize(out) / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
