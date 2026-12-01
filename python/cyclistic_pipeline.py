#!/usr/bin/env python3
"""
Cyclistic (Divvy 2019): очищення поїздок + агреговані таблиці для Power BI / Tableau.

Запуск:
    python cyclistic_pipeline.py --input "data/Divvy_Trips_2019_Q*.csv" --out output
    python cyclistic_pipeline.py --input data --out output --cap-min 120   # інший поріг

Результат (папка --out):
    trips_clean.parquet        — поїздки з усіма прапорцями (рівень 1 рядок = 1 поїздка)
    data_quality_summary.csv   — скільки рядків відсіяло кожне правило
    agg_cube.csv               — адитивний куб (дата × година × тип × стать × вік) для фільтрів у BI
    agg_by_dimension.csv       — медіани/квартилі/частки часу за місяцем, годиною, днем тижня, статтю, віком...
    agg_hour_daytype.csv       — година × будні/вихідні: поїздки, медіани, частки часу
    agg_daily_rhythm.csv       — «Ритм доби»: сезон × тип дня × (день тижня) × година, (без «All year»/«All days»: агрегуються в Tableau)
    agg_age_gender.csv         — зведена таблиця вік × стать у межах типу користувача
    agg_station_start.csv / agg_station_end.csv — станції (топи, медіани, категорія)
    agg_station_flow.csv       — баланс станцій: прибуття − відправлення (будні/вихідні × період доби)
    agg_station_time.csv       — станції відправлення × сезон × місяць × день тижня (для фільтрів)
    agg_routes.csv             — маршрути from→to
    agg_routes_time.csv        — топ-маршрути × сезон × місяць × день тижня (для фільтрів)
    agg_route_summary.csv      — кругові поїздки, унікальні маршрути, концентрація маршрутів
    agg_duration_hist.csv      — розподіл тривалості по 1 хв (для гістограм/box-plot)
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

# ----------------------------------------------------------------------------
# Параметри очищення
# ----------------------------------------------------------------------------
MIN_SEC = 60            # < 60 с: фальстарт / технічне перепідключення (Divvy сам так визначає)
FALSE_START_SEC = 120   # повернув на ту ж станцію швидше ніж за 2 хв — не поїздка
CAP_MIN = 180           # аналітична межа: денний абонемент Divvy 2019 = 3 год
HARD_MAX_SEC = 86_400   # > 24 год: втрачений / не задокований велосипед — некоректний запис
AGE_MIN, AGE_MAX = 16, 90  # Divvy дозволяє їздити з 16; >90 — майже напевно помилка введення

# Стандартні назви колонок. Q1/Q3/Q4 2019 мають короткі назви, Q2 2019 — довгі.
COLUMN_MAP = {
    "trip_id": "trip_id", "start_time": "start_time", "end_time": "end_time",
    "bikeid": "bike_id", "tripduration": "tripduration",
    "from_station_id": "from_station_id", "from_station_name": "from_station_name",
    "to_station_id": "to_station_id", "to_station_name": "to_station_name",
    "usertype": "usertype", "gender": "gender", "birthyear": "birthyear",
    "01 - Rental Details Rental ID": "trip_id",
    "01 - Rental Details Local Start Time": "start_time",
    "01 - Rental Details Local End Time": "end_time",
    "01 - Rental Details Bike ID": "bike_id",
    "01 - Rental Details Duration In Seconds Uncapped": "tripduration",
    "03 - Rental Start Station ID": "from_station_id",
    "03 - Rental Start Station Name": "from_station_name",
    "02 - Rental End Station ID": "to_station_id",
    "02 - Rental End Station Name": "to_station_name",
    "User Type": "usertype",
    "Member Gender": "gender",
    "05 - Member Details Member Birthday Year": "birthyear",
}
STD_COLS = ["trip_id", "start_time", "end_time", "bike_id", "tripduration",
            "from_station_id", "from_station_name", "to_station_id", "to_station_name",
            "usertype", "gender", "birthyear"]

AGE_BINS = [(16, 17, "16-17"), (18, 25, "18-25"), (26, 40, "26-40"),
            (41, 55, "41-55"), (56, 70, "56-70"), (71, AGE_MAX, "71+")]
AGE_ORDER = [b[2] for b in AGE_BINS] + ["Unknown"]
DUR_BUCKETS = [0, 5, 10, 15, 20, 30, 45, 60, 120, 180, np.inf]
DUR_LABELS = ["0-5", "5-10", "10-15", "15-20", "20-30", "30-45", "45-60",
              "60-120", "120-180", "180+"]
SEASON = {12: "Winter", 1: "Winter", 2: "Winter", 3: "Spring", 4: "Spring", 5: "Spring",
          6: "Summer", 7: "Summer", 8: "Summer", 9: "Autumn", 10: "Autumn", 11: "Autumn"}


# ----------------------------------------------------------------------------
# 1. Завантаження
# ----------------------------------------------------------------------------
def read_one(path: str) -> pd.DataFrame:
    # thousands=',' — у Divvy 2019 tripduration записано як "1,207.0"
    df = pd.read_csv(path, thousands=",", low_memory=False)
    df.columns = [c.strip() for c in df.columns]
    renamed = df.rename(columns=COLUMN_MAP)
    if set(STD_COLS).issubset(renamed.columns):
        df = renamed[STD_COLS]
    elif df.shape[1] == len(STD_COLS):  # незнайомі заголовки, але той самий порядок
        print(f"  ! {os.path.basename(path)}: невідомі заголовки, мапінг за позицією")
        df.columns = STD_COLS
    else:
        sys.exit(f"Не впізнано структуру файлу {path}: {list(df.columns)}")
    df["source_file"] = os.path.basename(path)
    return df


def load(input_path: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(input_path, "*.csv"))) if os.path.isdir(input_path) \
        else sorted(glob.glob(input_path))
    if not files:
        sys.exit(f"Не знайдено CSV за шляхом {input_path}")
    frames = []
    for f in files:
        d = read_one(f)
        print(f"  {os.path.basename(f)}: {len(d):,} рядків")
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


# ----------------------------------------------------------------------------
# 2. Очищення + прапорці (рядки НЕ видаляємо, а позначаємо — так видно вплив кожного правила)
# ----------------------------------------------------------------------------
def clean(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    n0 = len(df)

    # --- типи
    df["trip_id"] = pd.to_numeric(df["trip_id"], errors="coerce").astype("Int64")
    df["start_time"] = pd.to_datetime(df["start_time"], errors="coerce")
    df["end_time"] = pd.to_datetime(df["end_time"], errors="coerce")
    df["tripduration"] = pd.to_numeric(
        df["tripduration"].astype(str).str.replace(",", "", regex=False), errors="coerce")
    for c in ["bike_id", "from_station_id", "to_station_id"]:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype("Int64")
    df["birthyear"] = pd.to_numeric(df["birthyear"], errors="coerce")

    # --- дублікати trip_id (буває при перетині файлів кварталів)
    df = df.sort_values("start_time").drop_duplicates("trip_id", keep="first")
    dup_removed = n0 - len(df)

    # --- категоріальні
    df["usertype"] = df["usertype"].astype(str).str.strip().str.title().replace(
        {"Member": "Subscriber", "Casual": "Customer"})
    g = df["gender"].astype(str).str.strip().str.title()
    df["gender_clean"] = np.where(g.isin(["Male", "Female"]), g, "Unknown")

    # --- назви станцій: одна канонічна назва на station_id (найчастіша)
    for side in ["from", "to"]:
        sid, sname = f"{side}_station_id", f"{side}_station_name"
        df[sname] = df[sname].astype(str).str.strip()
    names = pd.concat([
        df[["from_station_id", "from_station_name"]].set_axis(["sid", "name"], axis=1),
        df[["to_station_id", "to_station_name"]].set_axis(["sid", "name"], axis=1)])
    canon = (names.groupby(["sid", "name"]).size().reset_index(name="n")
             .sort_values(["sid", "n"], ascending=[True, False])
             .drop_duplicates("sid").set_index("sid")["name"])
    df["from_station_name"] = df["from_station_id"].map(canon).fillna(df["from_station_name"])
    df["to_station_name"] = df["to_station_id"].map(canon).fillna(df["to_station_name"])

    # --- тривалість: tripduration (реальний час від системи) + перевірка через end-start
    calc_sec = (df["end_time"] - df["start_time"]).dt.total_seconds()
    df["duration_sec"] = df["tripduration"].fillna(calc_sec)
    df["duration_min"] = df["duration_sec"] / 60
    # розбіжність > 1 хв: переважно перехід на літній/зимовий час (локальний час без TZ)
    df["flag_duration_mismatch"] = (df["tripduration"] - calc_sec).abs() > 60

    # --- час
    st = df["start_time"]
    df["start_date"] = st.dt.date
    df["year"] = st.dt.year
    df["month_num"] = st.dt.month
    df["month_name"] = st.dt.month_name()
    df["dow_num"] = st.dt.dayofweek + 1              # 1 = Monday ... 7 = Sunday
    df["day_name"] = st.dt.day_name()
    df["is_weekend"] = df["dow_num"] >= 6
    df["day_type"] = np.where(df["is_weekend"], "Weekend", "Weekday")
    df["hour"] = st.dt.hour
    df["season"] = df["month_num"].map(SEASON)

    # --- вік (відносно року поїздки, а не сьогоднішньої дати!)
    age = df["year"] - df["birthyear"]
    df["flag_bad_birthyear"] = df["birthyear"].notna() & ~age.between(AGE_MIN, AGE_MAX)
    df["age"] = age.where(age.between(AGE_MIN, AGE_MAX)).astype("Int64")
    df["age_group"] = "Unknown"
    for lo, hi, lab in AGE_BINS:
        df.loc[df["age"].between(lo, hi), "age_group"] = lab
    df["demographics_known"] = (df["gender_clean"] != "Unknown") & (df["age_group"] != "Unknown")

    # --- маршрути
    df["is_round_trip"] = df["from_station_id"] == df["to_station_id"]
    df["route_id"] = df["from_station_id"].astype(str) + "-" + df["to_station_id"].astype(str)
    df["route_name"] = df["from_station_name"] + " → " + df["to_station_name"]
    df["duration_bucket"] = pd.cut(df["duration_min"], DUR_BUCKETS, labels=DUR_LABELS, right=False)

    # --- прапорці якості
    df["flag_missing_key"] = (df["start_time"].isna() | df["from_station_id"].isna()
                              | df["to_station_id"].isna() | df["duration_sec"].isna()
                              | ~df["usertype"].isin(["Subscriber", "Customer"]))
    df["flag_too_short"] = df["duration_sec"] < MIN_SEC
    df["flag_false_start"] = df["is_round_trip"] & (df["duration_sec"] < FALSE_START_SEC) & ~df["flag_too_short"]
    df["flag_over_24h"] = df["duration_sec"] > HARD_MAX_SEC
    df["flag_over_cap"] = (df["duration_sec"] > CAP_MIN * 60) & ~df["flag_over_24h"]

    # технічно коректна поїздка
    df["is_valid_trip"] = ~(df["flag_missing_key"] | df["flag_too_short"]
                            | df["flag_false_start"] | df["flag_over_24h"])
    # база для дашборду (додатково обрізаємо довгі «хвости»)
    df["in_analysis"] = df["is_valid_trip"] & ~df["flag_over_cap"]

    df.attrs["dup_removed"] = dup_removed
    return df


# ----------------------------------------------------------------------------
# 3. Агрегати
# ----------------------------------------------------------------------------
def quality_summary(df: pd.DataFrame) -> pd.DataFrame:
    rules = ["flag_missing_key", "flag_too_short", "flag_false_start", "flag_over_cap",
             "flag_over_24h", "flag_duration_mismatch", "flag_bad_birthyear"]
    out = []
    for ut, g in df.groupby("usertype"):
        row = {"usertype": ut, "rows_total": len(g)}
        row.update({r: int(g[r].sum()) for r in rules})
        row["gender_unknown"] = int((g["gender_clean"] == "Unknown").sum())
        row["age_unknown"] = int((g["age_group"] == "Unknown").sum())
        row["rows_valid_trip"] = int(g["is_valid_trip"].sum())
        row["rows_in_analysis"] = int(g["in_analysis"].sum())
        row["pct_kept"] = round(row["rows_in_analysis"] / len(g) * 100, 2)
        out.append(row)
    res = pd.DataFrame(out)
    res.attrs = {}
    return res


def _stats(g: pd.core.groupby.DataFrameGroupBy) -> pd.DataFrame:
    s = g["duration_min"]
    q = s.quantile([0.25, 0.5, 0.75]).unstack()
    q.columns = ["p25_min", "median_min", "p75_min"]
    base = pd.DataFrame({"trips": s.size(), "total_min": s.sum(), "avg_min": s.mean(),
                         "round_trips": g["is_round_trip"].sum()})
    return base.join(q)


def by_dimension(a: pd.DataFrame) -> pd.DataFrame:
    """Довга таблиця: одна вкладка BI → фільтр dimension."""
    dims = {  # dimension: (колонка значення, колонка сортування)
        "month": ("month_name", "month_num"),
        "hour": ("hour", "hour"),
        "weekday": ("day_name", "dow_num"),
        "day_type": ("day_type", "is_weekend"),
        "season": ("season", "month_num"),
        "gender": ("gender_clean", "gender_clean"),
        "age_group": ("age_group", "age_group"),
        "duration_bucket": ("duration_bucket", "duration_bucket"),
        "total": (None, None),
    }
    frames = []
    for dim, (vcol, scol) in dims.items():
        t = a.assign(_v="All") if vcol is None else a.assign(_v=a[vcol].astype(str))
        st = _stats(t.groupby(["_v", "usertype"], observed=True)).reset_index()
        st.insert(0, "dimension", dim)
        st = st.rename(columns={"_v": "dim_value"})
        if dim == "age_group":
            st["sort_key"] = st["dim_value"].map({k: i for i, k in enumerate(AGE_ORDER)})
        elif dim == "duration_bucket":
            st["sort_key"] = st["dim_value"].map({k: i for i, k in enumerate(DUR_LABELS)})
        elif dim == "season":
            st["sort_key"] = st["dim_value"].map({"Winter": 1, "Spring": 2, "Summer": 3, "Autumn": 4})
        elif scol in ("month_num", "dow_num", "hour"):
            st["sort_key"] = st["dim_value"].map(
                t.drop_duplicates("_v").set_index("_v")[scol].astype(int))
        else:
            st["sort_key"] = st["dim_value"].rank(method="dense").astype(int)
        frames.append(st)
    out = pd.concat(frames, ignore_index=True)
    grp = ["dimension", "dim_value"]
    # частка часу / поїздок між типами в межах одного значення (напр. липень: 55% часу — Customer)
    out["share_time_in_value"] = out["total_min"] / out.groupby(grp)["total_min"].transform("sum")
    out["share_trips_in_value"] = out["trips"] / out.groupby(grp)["trips"].transform("sum")
    # частка значення в межах типу (напр. 12% усіх поїздок Customer — у липні)
    out["share_trips_in_usertype"] = out["trips"] / out.groupby(["dimension", "usertype"])["trips"].transform("sum")
    out["round_trip_ratio"] = out["round_trips"] / out["trips"]
    return out.round(4)


def hour_daytype(a: pd.DataFrame) -> pd.DataFrame:
    """Година × будні/вихідні: поїздки, медіани, частки (для фільтра Day Type у BI)."""
    t = _stats(a.groupby(["day_type", "hour", "usertype"])).reset_index()
    t["share_time_in_value"] = t["total_min"] / t.groupby(["day_type", "hour"])["total_min"].transform("sum")
    t["share_trips_in_value"] = t["trips"] / t.groupby(["day_type", "hour"])["trips"].transform("sum")
    t["share_trips_in_usertype"] = t["trips"] / t.groupby(["day_type", "usertype"])["trips"].transform("sum")
    return t.round(4)


DAY_NAME = {1: "Monday", 2: "Tuesday", 3: "Wednesday", 4: "Thursday", 5: "Friday", 6: "Saturday", 7: "Sunday"}


def daily_rhythm(a: pd.DataFrame) -> pd.DataFrame:
    """Одна таблиця для дашборду «Ритм доби» з фільтрами Сезон і Тип дня.
    Кожна комбінація сезон × тип дня порахована окремо; «усі сезони / усі дні» Tableau збирає сам,
    але медіани коректні лише для одного сезону й одного типу дня (їх не можна підсумовувати).
      level = 'hour' — рядки для графіків за годинами (day_name = «All week»)
      level = 'day'  — рядки для теплової карти день тижня × година
    """
    t = a[["season", "day_type", "dow_num", "hour", "usertype", "duration_min", "is_round_trip"]].copy()
    t["day_name"] = t["dow_num"].map(DAY_NAME)

    frames = []
    for level, keys in [("hour", ["season", "day_type", "hour", "usertype"]),
                        ("day", ["season", "day_type", "dow_num", "day_name", "hour", "usertype"])]:
        s = _stats(t.groupby(keys)).reset_index()
        sel = ["season", "day_type"] + (["dow_num"] if level == "day" else []) + ["hour"]
        s["share_time_in_value"] = s["total_min"] / s.groupby(sel)["total_min"].transform("sum")
        s["share_trips_in_value"] = s["trips"] / s.groupby(sel)["trips"].transform("sum")
        # частка від усіх поїздок типу у вибраному сезоні й типі дня (для теплової карти)
        s["share_trips_in_selection"] = s["trips"] / s.groupby(["season", "day_type", "usertype"])["trips"].transform("sum")
        s.insert(0, "level", level)
        if level == "hour":
            s["dow_num"], s["day_name"] = 0, "All week"
        frames.append(s)
    out = pd.concat(frames, ignore_index=True)
    out["season_sort"] = out["season"].map({"Winter": 1, "Spring": 2, "Summer": 3, "Autumn": 4})
    out["day_type_sort"] = out["day_type"].map({"Weekday": 1, "Weekend": 2})
    cols = ["level", "season", "season_sort", "day_type", "day_type_sort", "dow_num", "day_name", "hour",
            "usertype", "trips", "total_min", "avg_min", "p25_min", "median_min", "p75_min", "round_trips",
            "share_time_in_value", "share_trips_in_value", "share_trips_in_selection"]
    return out[cols].sort_values(["level", "season_sort", "day_type_sort", "dow_num", "hour", "usertype"]).round(4)


TIME_KEYS = ["season", "month_num", "month_name", "day_type", "dow_num", "day_name"]


def stations_time(a: pd.DataFrame, categories: pd.DataFrame | None) -> pd.DataFrame:
    """Станції відправлення × сезон × місяць × день тижня (адитивні метрики → будь-які фільтри в BI)."""
    t = (a.groupby(["usertype", "from_station_id", "from_station_name"] + TIME_KEYS)
         .agg(trips=("trip_id", "size"), round_trips=("is_round_trip", "sum"),
              total_min=("duration_min", "sum"))
         .reset_index().rename(columns={"from_station_id": "station_id", "from_station_name": "station_name"}))
    if categories is not None:
        t = t.merge(categories, on="station_name", how="left")
        t["station_category"] = t["station_category"].fillna("Other")
    return t.round(3)


def routes_time(a: pd.DataFrame, top_n: int = 50) -> pd.DataFrame:
    """Маршрути × сезон × місяць × день тижня. Щоб файл був компактним, залишено маршрути,
    що входять у топ-`top_n` хоча б для одного поєднання тип користувача × місяць × день тижня
    (цього достатньо для коректного топ-10 за будь-якими фільтрами)."""
    t = (a.groupby(["usertype", "route_id", "route_name", "is_round_trip"] + TIME_KEYS)
         .size().rename("trips").reset_index())
    rank = t.groupby(["usertype", "month_num", "dow_num"])["trips"].rank(method="first", ascending=False)
    keep = t.loc[rank <= top_n, ["usertype", "route_id"]].drop_duplicates()
    return t.merge(keep, on=["usertype", "route_id"])


def age_gender(a: pd.DataFrame) -> pd.DataFrame:
    t = _stats(a.groupby(["usertype", "age_group", "gender_clean"], observed=True)).reset_index()
    t["share_trips_in_usertype"] = t["trips"] / t.groupby("usertype")["trips"].transform("sum")
    known = (t["age_group"] != "Unknown") & (t["gender_clean"] != "Unknown")
    t["share_trips_in_usertype_known"] = np.where(
        known, t["trips"] / t[known].groupby("usertype")["trips"].transform("sum").reindex(t.index), np.nan)
    # індекс схожості: наскільки сегмент «перепредставлений» серед Customer відносно Subscriber
    piv = t[known].pivot_table(index=["age_group", "gender_clean"], columns="usertype",
                               values="share_trips_in_usertype_known")
    if {"Customer", "Subscriber"}.issubset(piv.columns):
        idx = (piv["Customer"] / piv["Subscriber"] * 100).rename("customer_index_vs_subscriber")
        t = t.merge(idx.reset_index(), on=["age_group", "gender_clean"], how="left")
    t["age_sort"] = t["age_group"].map({k: i for i, k in enumerate(AGE_ORDER)})
    return t.round(4)


def stations(a: pd.DataFrame, side: str, categories: pd.DataFrame | None) -> pd.DataFrame:
    sid, sname = f"{side}_station_id", f"{side}_station_name"
    t = _stats(a.groupby(["usertype", sid, sname])).reset_index()
    t = t.rename(columns={sid: "station_id", sname: "station_name"})
    t["share_trips_in_usertype"] = t["trips"] / t.groupby("usertype")["trips"].transform("sum")
    t["rank_in_usertype"] = t.groupby("usertype")["trips"].rank(method="first", ascending=False).astype(int)
    tot = t.groupby("station_id")["trips"].transform("sum")
    t["customer_share_at_station"] = np.where(t["usertype"] == "Customer", t["trips"] / tot, 1 - t["trips"] / tot)
    if categories is not None:
        t = t.merge(categories, on="station_name", how="left")
        t["station_category"] = t["station_category"].fillna("Інше / не визначено")
    return t.sort_values(["usertype", "rank_in_usertype"]).round(4)


def routes(a: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    r = _stats(a.groupby(["usertype", "route_id", "route_name", "is_round_trip"])).reset_index()
    r["rank_in_usertype"] = r.groupby("usertype")["trips"].rank(method="first", ascending=False).astype(int)
    r = r.sort_values(["usertype", "rank_in_usertype"])
    summ = []
    for ut, g in r.groupby("usertype"):
        total = g["trips"].sum()
        top100 = g.nsmallest(100, "rank_in_usertype")["trips"].sum()
        summ.append({
            "usertype": ut, "total_trips": int(total),
            "round_trips": int(g.loc[g["is_round_trip"], "trips"].sum()),
            "round_trip_ratio": g.loc[g["is_round_trip"], "trips"].sum() / total,
            "unique_start_stations": a.loc[a["usertype"] == ut, "from_station_id"].nunique(),
            "unique_end_stations": a.loc[a["usertype"] == ut, "to_station_id"].nunique(),
            "unique_routes": len(g),
            "avg_trips_per_route": total / len(g),      # залежить від обсягу групи!
            "routes_per_1000_trips": len(g) / total * 1000,
            "top100_routes_share": top100 / total,      # коректніша міра повторюваності
        })
    return r.round(4), pd.DataFrame(summ).round(4)


def _period(h: pd.Series) -> np.ndarray:
    return np.select([h.between(6, 9), h.between(10, 15), h.between(16, 19)],
                     ["1 Ранок 6-10", "2 День 10-16", "3 Вечір 16-20"], "4 Ніч 20-6")


def station_flow(a: pd.DataFrame, categories: pd.DataFrame | None) -> pd.DataFrame:
    """Баланс станції: прибуття − відправлення (за типом, будні/вихідні, період доби).
    net_flow > 0 — велосипеди накопичуються, < 0 — станція «спустошується»."""
    keys = ["station_id", "station_name", "usertype", "day_type", "period"]
    dep = (a.assign(period=_period(a["hour"]))
           .groupby(["from_station_id", "from_station_name", "usertype", "day_type", "period"]).size()
           .rename("departures").reset_index().set_axis(keys + ["departures"], axis=1))
    arr = (a.assign(period=_period(a["end_time"].dt.hour))
           .groupby(["to_station_id", "to_station_name", "usertype", "day_type", "period"]).size()
           .rename("arrivals").reset_index().set_axis(keys + ["arrivals"], axis=1))
    f = dep.merge(arr, on=keys, how="outer").fillna({"departures": 0, "arrivals": 0})
    f[["departures", "arrivals"]] = f[["departures", "arrivals"]].astype(int)
    f["net_flow"] = f["arrivals"] - f["departures"]
    if categories is not None:
        f = f.merge(categories, on="station_name", how="left")
        f["station_category"] = f["station_category"].fillna("Інше / не визначено")
    return f


def duration_hist(df: pd.DataFrame) -> pd.DataFrame:
    v = df[df["is_valid_trip"]].copy()
    v["minute"] = np.floor(v["duration_min"]).clip(upper=CAP_MIN).astype(int)  # 180 = «180+»
    h = v.groupby(["usertype", "minute"]).size().rename("trips").reset_index()
    h["share_in_usertype"] = h["trips"] / h.groupby("usertype")["trips"].transform("sum")
    h["cum_share"] = h.groupby("usertype")["share_in_usertype"].cumsum()
    return h.round(5)


def cube(a: pd.DataFrame) -> pd.DataFrame:
    keys = ["start_date", "year", "month_num", "month_name", "dow_num", "day_name", "day_type",
            "season", "hour", "usertype", "gender_clean", "age_group"]
    c = a.groupby(keys, observed=True).agg(
        trips=("trip_id", "size"), total_min=("duration_min", "sum"),
        round_trips=("is_round_trip", "sum")).reset_index()
    return c.round(3)


# ----------------------------------------------------------------------------
def _default_categories_path() -> str:
    try:  # запуск як файл .py
        here = os.path.dirname(os.path.abspath(__file__))
        for cand in (os.path.join(here, "station_categories.csv"),
                     os.path.join(here, "..", "reference", "station_categories.csv")):
            if os.path.exists(cand):
                return cand
    except NameError:  # запуск у ноутбуці (Colab / Jupyter): __file__ немає
        pass
    return "station_categories.csv"


def main(argv: list[str] | None = None) -> None:
    """У терміналі: python cyclistic_pipeline.py --input ... --out ...
    У ноутбуці:  main(["--input", "/content/Divvy_Trips_2019_Q*.csv", "--out", "/content/output"])"""
    global CAP_MIN
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="папка з CSV або glob, напр. 'data/*.csv'")
    p.add_argument("--out", default="output")
    p.add_argument("--cap-min", type=int, default=CAP_MIN)
    p.add_argument("--station-categories", default=_default_categories_path())
    args, _ = p.parse_known_args(argv)  # parse_known_args ігнорує службові аргументи Jupyter
    CAP_MIN = args.cap_min
    os.makedirs(args.out, exist_ok=True)

    print("1) Завантаження")
    raw = load(args.input)
    print(f"   разом: {len(raw):,}")

    print("2) Очищення")
    df = clean(raw)
    print(f"   видалено дублікатів trip_id: {df.attrs['dup_removed']:,}")
    a = df[df["in_analysis"]].copy()

    cats = None
    if os.path.exists(args.station_categories):
        cats = pd.read_csv(args.station_categories)[["station_name", "station_category"]]

    print("3) Агрегати")
    q = quality_summary(df)
    print(q.to_string(index=False))
    outputs = {
        "data_quality_summary.csv": q,
        "agg_by_dimension.csv": by_dimension(a),
        "agg_hour_daytype.csv": hour_daytype(a),
        "agg_daily_rhythm.csv": daily_rhythm(a),
        "agg_age_gender.csv": age_gender(a),
        "agg_station_start.csv": stations(a, "from", cats),
        "agg_station_end.csv": stations(a, "to", cats),
        "agg_station_time.csv": stations_time(a, cats),
        "agg_routes_time.csv": routes_time(a),
        "agg_station_flow.csv": station_flow(a, cats),
        "agg_duration_hist.csv": duration_hist(df),
        "agg_cube.csv": cube(a),
    }
    outputs["agg_routes.csv"], outputs["agg_route_summary.csv"] = routes(a)
    for name, t in outputs.items():
        t.to_csv(os.path.join(args.out, name), index=False, encoding="utf-8-sig")
        print(f"   {name}: {len(t):,} рядків")

    keep = [c for c in df.columns if c not in ("tripduration",)]
    df["duration_bucket"] = df["duration_bucket"].astype(str)
    df[keep].to_parquet(os.path.join(args.out, "trips_clean.parquet"), index=False)
    print("   trips_clean.parquet збережено")

    # Контрольні цифри — порівняти зі звітом
    tot = outputs["agg_by_dimension.csv"].query("dimension == 'total'")
    print("\nКонтроль (база in_analysis):")
    print(tot[["usertype", "trips", "median_min", "avg_min", "share_time_in_value"]].to_string(index=False))


if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        print("Код завантажено. Запустіть у наступній клітинці, наприклад:\n"
              'main(["--input", "/content/Divvy_Trips_2019_Q*.csv", "--out", "/content/output", '
              '"--station-categories", "/content/station_categories.csv"])')
    else:
        main()
