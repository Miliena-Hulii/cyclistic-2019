#!/usr/bin/env python3
"""
Cyclistic (Divvy 2019): завантаження та очищення поїздок.

Запуск:
    python cyclistic_pipeline.py --input "data/Divvy_Trips_2019_Q*.csv" --out output
    python cyclistic_pipeline.py --input data --out output --cap-min 120   # інший поріг

Результат (папка --out):
    trips_clean.parquet        — усі поїздки з прапорцями якості (1 рядок = 1 поїздка)
    data_quality_summary.csv   — скільки поїздок відсіяло кожне правило

Далі: parquet_to_tableau.py і station_events_tableau.py готують дані для Tableau.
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
# 3. Звіт про якість даних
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


def main(argv: list[str] | None = None) -> None:
    """У терміналі: python cyclistic_pipeline.py --input ... --out ...
    У ноутбуці:  main(["--input", "/content/Divvy_Trips_2019_Q*.csv", "--out", "/content/output"])"""
    global CAP_MIN
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="папка з CSV або glob, напр. 'data/*.csv'")
    p.add_argument("--out", default="output")
    p.add_argument("--cap-min", type=int, default=CAP_MIN)
    args, _ = p.parse_known_args(argv)  # parse_known_args ігнорує службові аргументи Jupyter
    CAP_MIN = args.cap_min
    os.makedirs(args.out, exist_ok=True)

    print("1) Завантаження")
    raw = load(args.input)
    print(f"   разом: {len(raw):,}")

    print("2) Очищення")
    df = clean(raw)
    print(f"   видалено дублікатів trip_id: {df.attrs['dup_removed']:,}")

    print("3) Звіт про якість даних")
    q = quality_summary(df)
    print(q.to_string(index=False))
    q.to_csv(os.path.join(args.out, "data_quality_summary.csv"), index=False, encoding="utf-8-sig")

    print("4) Збереження")
    keep = [c for c in df.columns if c != "tripduration"]
    df[keep].to_parquet(os.path.join(args.out, "trips_clean.parquet"), index=False)
    print(f"   trips_clean.parquet: {len(df):,} поїздок, у базі аналізу {int(df['in_analysis'].sum()):,}")


if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        print("Код завантажено. Запустіть у наступній клітинці, наприклад:\n"
              'main(["--input", "/content/Divvy_Trips_2019_Q*.csv", "--out", "/content/output"])')
    else:
        main()
