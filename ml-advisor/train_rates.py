# train_rates.py
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import joblib

# --- קבצים ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"

BOI_FILE = DATA_DIR / "shcd08_h.xlsx"
BOND_FILE = DATA_DIR / "Israel 10-Year Bond Yield Historical Data.csv"
MODEL_PATH = MODELS_DIR / "fixed_rate_rf.pkl"

# ⭐ שונה — כדי שיתאים לנתונים המעטים שלך
N_LAG_SHORT = 3       # היה 30
N_LAG_LONG = 7        # היה 180
TARGET_DAYS = 7       # היה 365


# ---------- טעינת ריבית בנק ישראל ----------
def load_boi_daily() -> pd.DataFrame:
    if not BOI_FILE.exists():
        raise FileNotFoundError(f"לא נמצא קובץ BOI: {BOI_FILE}")

    df_raw = pd.read_excel(BOI_FILE, header=0)
    print("BOI raw shape:", df_raw.shape)
    print("BOI columns:", list(df_raw.columns))

    date_col = None
    rate_col = None
    for c in df_raw.columns:
        name = str(c)
        if "TIME_PERIOD" in name or "Time period" in name:
            date_col = c
        if "MNT_RIB" in name or "RIB_BOI" in name:
            rate_col = c

    if date_col is None or rate_col is None:
        raise RuntimeError("לא נמצאו עמודות תאריך/ריבית בקובץ BOI.")

    df = df_raw[[date_col, rate_col]].copy()
    df.columns = ["date", "boi_rate"]

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["boi_rate"] = pd.to_numeric(df["boi_rate"], errors="coerce")

    df = df.dropna(subset=["date", "boi_rate"])
    df = df.sort_values("date").reset_index(drop=True)

    print(
        f"Rows BOI after clean: {len(df)} | "
        f"min date={df['date'].min().date()} max date={df['date'].max().date()}"
    )
    return df


# ---------- טעינת אג"ח ----------
def load_bond_yield() -> pd.DataFrame:
    if not BOND_FILE.exists():
        raise FileNotFoundError(f"לא נמצא קובץ אג\"ח: {BOND_FILE}")

    df_raw = pd.read_csv(BOND_FILE)
    print("Bonds raw shape:", df_raw.shape)
    print("Bonds columns:", list(df_raw.columns))

    df = df_raw[["Date", "Price"]].copy()
    df.rename(columns={"Date": "date", "Price": "bond_yield"}, inplace=True)

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["bond_yield"] = pd.to_numeric(df["bond_yield"], errors="coerce")

    df = df.dropna(subset=["date", "bond_yield"])
    df = df.sort_values("date").reset_index(drop=True)

    print(
        f"Rows Bonds after clean: {len(df)} | "
        f"min date={df['date'].min().date()} max date={df['date'].max().date()}"
    )
    return df


# ---------- בניית דאטהסט ----------
def build_dataset():
    boi = load_boi_daily()
    bonds = load_bond_yield()

    merged = pd.merge_asof(
        boi.sort_values("date"),
        bonds.sort_values("date"),
        on="date",
        direction="nearest",
        tolerance=pd.Timedelta("5D"),
    )

    merged = merged.dropna(subset=["boi_rate", "bond_yield"])
    print("Rows after merge:", len(merged))

    # ⭐ שונה — חישוב פיצ'רים מותאם לקבצים קטנים
    merged["boi_lag_short"] = merged["boi_rate"].shift(N_LAG_SHORT)
    merged["boi_lag_long"] = merged["boi_rate"].shift(N_LAG_LONG)
    merged["bond_lag"] = merged["bond_yield"].shift(N_LAG_SHORT)

    merged["target"] = merged["boi_rate"].shift(-TARGET_DAYS)

    merged = merged.dropna(
        subset=["boi_lag_short", "boi_lag_long", "bond_lag", "target"]
    )

    print("Rows after lag/target:", len(merged))

    if len(merged) == 0:
        raise RuntimeError(
            "אין מספיק שורות אחרי lag/target. זה בגלל שכמות הימים בקובץ קצרה."
        )

    X = merged[["boi_lag_short", "boi_lag_long", "bond_lag"]].values
    y = merged["target"].values

    return X, y


# ---------- אימון ----------
def main():
    os.makedirs(MODELS_DIR, exist_ok=True)

    X, y = build_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        random_state=42,
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"MAE: {mae:.3f} | R²: {r2:.3f}")

    joblib.dump(model, MODEL_PATH)
    print(f"Model saved to: {MODEL_PATH}")


if __name__ == "__main__":
    main()
