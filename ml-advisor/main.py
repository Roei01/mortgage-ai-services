# main.py
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import joblib
from fastapi import FastAPI
from pydantic import BaseModel

# ========= נתיבי קבצים =========
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "fixed_rate_rf.pkl"

app = FastAPI(title="Mortgage ML Advisor")

# ========= מודל ML =========
RF_MODEL = None

try:
    RF_MODEL = joblib.load(MODEL_PATH)
    print(f"✅ Loaded ML model from {MODEL_PATH}")
except FileNotFoundError:
    print("⚠️ ML model not found, run train_rates.py first.")
    RF_MODEL = None


def predict_future_fixed_rate(current_boi_rate: float, approx_bond_yield: float) -> Optional[float]:
    """
    תחזית ריבית קבועה לעוד ~שבוע (או אופק קצר),
    לפי המודל שאימנו ב-train_rates.py.

    שים לב: בגלל שאין לנו באמת את כל הפיצ'רים של העבר בזמן אמת,
    אנחנו מזינים למודל את אותו הערך כ-lag קצר וארוך (דמו בלבד).
    """
    if RF_MODEL is None:
        return None

    # המודל אומן על: [boi_lag_short, boi_lag_long, bond_lag]
    x = np.array([[current_boi_rate, current_boi_rate, approx_bond_yield]], dtype=float)
    pred = float(RF_MODEL.predict(x)[0])
    return round(pred, 3)


# ========= מודלים של ה־API =========
class UserProfile(BaseModel):
    net_income: float
    risk_appetite: Optional[str] = "medium"  # "low" | "medium" | "high"


class CurrentRates(BaseModel):
    prime: float
    fixed: float
    variable: Optional[float] = None


class RecommendRequest(BaseModel):
    loan_amount: float
    years: int
    user_profile: UserProfile
    current_rates: Dict[str, CurrentRates]  # map: שם בנק -> ריביות


class SchedulePoint(BaseModel):
    year: int
    remaining_balance: float
    interest_paid: float


class Plan(BaseModel):
    bank: str
    years: int
    prime_percent: float
    fixed_percent: float
    monthly_payment: float
    total_payment: float
    total_interest: float
    risk_score: float
    stress_test_payment: float
    recommendation_text: str
    schedule: List[SchedulePoint]
    ml_future_fixed_rate: Optional[float] = None  # ✨ תחזית ה-AI


class RecommendResponse(BaseModel):
    recommended_plan: Plan
    alternatives: List[Plan]


# ========= חישוב לוח סילוקין בסיסי (שנתי) =========
def build_schedule(loan_amount: float, annual_rate_percent: float, years: int) -> List[SchedulePoint]:
    """
    לוח סילוקין פשוט: סימולציה חודשית, ושמירת צילום מצב כל שנה.
    לא מושלם מתמטית, אבל מספיק יפה לגרף.
    """
    r_month = (annual_rate_percent / 100.0) / 12.0
    n_months = years * 12

    if r_month == 0:
        monthly = loan_amount / n_months
    else:
        monthly = loan_amount * r_month / (1 - (1 + r_month) ** (-n_months))

    balance = loan_amount
    schedule: List[SchedulePoint] = []
    interest_acc_year = 0.0

    for m in range(1, n_months + 1):
        interest = balance * r_month
        principal = monthly - interest
        balance -= principal
        interest_acc_year += interest

        if m % 12 == 0 or m == n_months:
            year = m // 12
            schedule.append(
                SchedulePoint(
                    year=year,
                    remaining_balance=max(balance, 0.0),
                    interest_paid=max(interest_acc_year, 0.0),
                )
            )
            interest_acc_year = 0.0

    return schedule


# ========= לוגיקת ההמלצה =========
def choose_mix_by_risk(risk_appetite: str) -> float:
    """
    מחזיר אחוז קבועה (fixed) לפי רמת הסיכון.
    השאר פריים.
    """
    if risk_appetite == "low":
        return 0.7  # 70% קבועה
    if risk_appetite == "high":
        return 0.3  # 30% קבועה
    return 0.5  # בינוני


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    """
    נקודת ה־API הראשית:
    1. משתמשת במודל ה־ML כדי להעריך ריבית קבועה עתידית.
    2. מחשבת לכל בנק תמהיל, תשלום חודשי, סך ריבית וכו'.
    3. בוחרת מסלול מומלץ + מחזירה אלטרנטיבות.
    """

    # --- הערכה גסה של ריבית בנק ישראל / אג"ח (רק לדמו, אין לנו דאטה בזמן אמת) ---
    all_prime = [r.prime for r in req.current_rates.values()]
    all_fixed = [r.fixed for r in req.current_rates.values()]

    approx_boi_now = min(all_prime) if all_prime else 5.0
    approx_bond_yield_now = float(np.mean(all_fixed)) if all_fixed else 4.0

    ml_future = predict_future_fixed_rate(approx_boi_now, approx_bond_yield_now)

    fixed_share = choose_mix_by_risk(req.user_profile.risk_appetite or "medium")
    prime_share = 1.0 - fixed_share

    plans: List[Plan] = []

    for bank_name, rates in req.current_rates.items():
        # ריבית שנתית ממוצעת לפי התמהיל
        blended_rate = prime_share * rates.prime + fixed_share * rates.fixed

        # תשלום חודשי לפי נוסחת משכנתא
        r_month = (blended_rate / 100.0) / 12.0
        n_months = req.years * 12
        if r_month == 0:
            monthly_payment = req.loan_amount / n_months
        else:
            monthly_payment = req.loan_amount * r_month / (1 - (1 + r_month) ** (-n_months))

        total_payment = monthly_payment * n_months
        total_interest = total_payment - req.loan_amount

        # תרחיש קיצון – עלייה של 2% בכל הריביות
        stressed_rate = blended_rate + 2.0
        r_month_stress = (stressed_rate / 100.0) / 12.0
        if r_month_stress == 0:
            stress_monthly = req.loan_amount / n_months
        else:
            stress_monthly = req.loan_amount * r_month_stress / (1 - (1 + r_month_stress) ** (-n_months))

        # ניקוד סיכון פשוט
        if req.user_profile.risk_appetite == "low":
            base_risk = 3.0
        elif req.user_profile.risk_appetite == "high":
            base_risk = 7.0
        else:
            base_risk = 5.0

        # אם המודל מנבא ריבית קבועה גבוהה יותר בעתיד – מגדילים קצת את הסיכון
        if ml_future is not None and ml_future > rates.fixed:
            base_risk += 1.0

        risk_score = max(1.0, min(10.0, base_risk))

        # טקסט הסבר
        print(ml_future,rates.fixed)
        if ml_future is None:
            reco_text = (
                "ההמלצה מבוססת על תמהיל ריביות והרגלי סיכון, ללא תחזית ML פעילה "
                "(לא אומן מודל או שלא נטען)."
            )
        else:
            if ml_future > rates.fixed:
                reco_text = (
                    f"המודל צופה שריבית קבועה עשויה לעלות לכיוון {ml_future:.2f}%, "
                    "לכן כדאי לשקול אחוז קבועה גבוה יותר כדי לנעול ריבית."
                )
            else:
                reco_text = (
                    f"המודל צופה שריבית קבועה קרובה ל-{ml_future:.2f}% או נמוכה ממנה, "
                    "אפשר להרשות קצת יותר פריים למי שמוכן לסיכון."
                )

        schedule = build_schedule(req.loan_amount, blended_rate, req.years)

        plan = Plan(
            bank=bank_name,
            years=req.years,
            prime_percent=prime_share,
            fixed_percent=fixed_share,
            monthly_payment=monthly_payment,
            total_payment=total_payment,
            total_interest=total_interest,
            risk_score=risk_score,
            stress_test_payment=stress_monthly,
            recommendation_text=reco_text,
            schedule=schedule,
            ml_future_fixed_rate=ml_future,
        )
        plans.append(plan)

    # בוחרים את המסלול עם סך תשלום נמוך ביותר (או ריבית נמוכה)
    recommended = min(plans, key=lambda p: p.total_payment)

    return RecommendResponse(
        recommended_plan=recommended,
        alternatives=plans,
    )
