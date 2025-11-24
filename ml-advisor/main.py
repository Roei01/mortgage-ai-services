from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, List, Optional
import numpy as np

app = FastAPI()

# --- מודלים של הנתונים (Pydantic Models) ---

class UserProfile(BaseModel):
    net_income: float
    risk_appetite: str  # 'low', 'medium', 'high'

class CurrentRates(BaseModel):
    prime: float
    fixed: float
    variable: Optional[float] = None

class RecommendRequest(BaseModel):
    loan_amount: float
    years: int
    user_profile: UserProfile
    current_rates: Dict[str, CurrentRates]

class PaymentSchedule(BaseModel):
    year: int
    remaining_balance: int
    interest_paid: int

class Plan(BaseModel):
    bank: str
    years: int
    prime_percent: float
    fixed_percent: float
    
    # תוצאות פיננסית
    monthly_payment: int
    total_payment: int
    total_interest: int
    
    # מדדי AI
    risk_score: float
    stress_test_payment: int  # כמה נשלם בתרחיש קיצון
    recommendation_text: str
    
    # גרף
    schedule: List[PaymentSchedule]

class RecommendResponse(BaseModel):
    recommended_plan: Plan
    alternatives: List[Plan]


# --- מנוע חישוב פיננסי (Financial Engine) ---

def calculate_pmt_spitzer(principal, annual_rate_percent, years):
    """
    חישוב החזר חודשי לפי לוח שפיצר
    """
    if annual_rate_percent == 0:
        return principal / (years * 12)
    
    r = (annual_rate_percent / 100) / 12  # ריבית חודשית
    n = years * 12  # מספר תשלומים
    
    # נוסחת PMT
    monthly_payment = (principal * r) / (1 - (1 + r) ** -n)
    return monthly_payment

def generate_schedule(principal, annual_rate_percent, years):
    """
    מייצר את לוח הסילוקין לצורך גרף
    """
    r = (annual_rate_percent / 100) / 12
    n = years * 12
    balance = principal
    monthly_payment = calculate_pmt_spitzer(principal, annual_rate_percent, years)
    
    schedule = []
    cumulative_interest = 0
    
    # נדגום את המצב בסוף כל שנה (כדי לא להעמיס נתונים)
    for month in range(1, n + 1):
        interest_part = balance * r
        principal_part = monthly_payment - interest_part
        balance -= principal_part
        cumulative_interest += interest_part
        
        if month % 12 == 0:
            schedule.append(PaymentSchedule(
                year=month // 12,
                remaining_balance=int(max(0, balance)),
                interest_paid=int(cumulative_interest)
            ))
            
    return schedule

# --- הלוגיקה של ה-AI ---

@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    plans: List[Plan] = []

    # 1. מעבר על כל בנק וחישוב התמהיל האופטימלי עבורו
    for bank_name, rates in req.current_rates.items():
        
        # לוגיקה לקביעת התמהיל לפי רמת הסיכון של הלקוח
        if req.user_profile.risk_appetite == "low":
            # שונא סיכון: רוב בקבועה
            prime_pct = 0.30
            fixed_pct = 0.70
        elif req.user_profile.risk_appetite == "high":
            # אוהב סיכון: רוב בפריים (זול יותר היום, מסוכן מחר)
            prime_pct = 0.66
            fixed_pct = 0.34
        else:
            # מאוזן
            prime_pct = 0.45
            fixed_pct = 0.55

        # חישוב הריבית המשוקללת של התמהיל
        weighted_rate = (rates.prime * prime_pct) + (rates.fixed * fixed_pct)
        
        # חישובים פיננסיים
        monthly_pmt = calculate_pmt_spitzer(req.loan_amount, weighted_rate, req.years)
        total_pmt = monthly_pmt * 12 * req.years
        total_interest = total_pmt - req.loan_amount
        
        # חישוב סיכון ו-Stress Test (מה יקרה אם הריבית תעלה ב-2%)
        stress_rate = weighted_rate + (2.0 * prime_pct) # רק הפריים עולה
        stress_pmt = calculate_pmt_spitzer(req.loan_amount, stress_rate, req.years)
        
        risk_score = 10 * prime_pct # ככל שיש יותר פריים, הציון סיכון עולה
        
        # יצירת המלצה מילולית
        rec_text = f"תמהיל מאוזן בבנק {bank_name}"
        if risk_score > 5:
            rec_text += " - שים לב! חשיפה גבוהה לשינויי ריבית."
        
        # יצירת הגרף
        schedule_data = generate_schedule(req.loan_amount, weighted_rate, req.years)

        plan = Plan(
            bank=bank_name,
            years=req.years,
            prime_percent=float(f"{prime_pct:.2f}"),
            fixed_percent=float(f"{fixed_pct:.2f}"),
            monthly_payment=int(monthly_pmt),
            total_payment=int(total_pmt),
            total_interest=int(total_interest),
            risk_score=float(f"{risk_score:.1f}"),
            stress_test_payment=int(stress_pmt),
            recommendation_text=rec_text,
            schedule=schedule_data
        )
        plans.append(plan)

    # בחירת התוכנית הטובה ביותר (לפי החזר חודשי נמוך ביותר כרגע)
    best_plan = min(plans, key=lambda p: p.monthly_payment)

    return RecommendResponse(
        recommended_plan=best_plan,
        alternatives=plans
    )