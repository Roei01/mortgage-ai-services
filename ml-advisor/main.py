from fastapi import FastAPI
from pydantic import BaseModel
from typing import Dict, List, Optional

app = FastAPI()


class UserProfile(BaseModel):
    net_income: float
    risk_appetite: Optional[str] = "medium"


class CurrentRates(BaseModel):
    prime: float
    fixed: float
    variable: Optional[float] = None


class RecommendRequest(BaseModel):
    loan_amount: float
    years: int
    user_profile: UserProfile
    # map: bank name -> rates
    current_rates: Dict[str, CurrentRates]


class Plan(BaseModel):
    bank: str
    years: int
    prime_percent: float
    fixed_percent: float
    expected_total_interest: float
    risk_score: float


class RecommendResponse(BaseModel):
    recommended_plan: Plan
    alternatives: List[Plan]


@app.post("/recommend", response_model=RecommendResponse)
def recommend(req: RecommendRequest):
    """
    כאן בעתיד נחבר מודל ML אמיתי.
    כרגע: לוגיקה פשוטה כדי לבדוק שהמערכת עובדת מקצה לקצה.
    """

    plans: List[Plan] = []

    for bank_name, rates in req.current_rates.items():
        # "חישוב טיפש" – רק כדי לבדוק שהכל רץ
        base_rate = 0.5 * rates.prime + 0.5 * rates.fixed
        total_interest = req.loan_amount * (base_rate / 100.0) * req.years * 0.6

        risk_score = 0.2 if req.user_profile.risk_appetite == "low" else 0.5

        plan = Plan(
            bank=bank_name,
            years=req.years,
            prime_percent=0.5,
            fixed_percent=0.5,
            expected_total_interest=total_interest,
            risk_score=risk_score,
        )
        plans.append(plan)

    best_plan = min(plans, key=lambda p: p.expected_total_interest)

    return RecommendResponse(
        recommended_plan=best_plan,
        alternatives=plans
    )
