from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class ClientData(BaseModel):
    RevolvingUtilizationOfUnsecuredLines: float
    age: int
    NumberOfTime30_59DaysPastDueNotWorse: int = Field(alias="NumberOfTime30-59DaysPastDueNotWorse")
    DebtRatio: float
    MonthlyIncome: float
    NumberOfOpenCreditLinesAndLoans: int
    NumberOfTimes90DaysLate: int
    NumberRealEstateLoansOrLines: int
    NumberOfTime60_89DaysPastDueNotWorse: int = Field(alias="NumberOfTime60-89DaysPastDueNotWorse")
    NumberOfDependents: int
    
    class Config:
        populate_by_name = True

class ShapFeature(BaseModel):
    feature_name: str
    feature_value: float
    shap_value: float
    impact: str  # "Augmente le risque" ou "Réduit le risque"

class PredictionResult(BaseModel):
    client_index: int
    risk_score: float
    risk_level: str
    prediction: int
    top_shap_features: List[ShapFeature]

class AnalysisResponse(BaseModel):
    analysis_id: str
    total_clients: int
    timestamp: datetime
    predictions: List[PredictionResult]
    global_summary: Dict[str, Any]
    llm_recommendations: str