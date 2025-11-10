"""
Routes API pour la prévision temporelle
"""

from fastapi import APIRouter, HTTPException, Query
from typing import Optional
from pydantic import BaseModel, Field

from app.services.forecast_service import forecast_service
from app.services.anomaly_service import anomaly_service


router = APIRouter()


# ========== SCHÉMAS PYDANTIC ==========

class ForecastRequest(BaseModel):
    """Requête de prévision"""
    months: int = Field(6, ge=1, le=24, description="Nombre de mois à prédire")
    include_confidence: bool = Field(True, description="Inclure intervalles de confiance")


class AnomalyDetectionRequest(BaseModel):
    """Requête de détection d'anomalies"""
    actual_data: list = Field(..., description="Données réelles [{date, value}, ...]")
    predictions: list = Field(..., description="Prédictions [{date, predicted_loans}, ...]")
    threshold: Optional[float] = Field(0.20, description="Seuil d'alerte (0.20 = 20%)")


# ========== ROUTES ==========

@router.post("/forecast/predict")
async def predict_volume(request: ForecastRequest):
    """
     Prédire le volume de prêts pour les N prochains mois

    **Exemple de requête :**
    ```json
    {
      "months": 6,
      "include_confidence": true
    }
    ```

    **Retourne :**
    - Prévisions mensuelles
    - Intervalles de confiance à 95%
    - Métriques du modèle
    """
    result = forecast_service.predict(
        months=request.months,
        include_confidence=request.include_confidence
    )

    if not result['success']:
        raise HTTPException(status_code=400, detail=result['error'])

    return result


@router.get("/forecast/seasonality")
async def get_seasonality():
    """
     Obtenir l'analyse de saisonnalité

    **Retourne :**
    - Meilleur mois (pic)
    - Pire mois (creux)
    - Amplitude saisonnière
    """
    result = forecast_service.get_seasonality()

    if not result['success']:
        raise HTTPException(status_code=500, detail="Erreur lors de la récupération de la saisonnalité")

    return result


@router.post("/forecast/detect-anomalies")
async def detect_anomalies(request: AnomalyDetectionRequest):
    """
     Détecter les anomalies entre prévisions et réalité

    **Exemple de requête :**
    ```json
    {
      "actual_data": [
        {"date": "2024-01-01", "value": 1200},
        {"date": "2024-02-01", "value": 2500}
      ],
      "predictions": [
        {"date": "2024-01-01", "predicted_loans": 1000},
        {"date": "2024-02-01", "predicted_loans": 1100}
      ],
      "threshold": 0.20
    }
    ```

    **Retourne :**
    - Liste des anomalies détectées
    - Niveau d'alerte (LOW/MEDIUM/HIGH)
    """
    result = anomaly_service.detect_anomalies(
        actual_data=request.actual_data,
        predictions=request.predictions,
        threshold=request.threshold
    )

    if not result['success']:
        raise HTTPException(status_code=400, detail=result['error'])

    return result


@router.get("/forecast/model-info")
async def get_model_info():
    """
    Obtenir les informations sur le modèle de prévision

    **Retourne :**
    - Configuration SARIMA
    - Performances (MAPE, RMSE, MAE)
    - Dernière date d'entraînement
    """
    return {
        'model': forecast_service.config['model_type'],
        'configuration': f"{forecast_service.config['order']}x{forecast_service.config['seasonal_order']}",
        'performance': forecast_service.performance,
        'context': forecast_service.context,
        'status': 'operational'
    }