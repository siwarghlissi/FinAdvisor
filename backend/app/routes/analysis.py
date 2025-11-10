from fastapi import APIRouter, UploadFile, File, HTTPException
from datetime import datetime
import pandas as pd
import io
from bson import ObjectId

from app.database import analyses_collection, predictions_collection
from app.services.ml_service import ml_service
from app.services.shap_service import shap_service
from app.services.llm_service import llm_service
from app.models.schemas import AnalysisResponse, PredictionResult, ShapFeature

router = APIRouter()

@router.post("/upload-analyze", response_model=AnalysisResponse)
async def upload_and_analyze(file: UploadFile = File(...)):
    """
    Upload CSV + Prédictions ML + SHAP + Recommandations LLM
    """
    
    # 1. Valider et charger CSV
    if not file.filename.endswith('.csv'):
        raise HTTPException(400, "Seuls les fichiers CSV sont acceptés")
    
    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        raise HTTPException(400, f"Erreur lecture CSV : {str(e)}")
    
    # 2. Valider colonnes
    required_cols = [
        'RevolvingUtilizationOfUnsecuredLines', 'age',
        'NumberOfTime30-59DaysPastDueNotWorse', 'DebtRatio',
        'MonthlyIncome', 'NumberOfOpenCreditLinesAndLoans',
        'NumberOfTimes90DaysLate', 'NumberRealEstateLoansOrLines',
        'NumberOfTime60-89DaysPastDueNotWorse', 'NumberOfDependents'
    ]
    
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise HTTPException(400, f"Colonnes manquantes : {missing}")
    
    # 3. Prédictions ML
    df_results = ml_service.predict_batch(df[required_cols])
    
    # 4. Explications SHAP
    df_features = ml_service.engineer_features(df[required_cols])
    shap_explanations = shap_service.explain_batch(df_features, top_n=3)
    
    # 5. Préparer résultats par client
    predictions_list = []
    
    for i in range(len(df_results)):
        pred_data = {
            "client_index": i + 1,
            "risk_score": float(df_results.iloc[i]['risk_score']),
            "risk_level": df_results.iloc[i]['risk_level'],
            "prediction": int(df_results.iloc[i]['prediction']),
            "input_data": df.iloc[i].to_dict(),
            "top_shap_features": shap_explanations[i],
            "timestamp": datetime.utcnow()
        }
        
        # Sauvegarder dans MongoDB
        pred_id = predictions_collection.insert_one(pred_data).inserted_id
        pred_data['_id'] = str(pred_id)
        
        predictions_list.append(PredictionResult(
            client_index=i + 1,
            risk_score=pred_data['risk_score'],
            risk_level=pred_data['risk_level'],
            prediction=pred_data['prediction'],
            top_shap_features=[ShapFeature(**f) for f in shap_explanations[i]]
        ))
    
    # 6. Statistiques globales
    risk_counts = df_results['risk_level'].value_counts().to_dict()
    total = len(df_results)
    
    summary = {
        'total_clients': total,
        'avg_risk_score': float(df_results['risk_score'].mean()),
        'risk_distribution': {
            'FAIBLE': risk_counts.get('FAIBLE', 0),
            'FAIBLE_pct': (risk_counts.get('FAIBLE', 0) / total) * 100,
            'MODÉRÉ': risk_counts.get('MODÉRÉ', 0),
            'MODÉRÉ_pct': (risk_counts.get('MODÉRÉ', 0) / total) * 100,
            'ÉLEVÉ': risk_counts.get('ÉLEVÉ', 0),
            'ÉLEVÉ_pct': (risk_counts.get('ÉLEVÉ', 0) / total) * 100,
        },
        'top_risk_factors': [
            {'feature': 'DebtRatio', 'avg_impact': 'élevé'},
            {'feature': 'Retards 90+ jours', 'avg_impact': 'élevé'},
            {'feature': 'Utilisation crédit', 'avg_impact': 'moyen'}
        ]
    }
    
    # 7. Recommandations LLM
    llm_recommendations = llm_service.generate_recommendations(summary)
    
    # 8. Sauvegarder analyse globale dans MongoDB
    analysis_data = {
        'filename': file.filename,
        'total_clients': total,
        'summary': summary,
        'llm_recommendations': llm_recommendations,
        'timestamp': datetime.utcnow()
    }
    
    analysis_id = analyses_collection.insert_one(analysis_data).inserted_id
    
    # 9. Retourner résultats
    return AnalysisResponse(
        analysis_id=str(analysis_id),
        total_clients=total,
        timestamp=datetime.utcnow(),
        predictions=predictions_list,
        global_summary=summary,
        llm_recommendations=llm_recommendations
    )


@router.get("/analysis/{analysis_id}")
async def get_analysis(analysis_id: str):
    """Récupérer une analyse précédente"""
    
    try:
        analysis = analyses_collection.find_one({'_id': ObjectId(analysis_id)})
        if not analysis:
            raise HTTPException(404, "Analyse introuvable")
        
        analysis['_id'] = str(analysis['_id'])
        return analysis
    except:
        raise HTTPException(400, "ID invalide")