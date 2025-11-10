import joblib
import json
import pandas as pd
import numpy as np
from pathlib import Path
from app.config import settings

class MLService:
    def __init__(self):
        print("Chargement du modèle ML...")
        
        # Charger modèle
        with open(settings.ML_MODEL_PATH, 'rb') as f:
            self.model = joblib.load(f)
        
        # Charger métadonnées
        with open(settings.MODEL_METADATA_PATH, 'r') as f:
            self.metadata = json.load(f)
        
        self.features = self.metadata['features']
        
        print(f"Modèle chargé : {len(self.features)} features")
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """Calcule les features engineered manquantes"""
        
        df_eng = df.copy()
        
        # TotalLatePayments
        df_eng['TotalLatePayments'] = (
            df_eng['NumberOfTime30-59DaysPastDueNotWorse'] +
            df_eng['NumberOfTime60-89DaysPastDueNotWorse'] +
            df_eng['NumberOfTimes90DaysLate']
        )
        
        # IncomePerPerson
        df_eng['IncomePerPerson'] = df_eng['MonthlyIncome'] / (df_eng['NumberOfDependents'] + 1)
        
        # HasLatePayments
        df_eng['HasLatePayments'] = (df_eng['TotalLatePayments'] > 0).astype(int)
        
        # Age groups
        df_eng['Age_Adulte'] = ((df_eng['age'] >= 25) & (df_eng['age'] < 65)).astype(int)
        df_eng['Age_Senior'] = (df_eng['age'] >= 65).astype(int)
        
        # Réordonner selon features du modèle
        df_eng = df_eng[self.features]
        
        return df_eng
    
    def predict_batch(self, df: pd.DataFrame) -> pd.DataFrame:
        """Prédit pour plusieurs clients"""
        
        # Engineer features si nécessaire
        if not all(feat in df.columns for feat in self.features):
            df = self.engineer_features(df)
        
        # Prédictions
        probas = self.model.predict_proba(df)[:, 1]
        predictions = (probas >= 0.5).astype(int)
        
        # Ajouter au DataFrame
        results = df.copy()
        results['risk_score'] = probas * 100
        results['prediction'] = predictions
        results['risk_level'] = results['risk_score'].apply(self._get_risk_level)
        
        return results
    
    def _get_risk_level(self, score):
        if score < 30:
            return "FAIBLE"
        elif score < 60:
            return "MODÉRÉ"
        else:
            return "ÉLEVÉ"

ml_service = MLService()