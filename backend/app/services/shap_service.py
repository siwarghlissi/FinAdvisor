import joblib
import shap
import pandas as pd
import numpy as np
from typing import List, Dict
from app.config import settings
from app.services.ml_service import ml_service

class ShapService:
    def __init__(self):
        print("Chargement SHAP explainer...")
        
        try:
            with open(settings.SHAP_EXPLAINER_PATH, 'rb') as f:
                self.explainer = joblib.load(f)
            print("SHAP explainer chargé")
        except:
            self.explainer = shap.TreeExplainer(ml_service.model)
            print("SHAP explainer créé à la volée")
        
        # Mapping français
        self.feature_labels = {
            'RevolvingUtilizationOfUnsecuredLines': 'Utilisation crédit renouvelable',
            'age': 'Âge',
            'NumberOfTime30-59DaysPastDueNotWorse': 'Retards 30-59 jours',
            'DebtRatio': 'Ratio dette/revenu',
            'MonthlyIncome': 'Revenu mensuel',
            'NumberOfOpenCreditLinesAndLoans': 'Crédits ouverts',
            'NumberOfTimes90DaysLate': 'Retards 90+ jours',
            'NumberRealEstateLoansOrLines': 'Prêts immobiliers',
            'NumberOfTime60-89DaysPastDueNotWorse': 'Retards 60-89 jours',
            'NumberOfDependents': 'Personnes à charge',
            'TotalLatePayments': 'Total retards',
            'IncomePerPerson': 'Revenu par personne',
            'HasLatePayments': 'A des retards',
            'Age_Adulte': 'Adulte (25-64 ans)',
            'Age_Senior': 'Senior (65+ ans)'
        }
    
    def explain_batch(self, df: pd.DataFrame, top_n: int = 3) -> List[Dict]:
        """Génère explications SHAP pour plusieurs clients"""
        
        # Calculer SHAP values
        shap_values = self.explainer.shap_values(df)
        
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        
        explanations = []
        
        for i in range(len(df)):
            client_shap = []
            
            for j, feature in enumerate(df.columns):
                client_shap.append({
                    'feature_code': feature,
                    'feature_name': self.feature_labels.get(feature, feature),
                    'feature_value': float(df.iloc[i, j]),
                    'shap_value': float(shap_values[i, j]),
                    'abs_shap': abs(float(shap_values[i, j]))
                })
            
            # Trier par importance
            client_shap.sort(key=lambda x: x['abs_shap'], reverse=True)
            
            # Top N
            top_features = []
            for feat in client_shap[:top_n]:
                impact = "Augmente le risque" if feat['shap_value'] > 0 else "Réduit le risque"
                top_features.append({
                    'feature_name': feat['feature_name'],
                    'feature_value': feat['feature_value'],
                    'shap_value': feat['shap_value'],
                    'impact': impact
                })
            
            explanations.append(top_features)
        
        return explanations

shap_service = ShapService()