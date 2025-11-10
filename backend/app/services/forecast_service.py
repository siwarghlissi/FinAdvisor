
import pickle
import json
import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime
from typing import Dict, List, Optional
from datetime import date as date_type

from app.config import settings


class ForecastService:
   

    def __init__(self):
        
        print(" Chargement du modèle de prévision...")

        # Utiliser directement les chemins depuis l'objet settings
        self.sarima_model_path = settings.SARIMA_MODEL_PATH
        self.seasonal_insights_path = settings.SEASONAL_INSIGHTS_PATH

        
        if not self.sarima_model_path.exists():
            raise FileNotFoundError(
                f" Modèle SARIMA introuvable : {self.sarima_model_path}\n"
                f"Exécutez le notebook 02_time_series_forecast.ipynb"
            )

        # Charger le package complet
        with open(self.sarima_model_path, 'rb') as f:
            self.package = pickle.load(f)

        # Extraire les composants
        self.model = self.package['model']  # Modèle SARIMA entraîné
        self.config = self.package['config']  # Configuration (order, seasonal_order)
        self.performance = self.package['performance']  # Métriques
        self.context = self.package['context']  # Contexte historique

        # Charger les insights saisonniers
        if self.seasonal_insights_path.exists():
            with open(self.seasonal_insights_path, 'r') as f:
                self.seasonal_insights = json.load(f)
        else:
            self.seasonal_insights = {}

        print(f" Modèle SARIMA chargé")
        print(f"   - Configuration : {self.config['order']}x{self.config['seasonal_order']}")
        print(f"   - MAPE test : {self.performance['test_mape']:.2f}%")
        print(f"   - Dernière date d'entraînement : {self.context['last_training_date']}")


    def predict(self, months: int = 6, include_confidence: bool = True) -> Dict:
        """
        Génère des prévisions de volume de prêts

        Args:
            months (int): Nombre de mois à prédire (1-24)
            include_confidence (bool): Inclure intervalles de confiance 95%

        Returns:
            dict: {
                'success': bool,
                'predictions': list[dict],
                'metrics': dict,
                'metadata': dict
            }
        """
        try:
            # Validation
            if not 1 <= months <= 24:
                return {
                    'success': False,
                    'error': 'months doit être entre 1 et 24'
                }

            # Dernière date d'entraînement
            last_date = pd.to_datetime(self.context['last_training_date'])

            # Générer les dates futures
            future_dates = pd.date_range(
                start=last_date + pd.DateOffset(months=1),
                periods=months,
                freq='MS'
            )

            # Prédictions SARIMA
            forecast_result = self.model.get_forecast(steps=months)
            forecast_values = forecast_result.predicted_mean.values

            # Construire la liste de prédictions
            predictions = []

            for i, date in enumerate(future_dates):
                pred_dict = {
                    'date': date.strftime('%Y-%m-%d'),
                    'month': date.strftime('%B %Y'),
                    'predicted_loans': int(round(forecast_values[i]))
                }

                # Ajouter intervalles de confiance si demandé
                if include_confidence:
                    forecast_ci = forecast_result.conf_int(alpha=0.05)  # 95%
                    pred_dict['lower_bound_95'] = int(round(forecast_ci.iloc[i, 0]))
                    pred_dict['upper_bound_95'] = int(round(forecast_ci.iloc[i, 1]))
                    pred_dict['confidence_range'] = (
                        pred_dict['upper_bound_95'] - pred_dict['lower_bound_95']
                    )

                predictions.append(pred_dict)

            # Métriques du modèle
            metrics = {
                'model': 'SARIMA',
                'configuration': f"{self.config['order']}x{self.config['seasonal_order']}",
                'test_mape': round(self.performance['test_mape'], 2),
                'test_rmse': round(self.performance['test_rmse'], 2),
                'test_mae': round(self.performance['test_mae'], 2),
                'performance_level': 'Excellent' if self.performance['test_mape'] < 10 else 'Bon',
                'last_training_date': last_date.strftime('%Y-%m-%d')
            }

            # Métadonnées
            metadata = {
                'forecast_generated_at': datetime.now().isoformat(),
                'forecast_horizon_months': months,
                'total_training_months': self.context['total_months_trained'],
                'training_period': f"{self.context['last_training_date']}",
                'seasonal_insights': self.seasonal_insights
            }

            return {
                'success': True,
                'predictions': predictions,
                'metrics': metrics,
                'metadata': metadata
            }

        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }


    def get_seasonality(self) -> Dict:
        """
        Retourne l'analyse de saisonnalité

        Returns:
            dict: Insights saisonniers
        """
        return {
            'success': True,
            'seasonality': self.seasonal_insights,
            'interpretation': {
                'best_month': f"{self.seasonal_insights.get('best_month', 'N/A')} "
                             f"(+{self.seasonal_insights.get('best_month_boost', 0):.1f}%)",
                'worst_month': f"{self.seasonal_insights.get('worst_month', 'N/A')} "
                              f"({self.seasonal_insights.get('worst_month_drop', 0):.1f}%)"
            }
        }


# Instance globale (singleton)
forecast_service = ForecastService()