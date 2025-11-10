

import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from datetime import datetime

from app.services.forecast_service import forecast_service


class AnomalyService:
    

    def __init__(self):
        """Initialise le service"""
        self.threshold = 0.20  # 20% d'écart = anomalie
        print("🔍 Service de détection d'anomalies initialisé")


    def detect_anomalies(
        self,
        actual_data: List[Dict],
        predictions: List[Dict],
        threshold: Optional[float] = None
    ) -> Dict:
        """
        Détecte les anomalies entre valeurs réelles et prédictions

        Args:
            actual_data: [{'date': '2024-01', 'value': 1200}, ...]
            predictions: [{'date': '2024-01', 'predicted_loans': 1000}, ...]
            threshold: Seuil d'alerte (défaut: 0.20 = 20%)

        Returns:
            dict: {
                'success': bool,
                'anomalies_detected': int,
                'anomalies': list[dict],
                'threshold_used': float
            }
        """
        try:
            if threshold is None:
                threshold = self.threshold

            # Convertir en DataFrames pour faciliter les calculs
            df_actual = pd.DataFrame(actual_data)
            df_pred = pd.DataFrame(predictions)

            # Merger sur la date
            df_merged = pd.merge(
                df_actual,
                df_pred,
                on='date',
                how='inner'
            )

            if len(df_merged) == 0:
                return {
                    'success': False,
                    'error': 'Aucune date commune entre actual et predictions'
                }

            # Calculer les écarts
            df_merged['actual'] = df_merged['value']
            df_merged['predicted'] = df_merged['predicted_loans']
            df_merged['error'] = np.abs(
                (df_merged['actual'] - df_merged['predicted']) / df_merged['actual']
            )
            df_merged['error_pct'] = df_merged['error'] * 100

            # Détecter les anomalies
            df_merged['is_anomaly'] = df_merged['error'] > threshold

            anomalies_df = df_merged[df_merged['is_anomaly']].copy()

            # Formater les anomalies
            anomalies = []
            for _, row in anomalies_df.iterrows():
                anomalies.append({
                    'date': row['date'],
                    'actual_value': int(row['actual']),
                    'predicted_value': int(row['predicted']),
                    'deviation_pct': round(row['error_pct'], 1),
                    'alert_level': self._get_alert_level(row['error_pct'])
                })

            return {
                'success': True,
                'anomalies_detected': len(anomalies),
                'anomalies': anomalies,
                'threshold_used': threshold * 100,
                'total_periods_analyzed': len(df_merged)
            }

        except Exception as e:
            return {
                'success': False,
                'error': str(e)
            }


    def _get_alert_level(self, error_pct: float) -> str:
        """Détermine le niveau d'alerte selon l'écart"""
        if error_pct < 20:
            return 'LOW'
        elif error_pct < 40:
            return 'MEDIUM'
        else:
            return 'HIGH'


# Instance globale
anomaly_service = AnomalyService()