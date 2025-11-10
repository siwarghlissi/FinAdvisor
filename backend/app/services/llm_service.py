# app/services/llm_service.py (ou votre chemin)

from groq import Groq # 1. Importer Groq au lieu de google.generativeai
from app.config import settings
import json
from typing import Dict, Any

class LLMService:
    def __init__(self):
        # 2. Initialiser le client Groq avec la clé API depuis les settings
        self.client = Groq(api_key=settings.GROQ_API_KEY)
        self.model_name = settings.GROQ_MODEL
        
        print(f"✅ LLM Service initialisé avec Groq ({self.model_name})")
    
    def generate_recommendations(self, summary_data: Dict[str, Any]) -> str:
        """Génère des recommandations en utilisant l'API Groq."""
        
        # Le formatage du prompt reste le même
        system_instruction = (
            "Tu es un expert en risque de crédit bancaire. "
            "Réponds en français, de manière professionnelle et structurée. "
            "Ta réponse doit strictement contenir l'Analyse, les Recommandations stratégiques et les Conseils clients."
        )
        
        user_prompt = f"""
Voici les résultats d'analyse d'un portefeuille de {summary_data['total_clients']} clients :

DISTRIBUTION DES RISQUES :
- Risque FAIBLE : {summary_data['risk_distribution']['FAIBLE']} clients ({summary_data['risk_distribution']['FAIBLE_pct']:.1f}%)
- Risque MODÉRÉ : {summary_data['risk_distribution']['MODÉRÉ']} clients ({summary_data['risk_distribution']['MODÉRÉ_pct']:.1f}%)
- Risque ÉLEVÉ : {summary_data['risk_distribution']['ÉLEVÉ']} clients ({summary_data['risk_distribution']['ÉLEVÉ_pct']:.1f}%)

SCORE MOYEN : {summary_data['avg_risk_score']:.1f}%

FACTEURS DE RISQUE PRINCIPAUX (top 3) :
{json.dumps(summary_data['top_risk_factors'], indent=2, ensure_ascii=False)}

Ta mission :
1. Analyse synthétique du portefeuille (3-4 phrases)
2. Recommandations stratégiques pour la banque (3 actions concrètes)
3. Conseils pour les clients à risque élevé (2-3 actions)
"""
        
        try:
            
            
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {
                        "role": "system",
                        "content": system_instruction,
                    },
                    {
                        "role": "user",
                        "content": user_prompt,
                    }
                ],
                model=self.model_name,
                temperature=0.7,
                max_tokens=600, 
            )
            
           
            return chat_completion.choices[0].message.content
        
        except Exception as e:
            print(f" Erreur lors de l'appel à l'API Groq: {e}")
            return f"Désolé, une erreur est survenue lors de la génération des recommandations LLM. Détails: {str(e)}"

llm_service = LLMService()