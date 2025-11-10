from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Literal

class Settings(BaseSettings):
    
    # --- CHEMIN DE BASE DU PROJET (FinAdvisor/) ---
    # Cette variable est maintenant un attribut de la classe
    BASE_DIR: Path = Path(__file__).resolve().parent.parent.parent
    
    # --- Configuration générale ---
    APP_NAME: str = "Credit Risk API"
    APP_VERSION: str = "1.0.0"
    
    # --- Configuration du LLM ---
    LLM_PROVIDER: Literal['openai', 'gemini', 'groq'] 
    GROQ_API_KEY: str
    GROQ_MODEL: str = "llama3-70b-8192"

    # --- Configuration de la base de données ---
    MONGODB_URL: str
    MONGODB_DB_NAME: str
    
    # --- Chemins pour le modèle de Classification ---
    ML_MODEL_PATH: Path
    FEATURE_NAMES_PATH: Path
    SHAP_EXPLAINER_PATH: Path
    MODEL_METADATA_PATH: Path
    SCALER_PATH: Path

    # --- NOUVEAU : Chemins pour le modèle de Prévision ---
    SARIMA_MODEL_PATH: Path
    FORECAST_METADATA_PATH: Path
    SEASONAL_INSIGHTS_PATH: Path = BASE_DIR / "ai" / "models" / "seasonal_insights.json"
    
    # --- Configuration Pydantic ---
    # Indique à Pydantic de lire les variables depuis le fichier .env
    model_config = SettingsConfigDict(env_file=".env", extra='ignore')
    

settings = Settings()
