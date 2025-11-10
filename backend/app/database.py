from pymongo import MongoClient
from app.config import settings

# Connexion MongoDB
client = MongoClient(settings.MONGODB_URL)
db = client[settings.MONGODB_DB_NAME]

# Collections
analyses_collection = db["analyses"]
predictions_collection = db["predictions"]

def get_database():
    return db