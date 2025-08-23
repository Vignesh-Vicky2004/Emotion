# database.py
import firebase_admin
from firebase_admin import credentials, firestore, storage
import chromadb

# --- Firebase Initialization ---
# Ensure you have your 'serviceAccountKey.json' in the project directory
if not firebase_admin._apps:
    cred = credentials.Certificate("serviceAccountKey.json")
    firebase_admin.initialize_app(cred, {
        "storageBucket": "moodmate-a5ca1.firebasestorage.app" # Replace with your bucket name
    })

db = firestore.client()
bucket = storage.bucket()
print("✅ Firebase initialized.")

# --- ChromaDB Initialization ---
client = chromadb.PersistentClient(path="./chroma_db")
chroma_collection = client.get_or_create_collection("faces")
print("✅ ChromaDB collection loaded/created.")