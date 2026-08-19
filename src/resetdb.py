import os
import logging
from dotenv import load_dotenv
from qdrant_client import QdrantClient

# Configure standard logging
logging.basicConfig(
    level=logging.INFO, 
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)

# Load dynamic configurations
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "../.env"))

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "5g_cybersec_corpus")

def reset_vector_collection():
    """
    Connects to the local Qdrant instance and permanently deletes 
    the target vector collection to prepare for a fresh ingestion cycle.
    """
    logging.info(f"Connecting to Qdrant engine at {QDRANT_HOST}:{QDRANT_PORT}...")
    QClient = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)
    
    if QClient.collection_exists(collection_name=COLLECTION_NAME):
        logging.warning(f"Dropping existing collection: '{COLLECTION_NAME}'...")
        QClient.delete_collection(collection_name=COLLECTION_NAME)
        logging.info(f"Collection '{COLLECTION_NAME}' successfully deleted.")
    else:
        logging.info(f"Collection '{COLLECTION_NAME}' does not exist. No reset needed.")

if __name__ == "__main__":
    reset_vector_collection()