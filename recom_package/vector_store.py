import chromadb
import uuid
from datetime import datetime

from recom_package.embeddings import gen_embedding

# ChromaDB Client
client = chromadb.PersistentClient(path="./chroma_db")


# Collection Name inside the ChromaDB
collection = client.get_or_create_collection(
    name="server_test_audio"
)

def store_reel(audio_path, caption=""):

    embedding = gen_embedding(audio_path)

    reel_id = str(uuid.uuid4())

    metadata = {
        "reel_id": reel_id,
        "reel_user": "John Nigga Doe",
        "caption": caption,
        "audio_path": audio_path,
        "created_at": str(datetime.now())
    }

    collection.add(
        ids=[reel_id],
        embeddings=[embedding.tolist()],
        metadatas=[metadata]
    )


# clear()

    






