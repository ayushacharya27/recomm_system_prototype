from recom_package.embeddings import gen_embedding
from recom_package.vector_store import collection

from sklearn.metrics.pairwise import cosine_similarity
import numpy as np


query_audio = "/home/ayush/recommendation_system/audio_test/let_her_go.mp3"

query_embedding = gen_embedding(query_audio)


# get everything from db
data = collection.get(
    include=["embeddings", "metadatas"]
)


all_embeddings = np.array(data["embeddings"])

# cosine similarity
similarities = cosine_similarity(
    [query_embedding],
    all_embeddings
)[0]


# sort descending
top_indices = np.argsort(similarities)[::-1][:5]


for idx in top_indices:

    print("Similarity:")
    print(similarities[idx])

    print("\nMetadata:")
    print(data["metadatas"][idx])

    print("\n" + "="*50)