import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection("server_test_audio")

data = collection.get(include=["embeddings", "metadatas", "documents"])

for i in range(len(data["ids"])):

    print("\n===================")

    print("ID:")
    print(data["ids"][i])

    print("\nMetadata:")
    print(data["metadatas"][i])

    print("\nEmbedding first 5 values:")
    print(data["embeddings"][i][:5])