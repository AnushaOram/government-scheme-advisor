from langchain_huggingface import HuggingFaceEmbeddings

print("Loading BGE model...")

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

result = embeddings.embed_query("What government schemes are available?")

print("Embedding model working!")
print("Vector dimensions:", len(result))
print("First five values:", result[:5])