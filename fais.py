
import json
from pathlib import Path

import faiss
import numpy as np

from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter


# =========================================
# 1. PROJECT CONFIGURATION
# =========================================

BASE_DIR = Path(__file__).resolve().parent

PDF_FILE = BASE_DIR / "Schems.pdf"
VECTORSTORE_DIR = BASE_DIR / "faiss_index"

INDEX_FILE = VECTORSTORE_DIR / "index.faiss"
DOCUMENTS_FILE = VECTORSTORE_DIR / "documents.json"

MODEL_NAME = "BAAI/bge-base-en-v1.5"

CHUNK_SIZE = 3000
CHUNK_OVERLAP = 300


# =========================================
# 2. VALIDATE PDF
# =========================================

if not PDF_FILE.exists():
    raise FileNotFoundError(
        f"PDF not found: {PDF_FILE}"
    )


# =========================================
# 3. LOAD BGE EMBEDDING MODEL
# =========================================

print("\nLoading BGE embedding model...")

embeddings = HuggingFaceEmbeddings(
    model_name=MODEL_NAME,
    model_kwargs={"device": "cpu"},
    encode_kwargs={
        "normalize_embeddings": True
    }
)

print("BGE model loaded successfully!")


# =========================================
# 4. LOAD PDF DOCUMENTS
# =========================================

def load_pdf(pdf_path):

    print("\nLoading PDF...")

    reader = PdfReader(str(pdf_path))

    documents = []

    for page_number, page in enumerate(reader.pages, start=1):

        text = page.extract_text() or ""

        if text.strip():

            document = Document(
                page_content=text,
                metadata={
                    "source": pdf_path.name,
                    "page": page_number
                }
            )

            documents.append(document)

    if not documents:
        raise ValueError(
            "No readable text found in the PDF."
        )

    print("Total pages extracted:", len(documents))

    return documents


all_docs = load_pdf(PDF_FILE)


# =========================================
# 5. SPLIT DOCUMENTS INTO CHUNKS
# =========================================

print("\nSplitting PDF into chunks...")

splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP,
    separators=[
        "\n\n",
        "\n",
        ". ",
        " ",
        ""
    ]
)

split_docs = splitter.split_documents(all_docs)

if not split_docs:
    raise ValueError(
        "No chunks were created."
    )

print("Total chunks created:", len(split_docs))


# =========================================
# 6. GENERATE BGE EMBEDDINGS
# =========================================

print("\nGenerating embeddings...")

texts = [
    doc.page_content
    for doc in split_docs
]

vectors = embeddings.embed_documents(texts)

vectors = np.asarray(
    vectors,
    dtype=np.float32
)

if vectors.ndim != 2 or vectors.shape[0] != len(split_docs):
    raise ValueError("Invalid embedding dimensions.")

if not np.isfinite(vectors).all():
    raise ValueError("Embeddings contain invalid values.")

print("Embedding shape:", vectors.shape)


# =========================================
# 7. CREATE NATIVE FAISS INDEX
# =========================================

print("\nCreating FAISS vector database...")

embedding_dimension = vectors.shape[1]

# Inner product with normalized vectors = cosine similarity
index = faiss.IndexFlatIP(embedding_dimension)

index.add(vectors)

print("Total vectors stored:", index.ntotal)


# =========================================
# 8. SAVE FAISS INDEX AND DOCUMENTS
# =========================================

print("\nSaving FAISS database...")

VECTORSTORE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

faiss.write_index(
    index,
    str(INDEX_FILE)
)

# Save documents and metadata separately
saved_documents = [
    {
        "page_content": doc.page_content,
        "metadata": doc.metadata
    }
    for doc in split_docs
]

with open(DOCUMENTS_FILE, "w", encoding="utf-8") as file:

    json.dump(
        saved_documents,
        file,
        ensure_ascii=False,
        indent=2
    )

print("FAISS index saved successfully!")


# =========================================
# 9. SIMILARITY SEARCH FUNCTION
# =========================================

def search_faiss(query, k=4):

    query_vector = embeddings.embed_query(query)

    query_vector = np.asarray(
        [query_vector],
        dtype=np.float32
    )

    scores, indices = index.search(
        query_vector,
        min(k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        result = {
            "content": split_docs[idx].page_content,
            "metadata": split_docs[idx].metadata,
            "score": float(score)
        }

        results.append(result)

    return results


# =========================================
# 10. FINAL SUCCESS MESSAGE
# =========================================

print("\n" + "=" * 45)
print("FAISS DATABASE CREATED SUCCESSFULLY!")
print("=" * 45)

print("Total PDF pages:", len(all_docs))
print("Total chunks:", len(split_docs))
print("Embedding dimension:", embedding_dimension)
print("Total FAISS vectors:", index.ntotal)

print("Saved location:", VECTORSTORE_DIR)


# =========================================
# 11. TEST SIMILARITY SEARCH
# =========================================

print("\nTesting similarity search...")

test_query = "What government schemes are available?"

results = search_faiss(test_query, k=3)

for i, result in enumerate(results, start=1):

    print(f"\nResult {i}")
    print("Score:", round(result["score"], 4))
    print("Metadata:", result["metadata"])
    print("Content:", result["content"][:300])

print("\nFAISS testing completed!")
