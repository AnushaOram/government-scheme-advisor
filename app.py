
import os
import json
from pathlib import Path

import faiss
import numpy as np
import streamlit as st
from dotenv import load_dotenv

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI


# ----------------------------------
# 1. PROJECT CONFIGURATION
# ----------------------------------

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent

VECTORSTORE_DIR = BASE_DIR / "faiss_index"

INDEX_FILE = VECTORSTORE_DIR / "index.faiss"
DOCUMENTS_FILE = VECTORSTORE_DIR / "documents.json"

MODEL_NAME = "BAAI/bge-base-en-v1.5"


# ----------------------------------
# 2. STREAMLIT PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="Government Scheme Advisor",
    page_icon="🏛️",
    layout="wide"
)

st.title("🏛️ Government Scheme Advisor")

st.caption(
    "Ask questions about government schemes and get "
    "AI-powered answers based on your PDF documents."
)


# ----------------------------------
# 3. CHECK REQUIRED FILES
# ----------------------------------

if not INDEX_FILE.exists() or not DOCUMENTS_FILE.exists():

    st.error(
        "FAISS database not found. Please run fais.py first."
    )

    st.stop()


api_key = (
    os.getenv("GOOGLE_API_KEY")
    or os.getenv("GEMINI_API_KEY")
)

if not api_key:

    st.error(
        "Gemini API key not found. Add GOOGLE_API_KEY "
        "or GEMINI_API_KEY to your .env file."
    )

    st.stop()


# ----------------------------------
# 4. LOAD EMBEDDING MODEL
# ----------------------------------

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )


# ----------------------------------
# 5. LOAD FAISS DATABASE
# ----------------------------------

@st.cache_resource
def load_faiss_database():

    index = faiss.read_index(str(INDEX_FILE))

    with open(
        DOCUMENTS_FILE,
        "r",
        encoding="utf-8"
    ) as file:

        documents = json.load(file)

    if index.ntotal != len(documents):

        raise ValueError(
            "FAISS index and document count do not match."
        )

    return index, documents


# ----------------------------------
# 6. INITIALIZE GEMINI
# ----------------------------------

@st.cache_resource
def load_gemini():

    return ChatGoogleGenerativeAI(
        model="gemini-3.5-flash-lite",
        google_api_key=api_key,
        temperature=0.2
    )


try:

    embeddings = load_embeddings()

    faiss_index, documents = load_faiss_database()

    llm = load_gemini()

except Exception as error:

    st.error(f"Initialization error: {error}")

    st.stop()


# ----------------------------------
# 7. FAISS SIMILARITY SEARCH
# ----------------------------------

def retrieve_documents(question, top_k=4):

    query_vector = embeddings.embed_query(question)

    query_vector = np.asarray(
        [query_vector],
        dtype="float32"
    )

    scores, indices = faiss_index.search(
        query_vector,
        min(top_k, faiss_index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        document = documents[idx]

        results.append({
            "content": document["page_content"],
            "metadata": document["metadata"],
            "score": float(score)
        })

    return results


# ----------------------------------
# 8. GENERATE ANSWER USING GEMINI
# ----------------------------------

def generate_answer(question, retrieved_docs):

    if not retrieved_docs:

        return (
            "I could not find relevant information "
            "in the available government scheme documents."
        )

    context = ""

    for i, doc in enumerate(retrieved_docs, start=1):

        page = doc["metadata"].get("page", "Unknown")

        context += (
            f"\n\nDocument {i} | PDF Page {page}\n"
            f"{doc['content']}"
        )

    prompt = f"""
You are a Government Scheme Advisor.

Answer the user's question using ONLY the
provided government scheme document context.

Instructions:

1. Give accurate and clear answers.
2. Use simple English.
3. Do not invent scheme names, eligibility rules,
   benefits, amounts or application procedures.
4. If information is unavailable, clearly say so.
5. Use proper Markdown formatting.
6. Use headings, bullet points and numbered lists
   wherever appropriate.
7. Do not return Python dictionaries or JSON.
8. Return only the answer as readable text.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{question}

ANSWER:
"""

    response = llm.invoke(prompt)

    content = response.content

    # Convert Gemini response into a normal string

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, dict):

                if item.get("type") == "text":

                    text_parts.append(
                        item.get("text", "")
                    )

            elif isinstance(item, str):

                text_parts.append(item)

        answer = "\n".join(text_parts)

    elif isinstance(content, str):

        answer = content

    else:

        answer = str(content)

    return answer.strip()


# ----------------------------------
# 9. SIDEBAR SETTINGS
# ----------------------------------

with st.sidebar:

    st.header("⚙️ Settings")

    top_k = st.slider(
        "Number of retrieved document chunks",
        min_value=1,
        max_value=10,
        value=4
    )

    st.divider()

    st.subheader("Database Information")

    st.write(f"Total chunks: {len(documents)}")

    st.write(f"FAISS vectors: {faiss_index.ntotal}")

    if st.button("Clear Chat"):

        st.session_state.messages = []

        st.rerun()


# ----------------------------------
# 10. CHAT HISTORY
# ----------------------------------

if "messages" not in st.session_state:

    st.session_state.messages = []


for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):

            with st.expander("View PDF sources"):

                for source in message["sources"]:

                    st.write(source)


# ----------------------------------
# 11. USER QUESTION
# ----------------------------------

question = st.chat_input(
    "Ask about government schemes..."
)


if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):

        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner(
            "Searching government documents and generating answer..."
        ):

            try:

                # Retrieve relevant PDF documents

                retrieved_docs = retrieve_documents(
                    question,
                    top_k=top_k
                )

                # Generate formatted answer

                answer = generate_answer(
                    question,
                    retrieved_docs
                )

                # Display formatted Markdown output

                st.markdown(answer)

                # Collect PDF sources

                sources = []

                for doc in retrieved_docs:

                    metadata = doc["metadata"]

                    source = (
                        f"PDF: {metadata.get('source', 'Schemes.pdf')} | "
                        f"Page: {metadata.get('page', 'Unknown')} | "
                        f"Similarity score: {doc['score']:.4f}"
                    )

                    if source not in sources:

                        sources.append(source)

                # Display PDF sources

                if sources:

                    with st.expander("View PDF sources"):

                        for source in sources:

                            st.write(source)

                # Save assistant response in chat history

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except Exception as error:

                st.error(
                    f"Error generating answer: {error}"
                )
