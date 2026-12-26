
import torch
import faiss
import numpy
import streamlit
import pypdf
import sentence_transformers
import transformers

import langchain
import langchain_core
import langchain_text_splitters
import langchain_huggingface
import langchain_google_genai

from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings

print("All packages imported successfully!")

print("PyTorch:", torch.__version__)
print("FAISS:", faiss.__version__)
print("NumPy:", numpy.__version__)
print("Streamlit:", streamlit.__version__)
print("Sentence Transformers:", sentence_transformers.__version__)

print("CUDA available:", torch.cuda.is_available())
