from sentence_transformers import SentenceTransformer
import faiss
def load_model():
    model=SentenceTransformer(
        'all-MiniLM-L6-v2'
    )
    return model,faiss

