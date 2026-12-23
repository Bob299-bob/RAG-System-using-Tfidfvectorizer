
from sklearn.feature_extraction.text import TfidfVectorizer
import faiss


def load_model():

    model = TfidfVectorizer(
        max_features=2048,
        stop_words="english",
        ngram_range=(1, 2),
        dtype="float32"
    )

    return model, faiss
