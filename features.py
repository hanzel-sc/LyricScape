# features.py
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from joblib import dump
from config import (
    PROCESSED_JSON, TFIDF_MATRIX, TFIDF_VECTORIZER, REDUCED_MATRIX,
    N_COMPONENTS_SVD
)
from utils import load_json

data = load_json(PROCESSED_JSON)

df = pd.DataFrame(data)

documents = df["text"].tolist()

vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = vectorizer.fit_transform(documents)

svd = TruncatedSVD(n_components=N_COMPONENTS_SVD, random_state=42)
reduced_matrix = svd.fit_transform(tfidf_matrix)

dump(tfidf_matrix, TFIDF_MATRIX)
dump(vectorizer, TFIDF_VECTORIZER)
dump(reduced_matrix, REDUCED_MATRIX)

print("Saved TF-IDF and reduced matrices.")
