import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

RAW_JSON = os.path.join(DATA_DIR, "metal_lyrics_raw.json")
PROCESSED_JSON = os.path.join(DATA_DIR, "metal_lyrics_processed.json")
TFIDF_MATRIX = os.path.join(DATA_DIR, "tfidf_matrix.pkl")
TFIDF_VECTORIZER = os.path.join(DATA_DIR, "tfidf_vectorizer.pkl")
REDUCED_MATRIX = os.path.join(DATA_DIR, "reduced_matrix.pkl")

CLUSTERS_CSV = os.path.join(OUTPUT_DIR, "clusters.csv")

# Artists to fetch
ARTISTS = [
    "Tool",
    "Katatonia",
    "Opeth",
    "Slipknot",
    "Deftones",
    "Gojira",
]

# Model hyperparams
N_SONGS_PER_ARTIST = 20
N_COMPONENTS_SVD = 100
N_CLUSTERS = 6
