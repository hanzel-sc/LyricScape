#clustering.py
import pandas as pd
from sklearn.cluster import KMeans
from joblib import load
from config import REDUCED_MATRIX, CLUSTERS_CSV, N_CLUSTERS, PROCESSED_JSON
from utils import load_json

reduced = load(REDUCED_MATRIX)
meta = load_json(PROCESSED_JSON)

df_meta = pd.DataFrame(meta)

kmeans = KMeans(n_clusters=N_CLUSTERS, random_state=42)
labels = kmeans.fit_predict(reduced)

df_meta["cluster"] = labels
df_meta.to_csv(CLUSTERS_CSV, index=False)

print(f"Saved clusters to {CLUSTERS_CSV}")
