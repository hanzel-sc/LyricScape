# metrics.py
import pandas as pd
import numpy as np
import re
from textblob import TextBlob
from nrclex import NRCLex
from sklearn.feature_extraction.text import TfidfVectorizer
from utils import load_json, save_json
from config import PROCESSED_JSON, OUTPUT_DIR

df = pd.DataFrame(load_json(PROCESSED_JSON))

# ---------------- Basic Lexical Features ----------------
df["tokens_len"] = df["tokens"].apply(len)
df["unique_tokens_len"] = df["tokens"].apply(lambda x: len(set(x)))
df["lexical_diversity"] = df["unique_tokens_len"] / df["tokens_len"].replace(0,1)
df["avg_word_len"] = df["tokens"].apply(lambda x: np.mean([len(w) for w in x]) if x else 0)

# ---------------- Line-level features ----------------
df["lines"] = df["text"].apply(lambda x: [l for l in x.split("\n") if l.strip()])
df["num_lines"] = df["lines"].apply(len)
df["avg_line_len"] = df["lines"].apply(lambda ls: np.mean([len(l.split()) for l in ls]) if ls else 0)
df["repetition_index"] = df["lines"].apply(lambda ls: len(ls) - len(set(ls)) / max(1,len(ls)) if ls else 0)

# ---------------- Sentiment & Emotion ----------------
df["polarity"] = df["text"].apply(lambda x: TextBlob(x).sentiment.polarity)
df["subjectivity"] = df["text"].apply(lambda x: TextBlob(x).sentiment.subjectivity)

emotions = ["fear","anger","sadness","joy","trust","anticipation"]
for e in emotions:
    df[e] = df["text"].apply(lambda x: NRCLex(x).raw_emotion_scores.get(e,0)/max(1,len(x.split())))

# ---------------- Profanity Density ----------------
profanity = [
    "fuck", "fucking", "shit", "crap", "bitch", "bastard", 
    "damn", "hell", "ass", "asshole", "piss", "cock", "dick", "cunt"
]

df["profanity_count"] = df["text"].apply(lambda t: sum(len(re.findall(rf"\b{p}\b", t.lower())) for p in profanity))
df["profanity_density"] = df["profanity_count"] / df["tokens_len"].replace(0,1)

# ---------------- TF-IDF Novelty ----------------
vectorizer = TfidfVectorizer(max_features=5000)
tfidf_matrix = vectorizer.fit_transform(df["text"])
df["tfidf_novelty"] = np.array(tfidf_matrix.sum(axis=1)).flatten()  # sum of TF-IDF scores as novelty proxy

# ---------------- Composite Introspection Score ----------------
# Z-score normalization for comparability
cols_to_zscore = ["lexical_diversity","avg_word_len","avg_line_len",
                  "polarity","subjectivity","sadness","fear","repetition_index","tfidf_novelty"]
for col in cols_to_zscore:
    df[col+"_z"] = (df[col] - df[col].mean()) / (df[col].std()+1e-6)

# Weighted combination
df["introspection_score"] = (
    0.2*df["lexical_diversity_z"] +
    0.2*df["tfidf_novelty_z"] +
    0.15*df["sadness_z"] +
    0.15*df["fear_z"] +
    0.1*df["subjectivity_z"] +
    0.1*df["avg_line_len_z"] -
    0.1*df["repetition_index_z"]  # penalty for repetition
)

# ---------------- Save Metrics ----------------
df.to_csv(f"{OUTPUT_DIR}/song_metrics.csv", index=False)
print(f"Saved detailed metrics to {OUTPUT_DIR}/song_metrics.csv")
