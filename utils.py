# utils.py
import json
import re
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
import spacy

nlp = spacy.load("en_core_web_sm")

stop_words = set(stopwords.words("english"))

def save_json(path, data):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)

def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def clean_text(text):
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\n+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    return text.lower().strip()

def tokenize_and_lemmatize(text):
    tokens = word_tokenize(text)
    tokens = [t for t in tokens if t not in stop_words and t.isalpha()]

    doc = nlp(" ".join(tokens))
    lemmas = [token.lemma_ for token in doc]

    return lemmas
