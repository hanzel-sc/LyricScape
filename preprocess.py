# preprocess.py
from config import RAW_JSON, PROCESSED_JSON
from utils import load_json, save_json, clean_text, tokenize_and_lemmatize
from tqdm import tqdm

raw_data = load_json(RAW_JSON)

processed = []

for item in tqdm(raw_data, desc="Preprocessing lyrics"):
    cleaned = clean_text(item["lyrics"])
    lemmas = tokenize_and_lemmatize(cleaned)

    processed.append({
        "artist": item["artist"],
        "title": item["title"],
        "text": cleaned,
        "tokens": lemmas
    })

save_json(PROCESSED_JSON, processed)
print(f"Saved processed lyrics to {PROCESSED_JSON}")
