#sentiment.py
import pandas as pd
from textblob import TextBlob
from nrclex import NRCLex
from utils import load_json
from config import PROCESSED_JSON, OUTPUT_DIR

data = load_json(PROCESSED_JSON)
df = pd.DataFrame(data)

sentiments = []
emotions = []

for row in df["text"]:
    blob = TextBlob(row)
    sentiments.append({
        "polarity": blob.sentiment.polarity,
        "subjectivity": blob.sentiment.subjectivity
    })

    emo = NRCLex(row)
    emotions.append(emo.raw_emotion_scores)

sent_df = pd.DataFrame(sentiments)
emo_df = pd.DataFrame(emotions).fillna(0)

sent_df.to_csv(f"{OUTPUT_DIR}/sentiment.csv", index=False)
emo_df.to_csv(f"{OUTPUT_DIR}/emotions.csv", index=False)

print("Saved sentiment & emotion scores.")
