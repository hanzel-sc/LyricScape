# visualize.py (enhanced)
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from config import OUTPUT_DIR
import numpy as np
import re

sns.set(style="whitegrid", context="talk", rc={"figure.dpi":150})

df = pd.read_csv(f"{OUTPUT_DIR}/song_metrics.csv")

# ---------------- Top 10 Introspective Songs ----------------
top10 = df.sort_values("introspection_score", ascending=False).head(10)
plt.figure(figsize=(10,6))
sns.barplot(x="introspection_score", y="title", hue="artist", data=top10, dodge=False)
plt.title("Top 10 Most Introspective Songs")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/top10_introspective_songs.png")
plt.close()

# ---------------- Lexical Richness ----------------
plt.figure(figsize=(10,6))
sns.barplot(x="lexical_diversity", y="title", hue="artist", data=top10, dodge=False)
plt.title("Lexical Diversity of Top Songs")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/lexical_diversity_top10.png")
plt.close()

# ---------------- Profanity vs Introspection ----------------
plt.figure(figsize=(10,6))
sns.scatterplot(x="profanity_density", y="introspection_score", hue="artist", data=df, alpha=0.7)
plt.title("Profanity Density vs Introspection")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/profanity_vs_introspection.png")
plt.close()

# ---------------- TF-IDF Novelty Distribution ----------------
plt.figure(figsize=(10,6))
sns.violinplot(x="artist", y="tfidf_novelty", data=df, palette="tab10")
plt.title("TF-IDF Novelty Distribution by Artist")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/tfidf_novelty_violin.png")
plt.close()

# ---------------- Line Length Distribution ----------------
plt.figure(figsize=(10,6))
sns.violinplot(x="artist", y="avg_line_len", data=df, palette="coolwarm")
plt.title("Average Line Length per Artist")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/avg_line_length_violin.png")
plt.close()

# ---------------- Emotion Radar Charts ----------------
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
emotions = ["fear","anger","sadness","joy","trust","anticipation"]
artists = df["artist"].unique()
for artist in artists:
    sub_df = df[df["artist"]==artist]
    mean_emotions = [sub_df[e].mean() for e in emotions]
    # Normalize 0-1
    mean_emotions = np.array(mean_emotions)
    mean_emotions = mean_emotions / (mean_emotions.max() + 1e-6)
    angles = np.linspace(0, 2*np.pi, len(emotions), endpoint=False).tolist()
    mean_emotions = np.concatenate((mean_emotions,[mean_emotions[0]]))
    angles = np.concatenate((angles,[angles[0]]))
    fig = plt.figure(figsize=(6,6))
    ax = fig.add_subplot(111, polar=True)
    ax.plot(angles, mean_emotions, 'o-', linewidth=2)
    ax.fill(angles, mean_emotions, alpha=0.25)
    ax.set_thetagrids(np.degrees(angles[:-1]), emotions)
    ax.set_ylim(0,1)
    ax.set_title(f"{artist} Emotion Radar")
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_DIR}/emotion_radar_{artist.replace(' ','_')}.png")
    plt.close()

# ---------------- WordCloud of Top Songs ----------------
all_text = " ".join(top10["title"])
wc = WordCloud(width=1200, height=600, background_color="white").generate(" ".join(top10["text"]))
plt.figure(figsize=(12,6))
plt.imshow(wc, interpolation="bilinear")
plt.axis("off")
plt.title("WordCloud of Top Introspective Songs")
plt.savefig(f"{OUTPUT_DIR}/wordcloud_top10.png")
plt.close()
print("Visualizations saved to output directory.")