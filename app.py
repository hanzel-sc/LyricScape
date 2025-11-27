import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
from sklearn.manifold import TSNE
import numpy as np
import plotly.express as px
from config import OUTPUT_DIR

sns.set(style="whitegrid", context="talk")
st.set_page_config(page_title="Metal Lyrics Analyzer", layout="wide", page_icon="🎸")

# ---------------- Load Data ----------------
@st.cache_data
def load_metrics():
    return pd.read_csv(f"{OUTPUT_DIR}/song_metrics.csv")

df = load_metrics()

# ---------------- Sidebar Filters ----------------
st.sidebar.title("Filters & Options")
artists = df["artist"].unique()
selected_artists = st.sidebar.multiselect("Select Artists", artists, default=list(artists))

introspection_range = st.sidebar.slider(
    "Introspection Score",
    float(df["introspection_score"].min()),
    float(df["introspection_score"].max()),
    value=(float(df["introspection_score"].min()), float(df["introspection_score"].max()))
)

# Option to show t-SNE visualization
show_tsne = st.sidebar.checkbox("Show t-SNE Visualization", value=True)

# Option to show radar charts
show_radar = st.sidebar.checkbox("Show Emotion Radar Charts", value=True)

# Filter data
filtered_df = df[
    (df["artist"].isin(selected_artists)) &
    (df["introspection_score"] >= introspection_range[0]) &
    (df["introspection_score"] <= introspection_range[1])
]

st.title("Metal Lyrics Analyzer — Professional Dashboard")
st.markdown(f"**Number of Songs Displayed:** {len(filtered_df)}")

# ---------------- Top Introspective Songs ----------------
st.subheader("🏆 Top 10 Most Introspective Songs")
top10 = filtered_df.sort_values("introspection_score", ascending=False).head(10)
st.dataframe(top10[[
    "artist","title","introspection_score","tfidf_novelty",
    "avg_line_len","lexical_diversity","profanity_density"
]])

# ---------------- Profanity vs Introspection ----------------
st.subheader("Profanity vs Introspection")
fig, ax = plt.subplots(figsize=(10,6))
sns.scatterplot(
    x="profanity_density", y="introspection_score",
    hue="artist", data=filtered_df, alpha=0.7, s=120, ax=ax
)
ax.set_xlabel("Profanity Density")
ax.set_ylabel("Introspection Score")
ax.set_title("Profanity Density vs Introspection Score")
st.pyplot(fig)
plt.close()

# ---------------- TF-IDF Novelty Violin Plot ----------------
st.subheader("TF-IDF Novelty Distribution per Artist")
fig, ax = plt.subplots(figsize=(10,6))
sns.violinplot(x="artist", y="tfidf_novelty", data=filtered_df, palette="tab10", ax=ax)
ax.set_ylabel("TF-IDF Novelty Score")
ax.set_xlabel("Artist")
st.pyplot(fig)
plt.close()

# ---------------- Average Line Length Distribution ----------------
st.subheader("Average Line Length per Artist")
fig, ax = plt.subplots(figsize=(10,6))
sns.violinplot(x="artist", y="avg_line_len", data=filtered_df, palette="coolwarm", ax=ax)
ax.set_ylabel("Average Line Length")
ax.set_xlabel("Artist")
st.pyplot(fig)
plt.close()

# ---------------- Emotion Radar Charts ----------------
if show_radar:
    st.subheader("Emotion Radar Charts by Artist")
    emotions = ["fear","anger","sadness","joy","trust","anticipation"]
    for artist in selected_artists:
        sub_df = filtered_df[filtered_df["artist"]==artist]
        if sub_df.empty:
            continue
        mean_emotions = [sub_df[e].mean() for e in emotions]
        mean_emotions = np.array(mean_emotions)
        if mean_emotions.max() > 0:
            mean_emotions /= mean_emotions.max()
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
        st.pyplot(fig)
        plt.close()

# ---------------- WordCloud of Top Introspective Songs ----------------
st.subheader("WordCloud of Top 10 Most Introspective Songs")
all_text = " ".join(top10["text"].tolist())
wc = WordCloud(width=1200, height=600, background_color="white", colormap="magma").generate(all_text)
fig, ax = plt.subplots(figsize=(12,6))
ax.imshow(wc, interpolation="bilinear")
ax.axis("off")
st.pyplot(fig)
plt.close()

# ---------------- t-SNE Song Embedding Visualization ----------------
if show_tsne:
    st.subheader("t-SNE Visualization of Songs by Lyrics Similarity")
    tsne = TSNE(n_components=2, random_state=42)
    X_embedded = tsne.fit_transform(filtered_df[["introspection_score","tfidf_novelty","avg_line_len"]].values)
    tsne_df = pd.DataFrame(X_embedded, columns=["x","y"])
    tsne_df["title"] = filtered_df["title"].values
    tsne_df["artist"] = filtered_df["artist"].values
    tsne_df["introspection_score"] = filtered_df["introspection_score"].values

    fig = px.scatter(
        tsne_df, x="x", y="y", color="artist",
        hover_data=["title","introspection_score"], 
        size="introspection_score",
        title="t-SNE Song Embeddings (Lyrics-based)"
    )
    st.plotly_chart(fig, use_container_width=True)

# ---------------- Summary Metrics ----------------
st.subheader("Summary Metrics per Artist")
summary_cols = ["introspection_score","tfidf_novelty","avg_line_len","lexical_diversity","profanity_density"]
summary_df = filtered_df.groupby("artist")[summary_cols].mean().reset_index()
st.dataframe(summary_df)

# ---------------- Footer ----------------
st.markdown("---")
st.markdown("Developed by Advanced Python & UI/UX Expert | Metal Lyrics Analyzer | Powered by Streamlit & NLP")
