# LyricScape - Metal Lyrics Analyzer

A **modular, end-to-end NLP pipeline** for analyzing metal music lyrics.  

This project evaluates **emotional, lyrical, and thematic patterns** across artists to help listeners objectively understand song introspection, emotional expression, and thematic richness.

---

## **Project Overview**

**Goal:**  
Analyze lyrics of metal bands (Tool, Opeth, Katatonia, Slipknot, Deftones, Gojira) to quantify:

- Introspection & lyrical complexity
- Sentiment & emotion (fear, anger, sadness, joy, trust, anticipation)
- Thematic content (profanity, spirituality, death, and more)
- TF-IDF novelty and structural features
- Song clustering & similarity

**Pipeline Modules:**

| Module | Purpose |
|--------|---------|
| `fetch.py` | Fetch lyrics from Genius utilizing their API |
| `preprocess.py` | Clean, tokenize, lemmatize lyrics |
| `features.py` | TF-IDF vectorization & dimensionality reduction |
| `metrics.py` | Compute introspection, lexical, and thematic metrics |
| `sentiment.py` | Compute sentiment & emotion scores |
| `clustering.py` | Cluster songs by lyrical similarity |
| `visualize.py` | Generate static and interactive visualizations |
---
