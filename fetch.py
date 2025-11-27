# fetch.py
import os
import lyricsgenius
from dotenv import load_dotenv
from tqdm import tqdm
from config import ARTISTS, N_SONGS_PER_ARTIST, RAW_JSON
from utils import save_json

load_dotenv()
TOKEN = os.getenv("GENIUS_TOKEN")

if not TOKEN:
    raise ValueError("GENIUS_TOKEN not found in environment variables.")

genius = lyricsgenius.Genius(TOKEN, timeout=15, skip_non_songs=True, excluded_terms=["(Remix)", "(Live)"])

all_songs = []

for artist_name in tqdm(ARTISTS, desc="Fetching Artists"):
    artist = genius.search_artist(artist_name, max_songs=N_SONGS_PER_ARTIST)
    for song in artist.songs:
        all_songs.append({
            "artist": artist_name,
            "title": song.title,
            "lyrics": song.lyrics
        })

save_json(RAW_JSON, all_songs)
print(f"Saved raw lyrics to {RAW_JSON}")
