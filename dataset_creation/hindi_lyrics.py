"""
fetch_hindi_lyrics.py
=====================
Fetches Hindi lyrics from Genius for each song in the Bollywood CSV and
replaces the existing English-translated lyrics.

Three possible outcomes per song:
  1. Genius returns Devanagari lyrics   → used as-is          ✔
  2. Genius returns Roman Hindi lyrics  → transliterated to
                                          Devanagari via
                                          indic_transliteration ✔
  3. Genius returns English lyrics or
     nothing found                      → cell left empty      ○

Saves a checkpoint after every song so it resumes safely if interrupted.

Just edit the CONFIG block and press Run (F5) in VSCode.

Dependencies:
    pip install lyricsgenius indic-transliteration pandas tqdm
"""

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          ⚙️  CONFIGURATION                                  ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

GENIUS_TOKEN    = "D-KeZZf_sD4JWHLWxLRWv22r6Vl4nsfhWKaYiG9JmL5fEDJimwamWolYwLXDvYp4"

INPUT_CSV       = "bollywood_final_english_lyrics.csv"
OUTPUT_CSV      = "bollywood_final_hindi_lyrics.csv"
CHECKPOINT_FILE = "lyrics_checkpoint.json"    # auto-created; enables resume
 
# ══════════════════════════════════════════════════════════════════════════════
#  Nothing below this line needs to be edited.
# ══════════════════════════════════════════════════════════════════════════════
 
import json
import logging
import os
import re
 
import lyricsgenius
import pandas as pd
from indic_transliteration import sanscript
from indic_transliteration.sanscript import transliterate
from tqdm import tqdm
 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)
 
 
# ─────────────────────────────── script detection ────────────────────────────
 
# Common English function words that would not appear in Roman Hindi
_ENGLISH_MARKERS = {
    "the", "is", "are", "was", "were", "have", "has", "had", "been",
    "your", "their", "there", "some", "what", "that", "with", "this",
    "from", "they", "will", "would", "could", "should", "about",
    "into", "than", "then", "when", "also", "just", "like", "more",
    "you", "she", "her", "him", "his", "its", "our", "who", "whom",
}
 
 
def is_devanagari(text: str) -> bool:
    """True if more than 50% of alphabetic characters are Devanagari."""
    devanagari = re.findall(r"[\u0900-\u097F]", text)
    alpha       = re.findall(r"[a-zA-Z\u0900-\u097F]", text)
    if not alpha:
        return False
    return len(devanagari) / len(alpha) > 0.5
 
 
def is_english(text: str) -> bool:
    """True if more than 5% of words are common English function words."""
    words = re.findall(r"\b[a-zA-Z]+\b", text.lower())
    if not words:
        return False
    english_count = sum(1 for w in words if w in _ENGLISH_MARKERS)
    return english_count / len(words) > 0.05
 
 
def classify_lyrics(text: str) -> str:
    """
    Returns one of:
      'devanagari'  – already in Hindi script, use as-is
      'roman_hindi' – Roman-script Hindi, needs transliteration
      'english'     – English translation, discard
    """
    if is_devanagari(text):
        return "devanagari"
    if is_english(text):
        return "english"
    return "roman_hindi"
 
 
# ─────────────────────────────── transliteration ─────────────────────────────
 
def roman_to_devanagari(text: str) -> str:
    """
    Convert Roman Hindi (Genius-style informal ITRANS) to Devanagari.
 
    Genius uses informal romanization (e.g. 'zindagi', 'aa', 'hai') which
    is closest to ITRANS among the available schemes.
    The output is a best-effort Devanagari conversion — phonetically accurate
    but may differ from standard spelling for some words.
    """
    # Pre-process: lowercase so ITRANS rules apply correctly
    text = text.lower()
    try:
        result = transliterate(text, sanscript.ITRANS, sanscript.DEVANAGARI)
        return result.strip()
    except Exception as exc:
        log.warning("  Transliteration failed: %s", exc)
        return ""
 
 
# ─────────────────────────────── Genius helpers ───────────────────────────────
 
def primary_artist(track_artist: str) -> str:
    """
    Extract the first/primary artist from a multi-artist string.
    'Kishore Kumar|Lata Mangeshkar'  →  'Kishore Kumar'
    'A.R. Rahman & Shreya Ghoshal'   →  'A.R. Rahman'
    """
    artist = re.split(
        r"[|&,/]|\bft\.?\b|\bfeat\.?\b|\bx\b",
        track_artist,
        flags=re.IGNORECASE,
    )[0]
    return artist.strip()
 
 
def clean_lyrics(lyrics: str) -> str:
    """Strip lyricsgenius artifacts from the raw lyrics string."""
    # Remove leading title line e.g. "Song Name Lyrics\n"
    first_newline = lyrics.find("\n")
    if first_newline != -1 and "lyrics" in lyrics[:first_newline].lower():
        lyrics = lyrics[first_newline + 1:]
 
    # Remove trailing "123Embed" or "Embed"
    lyrics = re.sub(r"\d+Embed$", "", lyrics).strip()
    lyrics = re.sub(r"Embed$",    "", lyrics).strip()
 
    # Collapse excessive blank lines
    lyrics = re.sub(r"\n{3,}", "\n\n", lyrics).strip()
 
    return lyrics
 
 
def make_genius() -> lyricsgenius.Genius:
    genius = lyricsgenius.Genius(
        GENIUS_TOKEN,
        skip_non_songs=True,
        excluded_terms=["(Live)", "(Remix)", "(Cover)", "(Karaoke)", "(Instrumental)"],
        remove_section_headers=True,
        verbose=False,
        retries=3,
    )
    genius.timeout = 20
    return genius
 
 
def fetch_and_process(
    genius: lyricsgenius.Genius,
    track_name: str,
    track_artist: str,
) -> tuple[str, str]:
    """
    Fetch lyrics from Genius, classify the script, and return:
      (final_lyrics, outcome_label)
 
    outcome_label is one of:
      'devanagari'    – fetched directly in Devanagari
      'transliterated'– was Roman Hindi, converted to Devanagari
      'english'       – fetched but it's English, discarded → ''
      'not_found'     – Genius returned nothing → ''
      'error'         – exception occurred → ''
    """
    artist = primary_artist(track_artist)
 
    try:
        song = genius.search_song(title=track_name, artist=artist)
    except Exception as exc:
        log.warning("  Genius error for '%s – %s': %s", artist, track_name, exc)
        return "", "error"
 
    if song is None or not song.lyrics:
        log.info("  Not found: %s – %s", artist, track_name)
        return "", "not_found"
 
    raw = clean_lyrics(song.lyrics)
    script = classify_lyrics(raw)
 
    if script == "devanagari":
        log.info("  ✔ Devanagari: %s – %s  (%d chars)", artist, track_name, len(raw))
        return raw, "devanagari"
 
    if script == "roman_hindi":
        converted = roman_to_devanagari(raw)
        if converted:
            log.info("  ✔ Transliterated: %s – %s  (%d chars)", artist, track_name, len(converted))
            return converted, "transliterated"
        else:
            log.warning("  Transliteration empty: %s – %s", artist, track_name)
            return "", "error"
 
    # script == 'english'
    log.info("  English (discarded): %s – %s", artist, track_name)
    return "", "english"
 
 
# ─────────────────────────────── checkpoint ──────────────────────────────────
 
def load_checkpoint(path: str) -> dict:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    log.info("Checkpoint: %d songs already processed — skipping these.", len(data))
    return data
 
 
def save_checkpoint(path: str, data: dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
 
 
# ─────────────────────────────── main ────────────────────────────────────────
 
def main():
    log.info("Loading: %s", INPUT_CSV)
    df = pd.read_csv(INPUT_CSV)
    log.info("Shape: %d rows × %d columns", *df.shape)
 
    checkpoint = load_checkpoint(CHECKPOINT_FILE)
 
    log.info("Initialising Genius client...")
    genius = make_genius()
 
    new_lyrics = []
    stats = {"devanagari": 0, "transliterated": 0, "english": 0, "not_found": 0, "error": 0, "cached": 0}
 
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Fetching Hindi lyrics", unit="song"):
        track_name   = str(row["track_name"]).strip()
        track_artist = str(row["track_artist"]).strip()
        key          = f"{track_name}|||{track_artist}"
 
        # Use cached result if available
        if key in checkpoint:
            new_lyrics.append(checkpoint[key]["lyrics"])
            stats["cached"] += 1
            continue
 
        lyrics, outcome = fetch_and_process(genius, track_name, track_artist)
        new_lyrics.append(lyrics)
        stats[outcome] += 1
 
        # Save to checkpoint immediately
        checkpoint[key] = {"lyrics": lyrics, "outcome": outcome}
        save_checkpoint(CHECKPOINT_FILE, checkpoint)
 
    # Replace lyrics column
    df["lyrics"] = new_lyrics
 
    # ── Print summary ─────────────────────────────────────────────────────────
    log.info("─" * 55)
    log.info("Results:")
    log.info("  ✔ Devanagari (direct)    : %d", stats["devanagari"])
    log.info("  ✔ Transliterated to Dev  : %d", stats["transliterated"])
    log.info("  ○ From cache             : %d", stats["cached"])
    log.info("  ✗ English lyrics (empty) : %d", stats["english"])
    log.info("  ✗ Not found on Genius    : %d", stats["not_found"])
    log.info("  ✗ Errors                 : %d", stats["error"])
    log.info("─" * 55)
 
    total_hindi = stats["devanagari"] + stats["transliterated"]
    total_empty = stats["english"] + stats["not_found"] + stats["error"]
    log.info("Hindi lyrics filled : %d / %d", total_hindi + stats["cached"], len(df))
    log.info("Left empty          : %d / %d", total_empty, len(df))
 
    df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8-sig")
    log.info("✔ Saved: %s  (%d rows × %d columns)", OUTPUT_CSV, len(df), len(df.columns))
    log.info("  Encoding: utf-8-sig (UTF-8 with BOM) — Excel and VS Code will both read Devanagari correctly")
 
 
if __name__ == "__main__":
    main()
 