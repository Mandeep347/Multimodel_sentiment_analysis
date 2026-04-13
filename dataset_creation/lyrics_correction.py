"""
fetch_hindi_lyrics.py
=====================
Fetches Hindi lyrics from Genius for each song in the Bollywood CSV,
replaces the existing (English/translated) lyrics, and fixes the
valence column name (human_valence → valence).

Just edit the CONFIG block below and press Run (F5) in VSCode.

Dependencies:
    pip install requests beautifulsoup4 pandas tqdm
"""

# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║                          ⚙️  CONFIGURATION                                  ║
# ║  Edit these values — nothing below this block needs to be touched.          ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

GENIUS_TOKEN    = "Nc-J8PO3qimVlYDVBvIhVbQQD33n9Uuhiqs_DlG3_W85ihInSa0fZAebDiItjjgU"  # Paste your Genius API token here

INPUT_CSV       = "bollywood_human_ann.csv"        # Your Bollywood dataset CSV
OUTPUT_CSV      = "bollywood_dataset_hindi.csv"  # Output CSV with Hindi lyrics

# Column name for valence in your Bollywood CSV (will be renamed to "valence")
VALENCE_COLUMN  = "human_valence"

# How many seconds to wait between Genius requests (be polite to the API)
REQUEST_DELAY   = 0.5

# Parallel workers for fetching (keep low to avoid Genius rate-limiting)
WORKERS         = 3

# Set to an integer (e.g. 20) to test on a small subset; None = all rows
LIMIT           = None

# ══════════════════════════════════════════════════════════════════════════════
#  Nothing below this line needs to be edited.
# ══════════════════════════════════════════════════════════════════════════════

import logging
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import requests
from bs4 import BeautifulSoup
from tqdm import tqdm

# ─────────────────────────────── logging ─────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ─────────────────────────────── Genius helpers ───────────────────────────────

GENIUS_SEARCH_URL = "https://api.genius.com/search"
HEADERS = {"Authorization": f"Bearer {GENIUS_TOKEN}"}


def search_genius(track_name: str, track_artist: str) -> str | None:
    """
    Search Genius for the track and return the lyrics page URL, or None
    if no match is found.
    Uses only the primary artist to avoid malformed queries with | separators.
    """
    primary = re.split(r'[|&,/]|\bft\.?\b|\bfeat\.?\b|\bx\b', track_artist, flags=re.IGNORECASE)[0].strip()
    query   = f"{primary} {track_name}"

    try:
        resp = requests.get(
            GENIUS_SEARCH_URL,
            headers=HEADERS,
            params={"q": query},
            timeout=10,
        )
        resp.raise_for_status()
        hits = resp.json().get("response", {}).get("hits", [])
        if not hits:
            return None
        # Return the URL of the top result
        return hits[0]["result"]["url"]
    except Exception as exc:
        log.warning("  Genius search failed for '%s – %s': %s", track_artist, track_name, exc)
        return None


def scrape_lyrics(url: str) -> str | None:
    """
    Scrape lyrics text from a Genius song page.
    Returns the raw lyrics string, or None on failure.
    """
    try:
        resp = requests.get(url, timeout=15, headers={
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"
        })
        resp.raise_for_status()
    except Exception as exc:
        log.warning("  Failed to fetch Genius page %s: %s", url, exc)
        return None

    soup = BeautifulSoup(resp.text, "html.parser")

    # Genius wraps lyrics in data-lyrics-container divs
    containers = soup.find_all("div", attrs={"data-lyrics-container": "true"})
    if not containers:
        # Fallback: older page layout used a single div with class "lyrics"
        fallback = soup.find("div", class_="lyrics")
        if fallback:
            return fallback.get_text(separator="\n").strip()
        return None

    parts = []
    for container in containers:
        # Replace <br> tags with newlines before extracting text
        for br in container.find_all("br"):
            br.replace_with("\n")
        parts.append(container.get_text(separator="\n"))

    lyrics = "\n".join(parts).strip()

    # Remove section headers like [Verse 1], [Chorus], etc.
    lyrics = re.sub(r"\[.*?\]", "", lyrics)

    # Collapse excessive blank lines
    lyrics = re.sub(r"\n{3,}", "\n\n", lyrics).strip()

    return lyrics if lyrics else None


def fetch_lyrics(track_name: str, track_artist: str) -> str:
    """
    Full pipeline: search Genius → scrape page → return lyrics.
    Returns empty string if anything fails.
    """
    time.sleep(REQUEST_DELAY)   # rate-limit courtesy pause

    url = search_genius(track_name, track_artist)
    if url is None:
        log.info("  No Genius result: %s – %s", track_artist, track_name)
        return ""

    lyrics = scrape_lyrics(url)
    if lyrics is None:
        log.info("  Lyrics not scraped: %s – %s  (%s)", track_artist, track_name, url)
        return ""

    log.info("  ✔ Got lyrics: %s – %s  (%d chars)", track_artist, track_name, len(lyrics))
    return lyrics


# ─────────────────────────────── main ────────────────────────────────────────

def main():
    # ── Load CSV ──────────────────────────────────────────────────────────────
    log.info("Loading: %s", INPUT_CSV)
    df = pd.read_csv(INPUT_CSV)
    log.info("Rows: %d  |  Columns: %s", len(df), list(df.columns))

    # ── Validate required columns ─────────────────────────────────────────────
    missing = {"track_name", "track_artist"} - set(df.columns)
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    # ── Fix valence column name ───────────────────────────────────────────────
    if VALENCE_COLUMN in df.columns and VALENCE_COLUMN != "valence":
        df.rename(columns={VALENCE_COLUMN: "valence"}, inplace=True)
        log.info("Renamed column '%s' → 'valence'", VALENCE_COLUMN)
    elif "valence" not in df.columns:
        log.warning(
            "Neither '%s' nor 'valence' column found — valence will be missing from output.",
            VALENCE_COLUMN,
        )

    # ── Limit rows for testing ────────────────────────────────────────────────
    if LIMIT is not None:
        df = df.head(LIMIT)
        log.info("LIMIT = %d  (set LIMIT = None to process all rows)", LIMIT)

    # ── Fetch lyrics in parallel ──────────────────────────────────────────────
    lyrics_map: dict[int, str] = {}   # index → lyrics

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {
            executor.submit(fetch_lyrics, row["track_name"], row["track_artist"]): idx
            for idx, row in df.iterrows()
        }
        with tqdm(total=len(futures), desc="Fetching lyrics", unit="song") as pbar:
            for future in as_completed(futures):
                idx = futures[future]
                try:
                    lyrics_map[idx] = future.result()
                except Exception as exc:
                    log.error("Unexpected error for row %d: %s", idx, exc)
                    lyrics_map[idx] = ""
                pbar.update(1)

    # ── Replace lyrics column ─────────────────────────────────────────────────
    df["lyrics"] = df.index.map(lyrics_map)

    # ── Stats ─────────────────────────────────────────────────────────────────
    found   = (df["lyrics"].str.len() > 0).sum()
    missing = len(df) - found
    log.info("Lyrics found: %d  |  Left empty (not found): %d", found, missing)

    # ── Save ──────────────────────────────────────────────────────────────────
    df.to_csv(OUTPUT_CSV, index=False)
    log.info("✔ Saved: %s  (%d rows × %d columns)", OUTPUT_CSV, len(df), len(df.columns))


if __name__ == "__main__":
    main()