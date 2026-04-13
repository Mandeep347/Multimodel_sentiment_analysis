import re



#----------------------- pre process hindi lyrics --------------#


def preprocess_english_lyrics(text: str) -> str:
    """
    Clean English song lyrics for transformer tokenization.
    
    Each step has a specific reason:
    
    1. Lowercase: reduces vocabulary size; 'Love' and 'love' should map
       to the same token in most tokenizers
    2. Remove structural tags: [Chorus], [Verse 1], (Bridge) etc. are
       metadata — the model should learn from words, not song structure
    3. Remove URLs/mentions: often present in scraped lyrics
    4. Remove punctuation: most pretrained models (BERT, RoBERTa) handle
       punctuation internally; extra commas/hyphens in raw lyrics are noise
    5. Normalize whitespace: multiple spaces/newlines cause inconsistent
       tokenization
    """
    if not isinstance(text, str) or text.strip() == "":
        return ""

    # 1. Lowercase
    text = text.lower()

    # 2. Remove structural/metadata tags: [chorus], [verse 1], (bridge), etc.
    text = re.sub(r'\[.*?\]', ' ', text)
    text = re.sub(r'\(.*?\)', ' ', text)

    # 3. Remove URLs and social handles
    text = re.sub(r'http\S+|www\.\S+', ' ', text)
    text = re.sub(r'@\w+', ' ', text)

    # 4. Remove non-alphabetic characters (keep spaces)
    #    Keep apostrophes for contractions: don't, can't etc.
    text = re.sub(r"[^a-z\s']", ' ', text)

    # 5. Normalize whitespace (collapse multiple spaces/newlines)
    text = re.sub(r'\s+', ' ', text).strip()

    return text


#--------------- preprocess hindi lyrics -------------------#


def preprocess_hindi_lyrics(text: str) -> str:
    """
    Clean Hindi lyrics in Devanagari script.
    
    Unicode range for Devanagari: U+0900 to U+097F
    This includes:
      - Consonants (क ख ग ...)
      - Vowels and matras (आ इ ई ...)
      - Numerals (०-९) — we remove these too
      - Punctuation (।, ॥) — we remove these
    
    Why keep ONLY Devanagari?
    - Hindi song data often has romanized transliterations mixed in
    - English words (song credits, metadata) contaminate the vocabulary
    - Devanagari-only ensures the multilingual model (e.g., MuRIL, 
      mBERT) focuses on the correct script representation
    - Removes structural tags that may be in English or mixed script
    """
    if not isinstance(text, str) or text.strip() == "":
        return ""

    # Remove English structural tags before script filtering
    text = re.sub(r'\[.*?\]', ' ', text)
    text = re.sub(r'\(.*?\)', ' ', text)

    # Keep ONLY Devanagari characters (U+0900–U+097F) and spaces
    # This removes: English, numerals, punctuation, special chars
    text = re.sub(r'[^\u0900-\u097F\s]', ' ', text)

    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()

    return text




#--------------------------------- Shared Improvements: Deduplication and Truncation -----------------#




def remove_repeated_lines(text: str, threshold: float = 0.8) -> str:
    """
    Songs repeat choruses 4-6 times. Repeated lines:
      - Waste token budget (most transformers cap at 512 tokens)
      - Cause the model to overweight those lines in attention
      - Don't add new semantic information
    
    Strategy: keep a line only if it hasn't been seen before.
    Use fuzzy matching for near-duplicates (e.g., slight punctuation differences).
    """
    lines = [l.strip() for l in text.split('\n') if l.strip()]
    seen = []
    unique_lines = []

    for line in lines:
        is_duplicate = False
        for seen_line in seen:
            # Simple character overlap ratio
            overlap = len(set(line.split()) & set(seen_line.split()))
            total   = max(len(set(line.split()) | set(seen_line.split())), 1)
            if overlap / total >= threshold:
                is_duplicate = True
                break
        if not is_duplicate:
            unique_lines.append(line)
            seen.append(line)

    return ' '.join(unique_lines)


def handle_long_lyrics(
    text: str,
    max_tokens: int = 512,
    strategy: str = 'truncate',
    avg_chars_per_token: float = 4.5
) -> str:
    """
    Most transformer models have a 512-token input limit.
    Exceeding it causes silent truncation inside the tokenizer — you 
    lose the end of the lyrics without knowing it.
    
    Two strategies:
    
    A) 'truncate': Keep first N tokens. Works because the first verse 
       typically sets the emotional tone.
    
    B) 'chunk': Split lyrics into overlapping chunks, encode each, 
       then pool the embeddings. More thorough but complex.
    
    For valence prediction, 'truncate' is usually sufficient because:
    - Valence is a global song property
    - First verse + chorus captures the dominant mood
    
    avg_chars_per_token ≈ 4.5 for English (BPE tokenizers like RoBERTa)
                        ≈ 2.5 for Devanagari (subword tokens tend shorter)
    """
    max_chars = int(max_tokens * avg_chars_per_token)

    if strategy == 'truncate':
        return text[:max_chars].rsplit(' ', 1)[0]  # don't cut mid-word

    elif strategy == 'chunk':
        # Return list of chunks — caller handles multi-chunk encoding
        overlap = max_chars // 4
        chunks = []
        start = 0
        while start < len(text):
            end = start + max_chars
            chunk = text[start:end]
            if end < len(text):
                chunk = chunk.rsplit(' ', 1)[0]
            chunks.append(chunk)
            start += max_chars - overlap
        return chunks

    else:
        raise ValueError(f"Unknown strategy: {strategy}")


def preprocess_lyrics_pipeline(
    text: str,
    language: str,
    max_tokens: int = 512,
    strategy: str = 'truncate',
    avg_chars_per_token: float = None
) -> str:
    """
    Master pipeline — language-aware, order matters.
    
    Order: script cleaning → deduplication → length handling
    
    Why this order?
    - Script cleaning reduces text size first (more accurate length estimate)
    - Deduplication on clean text avoids near-matches due to punctuation
    - Truncation last so we keep max unique content
    """
    assert language in ('english', 'hindi'), "language must be 'english' or 'hindi'"

    if language == 'english':
        text = preprocess_english_lyrics(text)
        chars_per_token = avg_chars_per_token or 4.5
    else:
        text = preprocess_hindi_lyrics(text)
        chars_per_token = avg_chars_per_token or 2.5

    text = remove_repeated_lines(text)
    text = handle_long_lyrics(text, max_tokens=max_tokens,
                               strategy=strategy,
                               avg_chars_per_token=chars_per_token)

    return text


# Apply to full DataFrames
def apply_lyrics_preprocessing(spotify_df, bollywood_df, lyrics_col='lyrics'):
    spotify_df   = spotify_df.copy()
    bollywood_df = bollywood_df.copy()

    print("Processing Spotify lyrics...")
    spotify_df['lyrics_clean'] = spotify_df[lyrics_col].apply(
        lambda x: preprocess_lyrics_pipeline(x, language='english')
    )

    print("Processing Bollywood lyrics...")
    bollywood_df['lyrics_clean'] = bollywood_df[lyrics_col].apply(
        lambda x: preprocess_lyrics_pipeline(x, language='hindi')
    )

    # Report empty results
    sp_empty  = (spotify_df['lyrics_clean'] == '').sum()
    bw_empty  = (bollywood_df['lyrics_clean'] == '').sum()
    print(f"\nEmpty after cleaning — Spotify: {sp_empty}, Bollywood: {bw_empty}")
    print("Inspect these rows — they may need manual review or removal.")

    return spotify_df, bollywood_df