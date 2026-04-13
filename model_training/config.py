# config.py
import os

# ── Paths ──────────────────────────────────────────────────
OUTPUT_DIR    = "../preprocessing/pipeline_outputs"
MODEL_SAVE_DIR = "saved_models"
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ── Text Encoder ───────────────────────────────────────────
# Single multilingual model handles both English and Hindi.
# mBERT is the safest default — trained on 104 languages
# including English and Hindi Devanagari.
# Alternative: "google/muril-base-cased" (Hindi-focused, slightly better
# on Devanagari but same 768-dim output)
TEXT_MODEL_NAME = "bert-base-multilingual-cased"
MAX_SEQ_LEN     = 512

# ── Audio ──────────────────────────────────────────────────
AUDIO_INPUT_DIM  = 29      # mfcc(13) + chroma(12) + centroid + bandwidth + zcr + rms
AUDIO_HIDDEN_DIM = 128

# ── Domain Embedding ───────────────────────────────────────
NUM_DOMAINS       = 2      # 0=Spotify, 1=Bollywood
DOMAIN_EMBED_DIM  = 16

# ── Fusion ─────────────────────────────────────────────────
# 768 (text) + 128 (audio) + 16 (domain) = 912
FUSION_INPUT_DIM  = 768 + AUDIO_HIDDEN_DIM + DOMAIN_EMBED_DIM  # 912
FUSION_HIDDEN_DIM = 256
DROPOUT_1         = 0.3
DROPOUT_2         = 0.2

# ── Training ───────────────────────────────────────────────
BATCH_SIZE          = 16
NUM_EPOCHS          = 30
PATIENCE            = 5          # early stopping patience
TEXT_LR             = 1e-5       # low LR for pretrained encoder
OTHER_LR            = 1e-3       # higher LR for audio + fusion layers
WEIGHT_DECAY        = 1e-4
FREEZE_TEXT_EPOCHS  = 3          # freeze text encoder for first N epochs
                                  # then unfreeze with TEXT_LR

# ── Bollywood K-Fold ───────────────────────────────────────
BW_N_FOLDS = 5

# ── Reproducibility ────────────────────────────────────────
SEED = 42