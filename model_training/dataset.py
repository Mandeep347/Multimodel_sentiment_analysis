# dataset.py
import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from transformers import AutoTokenizer
import config

class ValenceDataset(Dataset):
    """
    Loads preprocessed data for multimodal valence prediction.

    Each item returns:
      input_ids       : (512,)  tokenized lyrics
      attention_mask  : (512,)  padding mask
      audio_features  : (29,)   scaled audio vector
      domain          : ()      scalar int (0=Spotify, 1=Bollywood)
      label           : ()      scalar float (z-scored valence)
    """

    def __init__(self, df: pd.DataFrame, audio: np.ndarray,
                 labels: np.ndarray, tokenizer):
        """
        Args:
            df     : parquet DataFrame with lyrics_clean and domain columns
            audio  : numpy array (N, 29) — pre-scaled audio features
            labels : numpy array (N,)    — z-scored valence labels
            tokenizer: HuggingFace tokenizer (shared across train/val/test)
        """
        # Drop any remaining empty lyrics rows defensively
        valid_mask = df['lyrics_clean'].str.strip() != ''
        self.df     = df[valid_mask].reset_index(drop=True)
        self.audio  = audio[valid_mask.values]
        self.labels = labels[valid_mask.values]

        self.tokenizer = tokenizer

        assert len(self.df) == len(self.audio) == len(self.labels), (
            f"Length mismatch: df={len(self.df)}, "
            f"audio={len(self.audio)}, labels={len(self.labels)}"
        )

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        lyrics = self.df['lyrics_clean'].iloc[idx]
        domain = int(self.df['domain'].iloc[idx])
        label  = float(self.labels[idx])
        audio  = self.audio[idx].astype(np.float32)

        # Tokenize on-the-fly
        # truncation=True is a safety net — lyrics were already
        # truncated to 512 tokens during preprocessing
        encoding = self.tokenizer(
            lyrics,
            max_length=config.MAX_SEQ_LEN,
            padding='max_length',
            truncation=True,
            return_tensors='pt'
        )

        return {
            'input_ids'     : encoding['input_ids'].squeeze(0),       # (512,)
            'attention_mask': encoding['attention_mask'].squeeze(0),   # (512,)
            'audio_features': torch.tensor(audio, dtype=torch.float32),# (29,)
            'domain'        : torch.tensor(domain, dtype=torch.long),  # scalar
            'label'         : torch.tensor(label, dtype=torch.float32) # scalar
        }


def build_tokenizer():
    """Load tokenizer once — share across all datasets."""
    print(f"Loading tokenizer: {config.TEXT_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
    print("Tokenizer loaded.")
    return tokenizer