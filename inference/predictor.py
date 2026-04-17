# predictor.py
#
# Self-contained inference class for multimodal valence prediction.
# Replicates the exact preprocessing pipeline used during training:
#   1. Median imputation for NaN/Inf
#   2. Outlier clipping at ±4σ
#   3. StandardScaler normalization
#   4. mBERT tokenization (max_length=512)
#   5. Domain embedding (0=Spotify/English, 1=Bollywood/Hindi)
#   6. Inverse-transform z-scored output → 0–1 valence
#
# Usage:
#   predictor = ValencePredictor()
#   result = predictor.predict(
#       lyrics="Never gonna give you up...",
#       audio_features=np.array([...]),   # 29-dim, RAW (unscaled)
#       domain=0                           # 0=English, 1=Hindi
#   )
#   print(result)
#   # {"valence": 0.71, "valence_zscore": 0.87, "domain": "spotify"}

import os
import sys
import numpy as np
import torch
import joblib
import pickle

# ── Allow imports from sibling folders ────────────────────────────────────────
_THIS_DIR    = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR  = os.path.dirname(_THIS_DIR)
_PREPROC_DIR = os.path.join(_PARENT_DIR, "preprocessing")

for _p in [_THIS_DIR, _PARENT_DIR, _PREPROC_DIR]:
    if _p not in sys.path:
        sys.path.insert(0, _p)

from transformers import AutoTokenizer
import model_training.config as config
from model_training.model import MultimodalValenceModel


# ── Helper: load pkl with joblib fallback ──────────────────────────────────────
def _load_pkl(path: str):
    try:
        with open(path, "rb") as f:
            return pickle.load(f)
    except Exception:
        return joblib.load(path)


# ── Main predictor class ───────────────────────────────────────────────────────

class ValencePredictor:
    """
    Loads all frozen artifacts once at construction time.
    Call predict() for each new song — fast, no re-loading.

    Parameters
    ----------
    model_path   : path to best_model.pt
    artifacts_dir: path to pipeline_outputs/ folder (contains pkl/npy artifacts)
    device       : 'cuda', 'cpu', or None (auto-detect)
    """

    DOMAIN_LABELS = {0: "spotify", 1: "bollywood"}

    def __init__(
        self,
        model_path:    str = None,
        artifacts_dir: str = None,
        device:        str = None,
    ):
        # ── Resolve default paths ──────────────────────────────────────
        if model_path is None:
            model_path = os.path.join(_THIS_DIR, config.MODEL_SAVE_DIR, "best_model.pt")

        if artifacts_dir is None:
            artifacts_dir = config.OUTPUT_DIR   # "../preprocessing/pipeline_outputs"
            if not os.path.isabs(artifacts_dir):
                # Make relative to this file's location, not cwd
                artifacts_dir = os.path.normpath(
                    os.path.join(_THIS_DIR, artifacts_dir)
                )

        print(f"[ValencePredictor] model     : {model_path}")
        print(f"[ValencePredictor] artifacts : {artifacts_dir}")

        # ── Device ────────────────────────────────────────────────────
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        print(f"[ValencePredictor] device    : {self.device}")

        # ── Load frozen preprocessing artifacts ───────────────────────
        self._col_medians   = _load_pkl(os.path.join(artifacts_dir, "col_medians.pkl"))
        self._clip_bounds   = _load_pkl(os.path.join(artifacts_dir, "clip_bounds.pkl"))
        self._audio_scaler  = _load_pkl(os.path.join(artifacts_dir, "audio_scaler.pkl"))
        self._label_norm    = _load_pkl(os.path.join(artifacts_dir, "label_normalizer.pkl"))

        # col_medians may be a plain numpy array or a dict — handle both
        if isinstance(self._col_medians, np.ndarray):
            self._medians_array = self._col_medians          # shape (29,)
        elif isinstance(self._col_medians, dict):
            # dict keyed by column name — load ordered list from pkl
            audio_cols = _load_pkl(os.path.join(artifacts_dir, "audio_cols.pkl"))
            self._medians_array = np.array(
                [self._col_medians[c] for c in audio_cols], dtype=np.float32
            )
        else:
            self._medians_array = np.array(self._col_medians, dtype=np.float32)

        # clip_bounds: {"lower": array(29,), "upper": array(29,)}
        self._clip_lower = np.array(self._clip_bounds["lower"], dtype=np.float32)
        self._clip_upper = np.array(self._clip_bounds["upper"], dtype=np.float32)

        print("[ValencePredictor] Preprocessing artifacts loaded ✓")

        # ── Load tokenizer ────────────────────────────────────────────
        print(f"[ValencePredictor] Loading tokenizer: {config.TEXT_MODEL_NAME}")
        self._tokenizer = AutoTokenizer.from_pretrained(config.TEXT_MODEL_NAME)
        print("[ValencePredictor] Tokenizer loaded ✓")

        # ── Load model ────────────────────────────────────────────────
        print("[ValencePredictor] Loading model weights …")
        self._model = MultimodalValenceModel()
        state_dict  = torch.load(model_path, map_location=self.device)

        # Handle both raw state_dict and checkpoint dicts
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]

        self._model.load_state_dict(state_dict)
        self._model.to(self.device)
        self._model.eval()
        print("[ValencePredictor] Model ready ✓")

    # ── Public API ────────────────────────────────────────────────────────────

    def predict(
        self,
        lyrics:         str,
        audio_features: np.ndarray,
        domain:         int = 0,
    ) -> dict:
        """
        Predict valence for one song.

        Parameters
        ----------
        lyrics         : clean lyrics string (structural tags already removed
                         if you have them; raw lyrics also work)
        audio_features : np.ndarray shape (29,) — RAW unscaled Librosa features
                         in this exact column order:
                         mfcc_1..13, chroma_1..12,
                         spectral_centroid, spectral_bandwidth, zcr, rms
        domain         : 0 = English/Spotify, 1 = Hindi/Bollywood

        Returns
        -------
        dict with keys:
            valence       : float in [0, 1]
            valence_zscore: float (raw model output)
            domain        : str ("spotify" or "bollywood")
            confidence    : str ("low" | "medium" | "high") — heuristic
        """
        # ── Input validation ──────────────────────────────────────────
        if not isinstance(lyrics, str) or not lyrics.strip():
            raise ValueError("lyrics must be a non-empty string.")

        audio_features = np.array(audio_features, dtype=np.float32).flatten()
        if audio_features.shape[0] != config.AUDIO_INPUT_DIM:
            raise ValueError(
                f"audio_features must have {config.AUDIO_INPUT_DIM} elements, "
                f"got {audio_features.shape[0]}."
            )

        if domain not in (0, 1):
            raise ValueError("domain must be 0 (English) or 1 (Hindi).")

        # ── Step 1: Preprocess audio (mirror training pipeline exactly) ─
        audio_scaled = self._preprocess_audio(audio_features)

        # ── Step 2: Tokenize lyrics ────────────────────────────────────
        encoding = self._tokenizer(
            lyrics,
            max_length  = config.MAX_SEQ_LEN,
            truncation  = True,
            padding     = "max_length",
            return_tensors = "pt",
        )

        # ── Step 3: Build tensors ──────────────────────────────────────
        input_ids      = encoding["input_ids"].to(self.device)        # (1, 512)
        attention_mask = encoding["attention_mask"].to(self.device)   # (1, 512)
        audio_tensor   = torch.tensor(
            audio_scaled, dtype=torch.float32
        ).unsqueeze(0).to(self.device)                                 # (1, 29)
        domain_tensor  = torch.tensor(
            [domain], dtype=torch.long
        ).to(self.device)                                              # (1,)

        # ── Step 4: Forward pass ───────────────────────────────────────
        with torch.no_grad():
            z_score = self._model(
                input_ids, attention_mask, audio_tensor, domain_tensor
            ).item()   # scalar z-scored valence

        # ── Step 5: Inverse-transform to 0–1 scale ────────────────────
        valence = self._inverse_transform(z_score)
        valence = float(np.clip(valence, 0.0, 1.0))

        return {
            "valence":        round(valence, 4),
            "valence_zscore": round(z_score, 4),
            "domain":         self.DOMAIN_LABELS[domain],
            "confidence":     self._confidence(valence),
        }

    def predict_batch(
        self,
        items: list,
    ) -> list:
        """
        Predict valence for multiple songs efficiently in one forward pass.

        Parameters
        ----------
        items : list of dicts, each with keys:
                  "lyrics"         : str
                  "audio_features" : np.ndarray (29,)
                  "domain"         : int (0 or 1)

        Returns
        -------
        list of result dicts (same order as input)
        """
        if not items:
            return []

        all_input_ids, all_masks, all_audio, all_domain = [], [], [], []

        for item in items:
            lyrics         = item["lyrics"]
            audio_features = np.array(item["audio_features"], dtype=np.float32).flatten()
            domain         = item.get("domain", 0)

            audio_scaled = self._preprocess_audio(audio_features)
            encoding     = self._tokenizer(
                lyrics,
                max_length     = config.MAX_SEQ_LEN,
                truncation     = True,
                padding        = "max_length",
                return_tensors = "pt",
            )
            all_input_ids.append(encoding["input_ids"])
            all_masks.append(encoding["attention_mask"])
            all_audio.append(torch.tensor(audio_scaled, dtype=torch.float32))
            all_domain.append(domain)

        input_ids      = torch.cat(all_input_ids).to(self.device)
        attention_mask = torch.cat(all_masks).to(self.device)
        audio_tensor   = torch.stack(all_audio).to(self.device)
        domain_tensor  = torch.tensor(all_domain, dtype=torch.long).to(self.device)

        with torch.no_grad():
            z_scores = self._model(
                input_ids, attention_mask, audio_tensor, domain_tensor
            ).cpu().numpy()   # (N,)

        results = []
        for i, (item, z) in enumerate(zip(items, z_scores)):
            domain  = item.get("domain", 0)
            valence = float(np.clip(self._inverse_transform(float(z)), 0.0, 1.0))
            results.append({
                "valence":        round(valence, 4),
                "valence_zscore": round(float(z), 4),
                "domain":         self.DOMAIN_LABELS[domain],
                "confidence":     self._confidence(valence),
            })

        return results

    # ── Private helpers ───────────────────────────────────────────────────────

    def _preprocess_audio(self, raw: np.ndarray) -> np.ndarray:
        """
        Applies the exact 3-step audio preprocessing from training:
          1. Median imputation  (col_medians.pkl)
          2. Clip at ±4σ        (clip_bounds.pkl)
          3. StandardScaler     (audio_scaler.pkl)
        """
        x = raw.copy().astype(np.float32)

        # Step 1: impute NaN and Inf with training medians
        bad_mask = ~np.isfinite(x)
        if bad_mask.any():
            x[bad_mask] = self._medians_array[bad_mask]

        # Step 2: clip outliers at ±4σ bounds
        x = np.clip(x, self._clip_lower, self._clip_upper)

        # Step 3: StandardScaler (fitted on Spotify train only — frozen)
        x = self._audio_scaler.transform(x.reshape(1, -1)).flatten()

        return x.astype(np.float32)

    def _inverse_transform(self, z: float) -> float:
        """Convert z-scored model output back to 0–1 valence."""
        norm = self._label_norm

        if isinstance(norm, dict):
            # Saved as {"mean": ..., "std": ...}
            return float(z * norm["std"] + norm["mean"])
        elif hasattr(norm, "inverse_transform"):
            # sklearn StandardScaler
            return float(
                norm.inverse_transform(np.array([[z]]))[0][0]
            )
        elif hasattr(norm, "mean_") and hasattr(norm, "scale_"):
            return float(z * norm.scale_ + norm.mean_)
        else:
            raise TypeError(
                f"Unsupported label_normalizer type: {type(norm)}. "
                "Expected dict with 'mean'/'std' or sklearn StandardScaler."
            )

    @staticmethod
    def _confidence(valence: float) -> str:
        """
        Heuristic confidence label based on distance from the midpoint (0.5).
        Predictions near 0.5 are harder — the model is less certain.
        """
        dist = abs(valence - 0.5)
        if dist >= 0.25:
            return "high"
        elif dist >= 0.12:
            return "medium"
        else:
            return "low"


# ── CLI smoke test ────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    print("\n" + "="*60)
    print("ValencePredictor — smoke test")
    print("="*60)

    predictor = ValencePredictor()

    # ── Single prediction ─────────────────────────────────────────────
    dummy_audio = np.random.randn(29).astype(np.float32)

    result = predictor.predict(
        lyrics         = "I feel happy today, the sun is shining bright",
        audio_features = dummy_audio,
        domain         = 0,
    )
    print("\nSingle prediction (English):")
    print(json.dumps(result, indent=2))

    result_hindi = predictor.predict(
        lyrics         = "तुम बिन जाऊँ कहाँ, ये दिल घबराए",
        audio_features = dummy_audio,
        domain         = 1,
    )
    print("\nSingle prediction (Hindi):")
    print(json.dumps(result_hindi, indent=2))

    # ── Batch prediction ──────────────────────────────────────────────
    batch_results = predictor.predict_batch([
        {"lyrics": "Dancing all night long",      "audio_features": np.random.randn(29), "domain": 0},
        {"lyrics": "आज मैं ऊपर, आसमाँ नीचे",     "audio_features": np.random.randn(29), "domain": 1},
        {"lyrics": "Tears falling down the rain", "audio_features": np.random.randn(29), "domain": 0},
    ])
    print("\nBatch predictions:")
    for i, r in enumerate(batch_results):
        print(f"  [{i+1}] valence={r['valence']}  confidence={r['confidence']}  domain={r['domain']}")

    print("\nSmoke test complete ✓")