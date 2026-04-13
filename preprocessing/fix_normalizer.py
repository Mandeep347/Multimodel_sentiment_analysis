# fix_normalizer.py
# Place this in your preprocessing/ folder and run it ONCE
# python fix_normalizer.py

import joblib
import os
import sys

# Add preprocessing folder to path so ValenceNormalizer is findable
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from label_preprocessing import ValenceNormalizer

OUTPUT_DIR = "pipeline_outputs"

# Load the old object (works here because we're in the right folder)
normalizer = joblib.load(os.path.join(OUTPUT_DIR, "label_normalizer.pkl"))

# Re-save as a plain dict — no class dependency, loadable anywhere
normalizer_dict = {
    'mean': float(normalizer.mean_),
    'std':  float(normalizer.std_)
}
joblib.dump(normalizer_dict, os.path.join(OUTPUT_DIR, "label_normalizer.pkl"))

print(f"Re-saved label_normalizer.pkl as plain dict:")
print(f"  mean = {normalizer_dict['mean']:.6f}")
print(f"  std  = {normalizer_dict['std']:.6f}")
print("Done — label_normalizer.pkl is now portable.")