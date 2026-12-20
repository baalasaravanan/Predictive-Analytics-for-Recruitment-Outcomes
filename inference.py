"""Score a numeric CatBoost export without loading untrusted Python objects."""
from pathlib import Path
import json
import math
import struct

HERE = Path(__file__).resolve().parent

def read_artifact(name):
    return json.loads((HERE / name).read_text(encoding="utf-8"))

def positive_score(model, record):
    # CatBoost compares float32 input values to float32 thresholds.
    x = [struct.unpack("f", struct.pack("f", record[k]))[0] for k in model["fields"]]
    margin = 0.0
    for tests, leaves in model["trees"]:
        idx = 0
        for level, (col, threshold) in enumerate(tests):
            if x[col] > threshold:
                idx |= 1 << level
        margin += leaves[idx]
    margin = margin * model["scale"] + model["bias"]
    return 1.0 / (1.0 + math.exp(-margin))
