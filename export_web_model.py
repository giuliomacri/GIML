"""
Export the trained network and its scalers to docs/model.json for the browser GUI.

The weights are stored as base64-encoded float32 arrays, so the GUI computes exactly what
Keras computes, without TensorFlow.js.

Usage:
    python export_web_model.py
"""

import base64
import json
import os

import numpy as np

from giml_predict import MODEL_PATH, SCALERS_PATH, X_FEATURES, Y_FEATURES, load_model

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, "docs", "model.json")

# The representative observables x* of Fig. 5 and Table 3 in the paper, from the dataset (pre-filled in the GUI)
EXAMPLE_X = [0.34112, 1.51325, 0.5504, 0.26875, 0.32914, 0.94925, 3.34834, 230.843]
# The interior structure y* that produced x* in the dataset (the dashed lines of Fig. 5)
EXAMPLE_Y = [0.01271, 0.05578, 0.13673, 0.63722, 0.15756, 859.22882, 1182.05946, 1268.69378,
             2634.34909, 6893.6039, 0.81745, 15.78067, 13.0]


def b64(a):
    return base64.b64encode(np.ascontiguousarray(a, dtype="<f4").tobytes()).decode("ascii")


def main():
    model = load_model(MODEL_PATH)
    with open(SCALERS_PATH) as f:
        scalers = json.load(f)

    layers, dropout = [], None
    for layer in model.layers:
        cls = layer.__class__.__name__
        if cls == "Dense":
            W, b = layer.get_weights()
            layers.append({"n_in": int(W.shape[0]), "n_out": int(W.shape[1]),
                           "activation": layer.get_config()["activation"],
                           "W": b64(W), "b": b64(b)})
        elif cls == "Dropout":
            dropout = float(layer.get_config()["rate"])

    out = {
        "paper": "Macrì & Casotto (2025), A&A 699, A261, doi:10.1051/0004-6361/202554481",
        "dropout": dropout,
        "layers": layers,
        "X": {"names": [n for n, _, _ in X_FEATURES], "labels": [d for _, d, _ in X_FEATURES],
              "units": [u for _, _, u in X_FEATURES], **scalers["X"]},
        "Y": {"names": [n for n, _, _ in Y_FEATURES], "labels": [d for _, d, _ in Y_FEATURES],
              "units": [u for _, _, u in Y_FEATURES], **scalers["Y"]},
        "example_x": EXAMPLE_X,
        "example_y": EXAMPLE_Y,
        "radius_km": 2631.2,
    }
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"Saved {OUT_PATH} ({os.path.getsize(OUT_PATH) / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
