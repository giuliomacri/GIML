"""
Predict Ganymede's interior structure from Juice observables with the trained GIML network
(Macrì & Casotto 2025, A&A 699, A261).

The uncertainty of the prediction is estimated as in the paper: the network is run many times
with its dropout layers active (Monte Carlo dropout), and before each run Gaussian noise is
added to the observables.

Example (the observables x* of Fig. 5 in the paper; this reproduces its distributions):

    python giml_predict.py --C 0.34112 --h2 1.51325 --k2 0.5504 --phi_h2 0.26875 --phi_k2 0.32914 \
                           --A 0.94925 --phi_A 3.34834 --Ls 230.843 --rel-err 0.01 --n 10000
"""

import argparse
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(HERE, "model", "trained_model_v3_2dp_Andrade_new.keras")
SCALERS_PATH = os.path.join(HERE, "model", "scalers.json")

R_GANYMEDE_KM = 2631.2

# Inputs (observables), in the column order used for training
X_FEATURES = [
    ("C", "Normalized polar moment of inertia C/(M R^2)", ""),
    ("h2", "Re(h2), radial tidal Love number", ""),
    ("k2", "Re(k2), gravitational tidal Love number", ""),
    ("phi_h2", "Phase lag of h2", "deg"),
    ("phi_k2", "Phase lag of k2", "deg"),
    ("A", "Amplitude of the induced magnetic field", ""),
    ("phi_A", "Phase lag of the induced magnetic field", "deg"),
    ("Ls", "Libration amplitude of the icy shell at the equator", "m"),
]

# Outputs (interior structure), in the column order used for training.
# Thicknesses are fractions of Ganymede's radius; they are converted to km when printed.
Y_FEATURES = [
    ("d_s", "Icy shell thickness", "km"),
    ("d_o", "Ocean thickness", "km"),
    ("d_i", "HP ice thickness", "km"),
    ("d_m", "Mantle thickness", "km"),
    ("d_c", "Core thickness (core radius)", "km"),
    ("rho_s", "Icy shell density", "kg/m^3"),
    ("rho_o", "Ocean density", "kg/m^3"),
    ("rho_i", "HP ice density", "kg/m^3"),
    ("rho_m", "Mantle density", "kg/m^3"),
    ("rho_c", "Core density", "kg/m^3"),
    ("sigma_o", "Ocean conductivity", "S/m"),
    ("log_eta_s", "Icy shell viscosity", "log10 Pa s"),
    ("log_eta_i", "HP ice viscosity (fixed at 13 in training)", "log10 Pa s"),
]


def load_scalers(path=SCALERS_PATH):
    """Mean and scale of the standardization used in training (see compute_scalers.py)."""
    with open(path) as f:
        s = json.load(f)
    return {
        "X_mean": np.asarray(s["X"]["mean"]),
        "X_scale": np.asarray(s["X"]["scale"]),
        "Y_mean": np.asarray(s["Y"]["mean"]),
        "Y_scale": np.asarray(s["Y"]["scale"]),
    }


def load_model(path=MODEL_PATH):
    from tensorflow import keras
    return keras.models.load_model(path, compile=False)


def predict_posterior(model, scalers, x, rel_err=0.01, n_samples=10000, noise="standardized", seed=None):
    """
    Distribution of interior structures compatible with the observables x.

    x        : 8 observables, in the order of X_FEATURES and in physical units.
    rel_err  : size of the input noise (a scalar or one value per observable). 0.01 is the 1%
               used in the paper.
    noise    : "standardized" -> sigma = rel_err * |x_std|, where x_std = (x - mean) / std of the
                                 training set, as in posterior_mcd_noise() in giml_dataset_mod.py,
                                 which computed Fig. 5 of the paper (default).
               "physical"     -> sigma = rel_err * |x|, in the units of each observable.
    Returns (x_samples, y_samples) in physical units, with thicknesses as fractions of the radius.
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float).reshape(1, -1)
    rel_err = np.broadcast_to(np.asarray(rel_err, dtype=float), x.shape)
    eps = rng.normal(size=(n_samples, x.shape[1]))

    if noise == "physical":
        x_samples = x + eps * rel_err * np.abs(x)
        x_std = (x_samples - scalers["X_mean"]) / scalers["X_scale"]
    elif noise == "standardized":
        x0_std = (x - scalers["X_mean"]) / scalers["X_scale"]
        x_std = x0_std + eps * rel_err * np.abs(x0_std)
        x_samples = x_std * scalers["X_scale"] + scalers["X_mean"]
    else:
        raise ValueError("noise must be 'physical' or 'standardized'")

    # training=True keeps the dropout layers active: each row gets its own dropout mask
    y_std = model(x_std.astype("float32"), training=True).numpy()
    y_samples = y_std * scalers["Y_scale"] + scalers["Y_mean"]
    return x_samples, y_samples


def to_display_units(y):
    """Thicknesses from fractions of the radius to km."""
    y = np.array(y, dtype=float, copy=True)
    y[..., :5] *= R_GANYMEDE_KM
    return y


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name, desc, unit in X_FEATURES:
        parser.add_argument(f"--{name}", type=float, required=True,
                            help=desc + (f" [{unit}]" if unit else ""))
    parser.add_argument("--rel-err", type=float, default=0.01,
                        help="size of the input noise (default 0.01, see --noise)")
    parser.add_argument("--n", type=int, default=10000, help="number of Monte Carlo predictions (default 10000)")
    parser.add_argument("--noise", choices=["standardized", "physical"], default="standardized",
                        help="standardized: sigma = rel-err times the standardized observable, as in the paper's "
                             "Fig. 5 (default); physical: sigma = rel-err times the observable")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--out", default=None, help="save all samples to this CSV file")
    args = parser.parse_args()

    x = [getattr(args, name) for name, _, _ in X_FEATURES]
    model = load_model()
    scalers = load_scalers()
    _, y = predict_posterior(model, scalers, x, args.rel_err, args.n, args.noise, args.seed)
    y = to_display_units(y)

    print(f"{'Parameter':<44}{'Mean':>12}{'Std':>12}  Unit")
    for j, (_, desc, unit) in enumerate(Y_FEATURES[:-1]):  # last column is fixed in training
        print(f"{desc:<44}{y[:, j].mean():>12.4g}{y[:, j].std():>12.3g}  {unit}")

    if args.out:
        header = ",".join(name for name, _, _ in Y_FEATURES)
        np.savetxt(args.out, y, delimiter=",", header=header, comments="")
        print(f"Saved {len(y)} samples to {args.out} (thicknesses in km)")


if __name__ == "__main__":
    main()
