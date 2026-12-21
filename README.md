# GIML: Ganymede's interior from Juice observables

Code and trained model for

> Macrì, G. & Casotto, S. (2025). *Enforcing multiple constraints on the interior structure of Ganymede: A machine learning approach.* Astronomy & Astrophysics, 699, A261. [doi:10.1051/0004-6361/202554481](https://doi.org/10.1051/0004-6361/202554481)

A neural network predicts the interior structure of Ganymede (thickness and density of five layers, ocean conductivity and shell viscosity) from eight quantities that ESA's Juice mission will measure.

**[Try it in the browser](https://giuliomacri.github.io/GIML/)**: the page runs the trained network on your computer, with nothing to install.

## How it works

<p align="center">
  <img src="images/giml_pipeline.svg" width="100%" alt="Pipeline: 10^7 random interior models, their 8 observables, a neural network trained on them, and 10^4 predictions with dropout and noisy observables giving a distribution of interiors">
</p>

### 1. Interior models

<p align="center">
  <img src="images/gim_interior.png" width="340" alt="Cutaway of Ganymede showing the icy shell, ocean, high-pressure ice, mantle and core">
  <br>
  <em>The five layers of the interior models (Fig. 1 of the paper).</em>
</p>

Each model has five spherical layers of uniform density. Thicknesses, densities, shell viscosity and ocean conductivity are drawn at random in these ranges (Table 2 of the paper), with Ganymede's radius R = 2631.2 km:

| Layer | Thickness | Density (kg/m³) | Other |
|---|---|---|---|
| Icy shell | 1 km to 0.1 R | 800 to 1200 | viscosity 10¹³ to 10¹⁶ Pa s, Andrade rheology |
| Ocean | 0 to 0.1 R | shell density to 1200 | conductivity 0.1 to 5 S/m |
| High-pressure ice | 0 to 0.3 R | ocean density to 1400 | viscosity 10¹³ Pa s, Andrade rheology |
| Silicate mantle | the rest of the radius | set by the total mass, 2500 to 5000 | Andrade rheology |
| Liquid iron core | 0.1 to 0.5 R | 5000 to 8000 | |

The mantle density is the one that gives Ganymede's total mass, 1.482 × 10²³ kg.

### 2. Observables

For every model, the code computes the eight observables that the network uses as inputs:

| Symbol | Observable | How it is computed |
|---|---|---|
| C/MR² | Normalized polar moment of inertia | Sum over the five layers |
| Re(h₂), φ<sub>h2</sub> | Radial tidal Love number and its phase lag | [PyALMA3](https://pypi.org/project/PyALMA3/), at Ganymede's orbital period (7.155 days) |
| Re(k₂), φ<sub>k2</sub> | Gravitational tidal Love number and its phase lag | PyALMA3 |
| A, φ<sub>A</sub> | Amplitude and phase lag of the magnetic field induced in the ocean | Uniformly conducting ocean at Jupiter's synodic period (9.93 h), as in Vance et al. (2021) |
| L<sub>s</sub> | Libration amplitude of the icy shell at the equator (m) | Baland & Van Hoolst (2010) |

Models with h₂ < 1, k₂ < 0.2 or L<sub>s</sub> > 4.6 km are removed, which leaves 9,574,169 models. Their observables and interior parameters are distributed as follows:

<p align="center">
  <img src="images/gim_input_dist.png" width="100%" alt="Histograms of the eight observables in the training set">
  <img src="images/gim_output_dist.png" width="100%" alt="Histograms of the interior parameters in the training set">
  <br>
  <em>Observables (top, logarithmic counts) and interior parameters (bottom) of the training set (Fig. A.1 of the paper).</em>
</p>

### 3. Network

A fully connected network maps the 8 observables to the 13 interior parameters: 4 hidden layers of 128 ReLU neurons, each followed by a dropout layer with rate 0.02. Inputs and outputs are standardized to zero mean and unit variance. The network is trained with mean squared error loss and the AdamW optimizer, on 80% of the models, and validated on the other 20%.

<p align="center">
  <img src="images/gim_network.png" width="480" alt="Network schematic: eight observables in, four hidden layers, interior parameters out">
  <br>
  <em>The network. A cross marks a node switched off by dropout (Fig. 2 of the paper).</em>
</p>

<p align="center">
  <img src="images/gim_actual_vs_pred.png" width="100%" alt="Predicted versus actual interior parameters for the validation set">
  <br>
  <em>Predicted versus actual interior parameters for the validation set; the green line is a perfect prediction (Fig. 3 of the paper).</em>
</p>

On the validation set, a single prediction has these mean absolute errors:

| Layer | Thickness | Density | Other |
|---|---|---|---|
| Icy shell | 2.8 km | 11.5 kg/m³ | viscosity 0.05 log₁₀ Pa s |
| Ocean | 9.5 km | 6.0 kg/m³ | conductivity 0.1 S/m |
| High-pressure ice | 39.8 km | 18.8 kg/m³ | |

The mantle and core are poorly constrained: the observables are barely sensitive to them, and the predicted core density stays close to the training average, about 6500 kg/m³.

### 4. Uncertainties

The dropout layers stay active during prediction, so each run of the network gives a slightly different answer (Monte Carlo dropout, Gal & Ghahramani 2016). Before each run, Gaussian noise is added to the standardized observables, with a standard deviation of 1% of each standardized value. Repeating this 10⁴ times gives a distribution of interior structures compatible with the observables (Fig. 5 of the paper):

<p align="center">
  <img src="images/gim_posterior_dist.png" width="100%" alt="Distribution of the predicted interior parameters for the observables x* of Fig. 5 in the paper">
  <br>
  <em>Predicted distributions for one set of observables; dashed lines are the true values (Fig. 5 of the paper).</em>
</p>

## Repository

| File | Content |
|---|---|
| `giml_dataset_mod.py` | Physical models, sampling of the interior models, dataset filter, training and plotting functions |
| `giml_dataset_run.py` | Generates the synthetic dataset |
| `giml_train.ipynb` | Trains the network and produces the analysis and figures of the paper |
| `misc.py` | Small helpers |
| `model/trained_model_v3_2dp_Andrade_new.keras` | The trained network used in the paper |
| `model/scalers.json` | Mean and standard deviation of the training set, needed to use the network |
| `giml_predict.py` | Predictions with uncertainties from the command line or from Python |
| `compute_scalers.py` | Computes `model/scalers.json` from the dataset |
| `export_web_model.py` | Exports the network to `docs/model.json` for the browser page |
| `docs/` | The browser page, published with GitHub Pages |

The dataset itself (about 4 GB) is not in the repository. `giml_dataset_run.py` regenerates it.

## Usage

Install the dependencies (Python 3.11):

```
pip install -r requirements.txt
```

Predict the interior for a set of observables, here the observables x* of Fig. 5 in the paper, which reproduces its distributions:

```
python giml_predict.py --C 0.34112 --h2 1.51325 --k2 0.5504 --phi_h2 0.26875 --phi_k2 0.32914 \
                       --A 0.94925 --phi_A 3.34834 --Ls 230.843 --rel-err 0.01 --n 10000
```

The phase lags are in degrees and L<sub>s</sub> in metres. `--out samples.csv` saves every prediction. `--noise physical` adds noise as a fraction of each observable's own value instead.

From Python:

```python
import giml_predict as gp

model, scalers = gp.load_model(), gp.load_scalers()
x = [0.34112, 1.51325, 0.5504, 0.26875, 0.32914, 0.94925, 3.34834, 230.843]  # C, h2, k2, phi_h2, phi_k2, A, phi_A, Ls
_, y = gp.predict_posterior(model, scalers, x, rel_err=0.01, n_samples=10000)
y = gp.to_display_units(y)  # thicknesses in km
```

To rebuild everything from scratch: generate the dataset with `giml_dataset_run.py` (set `num_samples`), train the network with `giml_train.ipynb`, then run `compute_scalers.py` and `export_web_model.py`.

To open the browser page locally, serve the `docs` folder, for example with `python -m http.server -d docs`, and open http://localhost:8000.

## Citation

```bibtex
@article{Macri2025,
  author  = {Macr{\`\i}, Giulio and Casotto, Stefano},
  title   = {Enforcing multiple constraints on the interior structure of {Ganymede}: A machine learning approach},
  journal = {Astronomy \& Astrophysics},
  volume  = {699},
  pages   = {A261},
  year    = {2025},
  doi     = {10.1051/0004-6361/202554481}
}
```
