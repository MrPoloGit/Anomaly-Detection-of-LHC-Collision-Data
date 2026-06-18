# Anomaly Detection of LHC Collision Data

Unsupervised anomaly detection on proton-proton collision events from the Large Hadron Collider (LHC), using a PyTorch autoencoder trained on background data. High reconstruction loss flags events that deviate from the Standard Model background, potentially indicating new physics.

## Motivation

The core question is whether any unrecognized signal, possibly indicative of physics beyond the Standard Model, lurks within the LHC dataset. Since such signals are unknown by definition, the approach is fully unsupervised: train an autoencoder on background-only events, then flag events the model reconstructs poorly as anomaly candidates.

## Dataset

**Source:** "Tag N' Train: A Technique to Train Improved Classifiers on Unlabeled Data" (Amram & Mantilla Suarez, 2021)  
Hosted by Prof. Michael Hance (UCSC).

| File | Description | Events |
|------|-------------|--------|
| `events_anomalydetection_v2__out.h5` | Background (QCD dijet) — used for training | 1,100,000 |
| `events_anomalydetection_Z_XY_qqq__out.h5` | Signal (Z -> XY -> qqq) — used for anomaly evaluation | ~100,000 |

**Features used (13 total, `is_signal` column excluded):**

| Feature | Description |
|---------|-------------|
| $M_{jj}$ | Dijet invariant mass |
| $M_{j_1}$, $M_{j_2}$ | Leading/subleading jet mass |
| $j_{1,2}\ \sqrt{\tau^2_1}/\tau^1_1$ | Custom N-subjettiness variant |
| $j_{1,2}\ \tau_{21}$ | 1- vs. 2-prong ratio |
| $j_{1,2}\ \tau_{32}$ | 2- vs. 3-prong ratio |
| $j_{1,2}\ \tau_{43}$ | 3- vs. 4-prong ratio |
| $j_{1,2}\ \text{ntrk}$ | Number of charged tracks |

Data is converted to `float32` (precision loss < 0.025%) and scaled to `[0, 1]` with `MinMaxScaler`, fit on background data only.

## Method

### Autoencoders

Two architectures were explored:

**AutoEncoder1** — single hidden layer  
`13 -> 10 -> 13`, with `LeakyReLU(0.2)` in the encoder and `Sigmoid` output.

**AutoEncoder2** — two hidden layers (used for all final results)  
`13 -> 10 -> 9 -> 10 -> 13`, with `LeakyReLU(0.2)` between layers and `Sigmoid` output.

`Sigmoid` is used as the decoder output activation because the data is scaled to `[0, 1]` by `MinMaxScaler` — matching the activation's natural output range. Using `tanh` (range `[-1, 1]`) would create a range mismatch and degrade reconstruction quality.

### Training

- **Loss:** MSE — penalises large deviations strongly
- **Optimiser:** Adam
- **Epochs:** 50
- **Batch size:** 50 (varied 20–100 in the optimisation section)
- **Learning rate:** 0.0005
- **Split:** 90% train / 10% test from background data

### Anomaly Detection

After training, the autoencoder is run on the signal dataset. The per-event reconstruction error (mean MSE across features) is computed. Events whose error exceeds `mean + 5 x std` are flagged as anomaly candidates.

Two visualisations are produced for each evaluation:
- **1D loss histogram** — shows the bulk distribution of reconstruction errors and where the threshold cuts
- **Error vs. event index scatter** — highlights flagged events against the threshold line

## Results

The bulk of background-like events cluster near zero reconstruction loss, with a clear tail of high-loss outliers corresponding to signal-like events. The 1D histogram makes the bimodal structure (bulk background + anomaly tail) visually apparent.

Batch size comparison (Section 7) shows that batch sizes of 20, 40, 80, and 100 yield the closest train/test losses, with batch size 80 producing the fewest apparent false positives (~38 flagged events vs. ~66 for batch sizes 50 and 60).

## Requirements

```
torch
torchvision
numpy
h5py
matplotlib
scikit-learn
pandas
```

Install with:
```bash
pip install torch torchvision numpy h5py matplotlib scikit-learn pandas
```

## Running the Notebook

1. Open `Project.ipynb` in Jupyter.
2. Run **Section 2 -> Downloading the data** to fetch the `.h5` files (≈ 1.4 GB total), or place pre-downloaded files in the project root.
3. Run all cells in order. Training Section 5 takes ~10–30 minutes on CPU depending on hardware.
4. The optimisation sweep in Section 7 trains 9 models sequentially; interrupt and reload saved `.pth` files if needed.

## References

- Amram, O. & Mantilla Suarez, C. "Tag N' Train." arXiv:2002.12376 (2021)
- Kasieczka, G. et al. "The LHC Olympics 2020." arXiv:2101.08320 (2021)
- Kasieczka, G. et al. "Official Datasets for LHC Olympics 2020." Zenodo, 2021
- Hance, M. Dataset hosting — mhance.scipp.ucsc.edu/152/
