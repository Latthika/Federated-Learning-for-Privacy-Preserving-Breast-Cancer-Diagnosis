# Federated learning for breast cancer diagnosis

Can several hospitals build a useful model without sharing patient data? We tested this on simulated hospitals with a public dataset.

Graduate course project (ELEC 509), Rice University, fall 2025. Patience Chimboza, Latthika Selvamurugan and Abhirami Kathirvel.

> Corrected on 30 December 2026. The earlier README described FedAvg, FedProx and differential privacy. The main experiments did not implement them in the standard way. See "What the main experiments did".

## Data

Breast Cancer Wisconsin (Diagnostic): 569 patients, 30 measurements each, 114 held out for testing. We split the training data across 10 simulated hospitals of different sizes.

## Results

Average accuracy on the test set, over 50 runs:

| Model | All data in one place | Kept separate |
| --- | --- | --- |
| Multilayer perceptron | 98.0% | **95.2%** |
| 1D CNN | 97.0% | 92.0% |

## What the main experiments did

- Each simulated hospital trained its own model once. We then averaged the **predictions**. There were no repeated rounds and no averaging of model weights, so this is not standard FedAvg.
- The runs labeled "FedProx" do not include its proximal term.
- The runs labeled "differential privacy" add random noise to the averaged predictions. There is no gradient clipping and no privacy budget, so they give **no formal privacy guarantee**.
- The scaler was fitted on all the data before the split, so the test scores may be slightly high.

`FL_.ipynb` has a small prototype with three simulated hospitals that does average weights over repeated rounds and does use a proximal term. FedAvg and FedProx both reached 93.9% after 20 rounds, in single runs.

## Files

- `MLP.ipynb`, `CNN.ipynb`, `Random_Forest.ipynb`, `TABNET.ipynb`: main experiments
- `FL_.ipynb`: small prototype with repeated rounds
