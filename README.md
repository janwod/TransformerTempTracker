# ETTh2 Transformer Temperature Tracker

Forecasting the oil temperature of a power transformer 24 hours ahead from the previous 96 hours of load and temperature readings. The project compares baselines, feed-forward, convolutional, recurrent and attention-based models under one shared data pipeline and training recipe, then deploys the final model on an NVIDIA Jetson Orin Nano.

Course project for AISE 4010, Deep Learning for Time Series, Western University. Group 07: Jan Wodnicki, Jacob Isho and James Gilbank.

## Motivation

Oil temperature is one of the clearest indicators of how hard a power transformer is working. Sustained heat speeds up insulation ageing and shortens equipment life, so a dependable 24-hour forecast gives operators time to shift load, adjust cooling or schedule maintenance. The goal is a model accurate enough to inform that decision and small enough to run on site without a cloud connection.

## Results

All errors are in degrees Celsius on the 3,461 held-out test windows. Hyperparameters were chosen on validation error only. Gain is the test MAE improvement over the seasonal naive forecast, which repeats the value from 24 hours earlier.

| Model | Parameters | Val MAE | Test MAE | Gain vs seasonal naive |
|---|---:|---:|---:|---:|
| Seasonal naive (24 h) | 0 | 2.815 | 3.538 | 0.0% |
| MLP (tuned) | 44,632 | 2.332 | 2.898 | 18.1% |
| CNN | 111,384 | 2.417 | 2.968 | 16.1% |
| GRU | 15,576 | 2.311 | 2.825 | 20.2% |
| Vanilla RNN (grid + Bayesian optimisation) | 20,504 | 2.303 | 2.770 | 21.7% |
| Transformer (grid + Bayesian optimisation) | 84,056 | 2.305 | 2.830 | 20.0% |

Findings worth knowing before reading the notebook:

- Every learned model lands within about 0.2 °C of the others. Differences between them are a few hundredths of a degree from single-seed runs and should not be read as a ranking.
- Past roughly 15 hours ahead, all models fall back to seasonal naive accuracy.
- Tuning lowered validation error in every stage but barely changed test error for the MLP.
- Monte Carlo dropout uncertainty bands cover only about half of the actual values, so the models are overconfident. Uncertainty tracks architecture more than it tracks accuracy.
- The Transformer is the locked final model used for deployment. A small tuned RNN does at least as well on this data.

## Data

`ETTh2.csv` is the ETTh2 subset of the Electricity Transformer Dataset released with the Informer model (Zhou et al., AAAI 2021). It holds 17,420 hourly readings from one transformer between July 2016 and June 2018.

| Column | Meaning |
|---|---|
| `date` | Hourly timestamp |
| `HUFL`, `HULL` | High voltage useful and useless load |
| `MUFL`, `MULL` | Middle voltage useful and useless load |
| `LUFL`, `LULL` | Low voltage useful and useless load |
| `OT` | Oil temperature, the prediction target |

Preprocessing, all done in the notebook:

- **Cleaning.** An audit found 364 repeated rows (every 31st day of a 31-day month and two outages in 2017) and 11 single-hour dropouts or spikes. These were set to missing and filled by linear interpolation, changing 2.1% of values. Long sensor faults were left untouched.
- **Split.** Chronological 60/20/20 with no shuffling: 10,452 training rows, 3,484 validation rows and 3,484 test rows.
- **Scaling.** Per-channel z-score using training statistics only.
- **Windows.** 96 hours of all seven channels in, the next 24 hours of OT out, giving 10,333 training, 3,461 validation and 3,461 test windows. Assertions in the notebook check that no target leaks across splits.
- **Delta prediction.** Each network predicts the change from the last observed OT value and adds it back, so it does not have to learn the absolute temperature level, which differs between splits.

## Method

Every model uses the same recipe so that differences come from the architecture: MSE loss, Adam at a learning rate of 1e-3, batch size 64, early stopping on validation loss with a patience of 10 and best weights restored, a fixed seed and deterministic ops. Errors are reported as MAE and RMSE in °C.

**Stage 1: baselines and classical networks.** Seasonal naive and train-mean baselines, a multi-layer perceptron, and a causal 1-D CNN. The MLP is tuned with an 18-run grid over hidden layers, dropout and learning rate.

**Stage 2: advanced models.** Vanilla RNN, bidirectional RNN, LSTM, GRU and a temporal convolutional network with dilations 1 to 16 and a receptive field of 125 hours. The vanilla RNN is tuned with a grid search followed by Bayesian optimisation using a Gaussian process surrogate and expected improvement.

**Stage 3: Transformer.** A patch-based encoder that splits the window into 24-hour tokens, with sinusoidal positional encoding, pre-LayerNorm blocks, four attention heads and two layers. Tuned with the same grid and Bayesian optimisation procedure. Final configuration: `d_model` 64, 4 heads, 2 layers, feed-forward width 128, dropout 0.31, learning rate 2.4e-4.

**Uncertainty.** Epistemic uncertainty is estimated with Monte Carlo dropout, 50 stochastic forward passes per window.

**Deployment.** The final models are exported to a single `.npz` file and run with a NumPy-only forecaster on a Jetson Orin Nano. See the next section.

## Jetson deployment

`jetson/jetson_forecast.py` reimplements the dense, attention, normalisation and recurrent layers in NumPy, so the board needs no TensorFlow. It loads `project_models.npz`, checks each model against the stored Keras outputs, scores the test windows, times single-window forecasts and prints the next 24-hour forecast.

Measured on the board (Jetson Orin Nano, 6 CPU cores, Python 3.12, NumPy 1.26):

| Model | Max difference vs Keras | Test MAE | Time per forecast |
|---|---:|---:|---:|
| MLP | 6.9e-06 °C | 2.879 °C | 0.098 ms |
| Transformer (grid + BO) | 1.2e-05 °C | 2.861 °C | 1.17 ms |

Peak RAM was 49 MB. Input power rose from about 4.5 W idle to about 5.7 W while forecasting, with one CPU core busy and the GPU idle. At one forecast per hour, the Transformer's speed is far more than sufficient.

The board runs were made with models trained before the final data cleaning, so the MLP shown there is the earlier 95,960-parameter network and the MAE values differ slightly from the final table. The Transformer architecture is unchanged. Raw outputs, the tegrastats log and screenshots are in `jetson/`.

To repeat the run on a board:

```bash
scp project_models.npz jetson_forecast.py <user>@<board-ip>:project_group07/
ssh <user>@<board-ip>
cd project_group07
python3 jetson_forecast.py 300      # 300 timed forecasts per model
sudo tegrastats                     # in a second terminal, to watch CPU, GPU and power
```

## Setup

Python 3.12 is recommended. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook AISE4010_Project_Group07.ipynb
```

Dependencies are pinned in `requirements.txt`: NumPy, pandas, Matplotlib, TensorFlow with Keras 3, and Jupyter. The Jetson script needs NumPy only.

Run the notebook from top to bottom. The cells assume the working directory contains `ETTh2.csv`. A full run retrains every model, and the three tuning searches alone took about 134 minutes of training time on the authors' machine (6 minutes for the MLP, 45 for the RNN and 83 for the Transformer). The notebook writes `project_models.npz` and `jetson_forecast.py` to the repository root on each run, and both are listed in `.gitignore`. The copies that were run on the board are kept in `jetson/`.

## Repository layout

```
.
├── AISE4010_Project_Group07.ipynb   Full pipeline: data, all three stages, tuning, uncertainty, deployment
├── ETTh2.csv                        Dataset
├── requirements.txt                 Pinned dependencies
├── jetson/
│   ├── jetson_forecast.py           NumPy-only inference script
│   ├── project_models.npz           Exported weights and test data for the board
│   ├── jetson_run.txt               Terminal log of the board runs
│   ├── tegrastats_log.txt           CPU, GPU, RAM and power readings
│   └── screenshots/                 Board screenshots
└── LICENSE
```

## Limitations

- Results come from a single transformer and single training runs per configuration, so small differences between models are not statistically supported.
- An average error near 2.8 °C may not be precise enough to drive alarm thresholds on its own. Peak behaviour was not evaluated separately.
- Edge inference is CPU-only NumPy. Power figures are coarse whole-board readings, not per-forecast energy.
- The data cleaning uses values from both sides of a gap, which is only possible offline.

## Reference

H. Zhou et al., "Informer: Beyond efficient transformer for long sequence time-series forecasting," in Proc. AAAI Conf. Artif. Intell., vol. 35, no. 12, 2021, pp. 11106-11115.

## License

MIT. See `LICENSE`.
