# Algorithmic Trading Pipeline — ML-Based Price Direction Prediction

> **Project timeline:** April 2023 – October 2024 (research & development).
> Open-sourced and cleaned up for public release in 2026.

## Overview

This project builds an end-to-end automated trading pipeline that predicts short-term price direction (up/down) for financial assets at mid-frequency (e.g., 1-hour timeframes). The predictions are fed into trading strategies and evaluated on real spread-adjusted returns. The project consists of three phases: **Research**, **Pipeline Creation**, and **Conclusion**.

---

## Phase 1 — Research

### Literature Review (`papers_read/`)

Over 100 research papers were studied and organised by topic. The key areas covered are:

**Deep Learning Architectures for Time Series**
- Recurrent networks: empirical evaluation of GRU and LSTM variants; LSTM ensembles for high-frequency stock markets
- Convolutional networks: CNN-LSTM hybrids for gold and cryptocurrency forecasting; TCN (Temporal Convolutional Networks) as an empirical alternative to recurrent models
- Transformers: *Attention Is All You Need*; critical evaluation of whether Transformers are suitable for time series forecasting
- Residual/dense architectures: ResNet, DenseNet, Wide ResNets — read for structural inspiration

**Feature Selection**
- Comprehensive surveys on filter, embedded, and wrapper methods across all fields
- Nature-inspired metaheuristics for feature selection: PSO, Genetic Algorithms, Simulated Annealing (decade-long survey, 2009–2019)
- Combining multiple feature selection strategies (union, intersection, multi-intersection approaches for stock prediction)
- Dimensionality reduction: a broad comparative review of selection vs. extraction techniques
- Time series feature libraries: tsfresh and TSFEL for automated feature extraction

**Ensemble Learning**
- Multiple surveys on ensemble methods and their decision-making properties
- Classifier ensembles in changing (non-stationary) environments
- Analysis of when combining forecasts helps vs. when selecting the best single model is better

**Loss Functions and Imbalanced Learning**
- AUC maximisation as a training objective: compositional deep AUC maximisation; large-scale robust AUC maximisation on medical images
- VS Loss for label-imbalanced and group-sensitive classification
- Focal loss and unified focal loss (generalising Dice and cross-entropy for class imbalance)
- Training with noisy labels: robustness of deep learning; normalised loss functions; early stopping as implicit regularisation

**Training Techniques**
- Normalisation: Batch Normalisation, Recurrent Batch Normalisation, Layer Normalisation, Weight Normalisation
- Regularisation: Dropout; dropout vs. batch normalisation empirical comparison
- Early stopping strategies (with and without a validation set)
- Learning rate schedules: cyclical LR, cosine annealing with warm restarts (SGDR), super-convergence, learning rate decay analysis, disciplined hyperparameter approach
- Optimisers: Adam convergence properties, AdamW (decoupled weight decay), Adafactor, symbolic discovery of optimisation algorithms, empirical comparisons of optimisers

**Time Series Forecasting (General)**
- Deep learning surveys (Lim & Zohren 2021; tutorial and literature surveys)
- Forecasting competition retrospectives: M3, M5, 25 years of time series forecasting
- DeepAR: probabilistic autoregressive forecasting
- Validation frameworks for time series deep learning models
- AutoML for time series; online/adaptive learning

**Financial Applications**
- Systematic literature review: deep learning for financial time series (2005–2019)
- Stock market prediction surveys and case studies
- Cryptocurrency ensemble forecasting
- Deep reinforcement learning for portfolio management and automated trading (Q-learning, multi-agent DRL, portfolio allocation)

### Design Option Trees (`docs/`)

After the literature review, Design Option Trees (DOTs) were created to formalise key architectural decisions before implementation:

- **`docs/main_model_dot.pdf`** — Main model architecture DOT: choice of recurrent vs. convolutional vs. hybrid network
- **`docs/basic_prediction_models.pdf`** — DOT for base/meta model selection (gradient boosting vs. neural network)
- **`docs/feature_selection_methods.pdf`** — DOT for feature selection strategy: filter vs. embedded vs. wrapper
- **`docs/mathematical_relations.pdf`** — Mathematical derivations for custom indicators and profitability thresholds

### Feature Frequency Analysis (`docs/`)

To answer the question *"which technical indicators most consistently carry predictive signal?"*, feature selection was run across all methods and assets, and the occurrence frequency of each feature was counted.

- **`docs/all_features_generally_ranked.png`** — Aggregate ranking of all features across all assets and timeframes
- **`docs/wrapper+embedded_5minute_features_ranked.png`** — Rankings for wrapper and embedded methods at the 5-minute timeframe
- **`docs/wrapper+embedded_15minutes_features_ranked.png`** — Rankings at the 15-minute timeframe
- **`docs/wrapper+embedded_30minute_features_ranked.png`** — Rankings at the 30-minute timeframe

---

## Phase 2 — Pipeline Creation

The pipeline is orchestrated by `main.py` and divided into 6 steps.

### Step 0 — Data Acquisition & Feature Engineering (`main_steps/step0_data_acq.py`)

- Loads historical OHLCV data from **MetaTrader 5** or local CSV files for multiple assets and timeframes.
- Computes **100+ technical indicators**: standard indicators via the `ta` library (RSI, MACD, Bollinger Bands, ATR, etc.) plus custom advanced indicators (`helpers/technical_indicators.py`):
  - Adaptive moving averages: HMA (Hull), DEMA, TEMA, TRIMA, T3 (Tillson)
  - MESA Adaptive Moving Average (MAMA/FAMA)
  - Hilbert Transform-based trend and momentum indicators
  - Time-based cyclical features
- Creates binary labels for price direction, applies `StandardScaler` normalisation, and saves train/validation/test splits as NumPy arrays.

### Step 1 — Asset Selection (`main_steps/step1_asse_sel.py`)

To identify where **market inefficiency is highest** for mid-frequency trading, a custom profitability threshold formula was derived. For each asset and timeframe, it computes the minimum directional accuracy needed to break even after spread and commission costs:

$$\text{required\_accuracy} = \frac{|\text{spread}|}{|\Delta\text{price}| + |\text{spread}|}$$

This was applied across multiple asset classes (forex, indices, commodities, crypto). The assets with the lowest required accuracy — i.e., the most inefficient — were **BTCUSD** and **ETHUSD**, each requiring roughly **54% accuracy** to be profitable. These became the primary modelling targets.

### Step 2 — Feature Selection (`main_steps/step2_feat_sel.py`)

Three families of methods are applied for each asset at $K \in \{5, 10, 15\}$ features:

| Family | Methods |
|---|---|
| **Filter** | Pearson Correlation, ANOVA F-test, Mutual Information, mRMR |
| **Embedded** | LightGBM, XGBoost, Random Forest, MLP feature importances |
| **Wrapper** | Genetic Algorithm, Particle Swarm Optimisation, Simulated Annealing, Recursive Feature Elimination (RFE) |

Results are saved as JSON mappings from asset → method → top-K feature indices, enabling systematic comparison in downstream steps.

### Step 3 — Prediction Model Training (`main_steps/step3_pred_mod.py`)

Deep learning models are trained with **Bayesian-style hyperparameter optimisation** using the [Mango](https://github.com/ARM-software/mango) library (4 parallel jobs). Experiments are tracked with **Weights & Biases**.

**Architectures** (`helpers/architectures.py`):
- GRU (with optional LayerNorm)
- LSTM (with optional LayerNorm)
- CNN-1D-LSTM hybrid
- Temporal Convolutional Network (TCN) with weight normalisation

**Hyperparameter search space** (`helpers/hpo_configuration.py`):

| Parameter | Options |
|---|---|
| Architecture | GRU, LSTM, CNN_1D_LSTM, TCN |
| Feature selection method | Pearson, ANOVA, LightGBM, MLP |
| Number of features K | 5, 10, 15 |
| Window size | 2, 4, 6, 9, 16 |
| Recurrent/dense depth | 1, 2, 3 |
| Units | 8, 16, 32, 64, 128 |
| Loss function | BCE, VS Loss |
| LR scheduler | CosineAnnealing, ReduceOnPlateau |
| Dropout | Uniform(0.0, 0.5) |
| Learning rate | Log-uniform |

**Evaluation metrics**: AUC, accuracy, Sharpe ratio, maximum drawdown, spread-adjusted trading returns.

### Step 4 — Ensemble Evaluation (`main_steps/step4_ense_eva.py`)

The top-5 models per asset (ranked by validation accuracy via the W&B API) are combined into an ensemble. Ensemble predictions are evaluated on the held-out test set with full trading simulation, including spread deduction and position tracking.

Additional ensemble-quality signals are computed: running accuracy windows, signal change probability, and confidence calibration (average confidence on correct vs. incorrect predictions).

### Step 5 — Meta-Model (`main_steps/step5_meta_mod.py`)

A meta-model is trained on top of the ensemble outputs combined with market-regime features:

- RSI, ATR, Bollinger Band width
- Rolling ensemble accuracy and profit (SMA windows of 5, 20, 100 bars)
- Price change, spread change, volume change

Meta-model candidates: **LightGBM**, **XGBoost**, **CatBoost**, tuned via Mango HPO. The meta-model learns *when* to act on the ensemble signal and when to stay out of the market.

---

## Phase 3 — Conclusion

Analysis via the analytics dashboard (`analytics_dashboard.py`) revealed two key findings:

1. **Spread costs dominate**: across virtually all strategies, the bid-ask spread erodes enough profit that net returns are negative or flat, despite the models achieving their raw accuracy targets.

2. **Misaligned optimisation objective**: models were trained to maximise directional accuracy and AUC — classification metrics — rather than trading-relevant objectives like Sharpe Ratio, Calmar Ratio, or Maximum Drawdown. Strong classification performance did not translate to strong risk-adjusted returns.

**Recommended future directions:**
- Directly optimise a differentiable trading objective (e.g., Sharpe loss) during training
- Target instruments with tighter spreads or use limit orders to reduce entry cost
- Incorporate regime detection so the model abstains in unfavourable market conditions
- Explore reinforcement learning formulations where the reward is the actual P&L

---

## Repository Structure

```
main.py                     # Orchestration script
analytics_dashboard.py      # Interactive strategy dashboard
requirements.txt
helpers/
    architectures.py        # GRU, LSTM, CNN-LSTM, TCN model definitions
    data_dictionary.py      # Asset/dataset registry
    evaluation.py           # Trading simulation and performance metrics
    fs_methods.py           # Feature selection algorithm implementations
    hpo_configuration.py    # Mango hyperparameter search spaces
    load_conf.py            # Model/optimizer/scheduler factory
    losses_optimizers.py    # Custom loss functions (VS Loss, Focal, etc.)
    preds_funcs.py          # Data loading, training/validation loops
    technical_indicators.py # Custom technical indicators (HMA, DEMA, MAMA, …)
main_steps/
    step0_data_acq.py       # Data acquisition and feature engineering
    step1_asse_sel.py       # Asset selection and profitability analysis
    step2_feat_sel.py       # Feature selection (filter/embedded/wrapper)
    step3_pred_mod.py       # Deep learning HPO and training
    step4_ense_eva.py       # Ensemble construction and evaluation
    step5_meta_mod.py       # Meta-model training and evaluation
docs/
    main_model_dot.pdf              # Model architecture Design Option Tree
    basic_prediction_models.pdf     # Base/meta model DOT
    feature_selection_methods.pdf   # Feature selection DOT
    mathematical_relations.pdf      # Mathematical derivations
    all_features_generally_ranked.png
    wrapper+embedded_*_features_ranked.png
papers_read/                # ~100 reference papers (PDFs)
```

---

## Quickstart

```bash
# 1) Create an isolated environment
python -m venv .venv && source .venv/bin/activate

# 2) Install dependencies
pip install -r requirements.txt

# 3) Configure environment variables (W&B key, paths, seed)
cp .env.example .env
$EDITOR .env    # fill in WANDB_API_KEY, etc.

# 4) Run the full pipeline (any subset of steps via --steps)
python main.py --steps 0 1 2 3 4 5 --dataset custom

# Examples
python main.py --steps 3 --timestamp 1700000000 --dataset custom
python main.py --steps 4 5 --dataset final
streamlit run analytics_dashboard.py        # interactive strategy dashboard
```

## Configuration

All paths and global settings live in [`helpers/config.py`](helpers/config.py).
Override anything via environment variables:

| Variable          | Purpose                                                | Default     |
|-------------------|--------------------------------------------------------|-------------|
| `WANDB_API_KEY`   | Weights & Biases authentication                        | *(required for Steps 3-5)* |
| `WANDB_ENTITY`    | W&B entity (team / username)                           | *unset*     |
| `PTP_DATA_DIR`    | Root data directory (overrides `<repo>/data/`)         | `./data`    |
| `PTP_SEED`        | Global RNG seed                                        | `42`        |
| `PTP_BROKER`      | Default broker label used by paths and step defaults   | `tickmill`  |

The expected on-disk data layout is:

```
$PTP_DATA_DIR/
├── broker_data/<broker>/      # raw OHLCV / spread CSVs (Step 0 input)
├── processed_data/<broker>/   # post feature-engineering arrays (Step 0 output)
├── analysis/<broker>/         # asset-profitability plots (Step 1)
└── models/                    # best PyTorch checkpoints (Step 3)
```

Asset universes for each run are configured in JSON under
[`asset_configs/`](asset_configs/) — see `assets_example.json` for the schema
and `assets_custom.json` / `assets_final.json` for the universes used in the
research.

## Reproducibility

- A single `PTP_SEED` controls the Python / NumPy / PyTorch RNGs through
  `helpers.config.set_global_seed`.
- Per-trial seeds in the Mango HPO sweep are derived deterministically from
  the seed and the W&B run id, so different trials get different inits but
  the same trial is replayable.
- All path-handling goes through `helpers.config` — no Windows-only drive
  letters anywhere in the codebase.

## Repository layout (extra files)

```
.env.example         # template for environment variables
LICENSE              # MIT
BIBLIOGRAPHY.md      # categorised list of all ~100 reference papers
asset_configs/       # JSON asset universes consumed by gen_dataset_direc
docs/RESEARCH_NOTES.md  # raw research notes that produced this codebase
```

## License

MIT — see [LICENSE](LICENSE).
