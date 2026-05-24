"""
Hyperparameter optimization configuration spaces.

This module defines search spaces for hyperparameter tuning using the Mango library.
Includes configurations for:
- Basic models: LightGBM, XGBoost, CatBoost with ensemble picking
- Deep learning models: GRU, LSTM, CNN-LSTM, TCN with various architectural parameters
Distributions include uniform and log-uniform for efficient hyperparameter sampling.
"""

from mango.domain.distribution import loguniform
from scipy.stats import uniform

configuration_space_basic = {
'architecture': ['LightGBM', 'XGBoost', 'CatBoost'],
'ensemble_picking': ['AUC', 'Accuracy'],
'loss_function': ['BCE'], #, 'Exp', 'Focal', 'Hinge'],
'weighting': [True, False],
"learning_rate": loguniform(-2, 1.5),
"depth": [1, 3, 6, 9, 12],
"nr_leaves": [20, 31, 50, 75, 100],
"iterations": [100, 300, 500, 700, 1000],
"min_child_weight": [1, 3, 5, 7, 10],
}

configuration_space_pred = {
    'weighted_loss': [True, False],
    'method': ['pc_', 'anova_', 'lightgbm_', 'mlp_'],
    'num_features': [5, 10, 15],
    'window_size': [2, 4, 6, 9, 16],
    'architecture': ['GRU', 'LSTM', 'CNN_1D_LSTM', 'TCN'],
    'rec_den_depth': [1, 2, 3],
    'rec_den_units': [8,16,32,64,128],
    'conv_depth': [1, 2],
    'conv_units': [8, 16, 32, 64, 128, 256],
    'kernel_size_1d': [1, 2, 3],
    'dropout': uniform(0.0, 0.5),
    'batch_size': [64,128,256,512],
    'loss_name': ['BCE', 'VS'],
    'clip_value': loguniform(-1, 2),
    'weight_decay': loguniform(-6, 3),
    'learning_rate': loguniform(-4.5, 2),
    'scheduler_name': ['CosineAnnealing', 'ReduceOnPlateau'],
    't_max': loguniform(0.699, 1.301),
    'factor': uniform(0.05, 0.6)
}