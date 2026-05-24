"""
STEP 3: Prediction Model Training and Hyperparameter Optimization

This script trains deep learning models for price direction prediction using:
- Neural architectures: GRU, LSTM, CNN-LSTM hybrids, Temporal Convolutional Networks
- Hyperparameter optimization with Mango (Bayesian-style parallel search)
- Custom loss functions for imbalanced data (BCE, VS Loss with weighting)
- Comprehensive evaluation: AUC, accuracy, Sharpe ratio, drawdown, trading returns
- Weights & Biases integration for experiment tracking and visualization
- Early stopping and learning rate scheduling for optimal training
Results identify best model configurations for each asset and feature selection method.
"""

import os
import random
import time

import numpy as np
import torch
import wandb
from mango import Tuner, scheduler
from mango.domain.distribution import loguniform
from scipy.stats import uniform

from helpers.config import SEED, set_global_seed, wandb_login
from helpers.data_dictionary import find_asset_class, gen_dataset_direc
from helpers.hpo_configuration import configuration_space_pred
from helpers.load_conf import load_configuration
from helpers.preds_funcs import (
    get_feature_indexes,
    load_data,
    plot_results,
    train_loop,
    val_loop,
)

os.environ.setdefault("WANDB_MODE", "online")
os.environ.setdefault("WANDB_DISABLE_CODE", "true")
wandb_login()


@scheduler.parallel(n_jobs=4)
def train_val_model(**config):
    run = wandb.init(project=f"{config['dataset']}", config=config, dir="/tmp/my_run_dir")
    try:
        # Reproducible per-trial seed: deterministic w.r.t. the run id but
        # different across trials so initialisation is diversified.
        seed = (SEED + (hash(run.id) & 0xFFFF)) & 0x7FFFFFFF
        set_global_seed(seed)

        device = 'cpu'
        splitted = config['dataset'].split('-')
        symbol = splitted[-2]
        timeframe = splitted[-1]
        asset_class = find_asset_class(symbol, timeframe)
        
        if 'base_model' in config:
            indexes = get_feature_indexes(config['timestamp'], symbol=symbol, timeframe=timeframe, num_features=config['num_features'], method=config['method'], base_model=config['base_model'])
        else:
            indexes = get_feature_indexes(config['timestamp'], symbol=symbol, timeframe=timeframe, num_features=config['num_features'], method=config['method'])
        
        trainloader = load_data(
            config['timestamp'],
            dtype='train',
            indexes=indexes,
            asset_class=asset_class,
            symbol=symbol,
            timeframe=timeframe,
            window_size=config['window_size'],
            batch_size=int(config['batch_size']),
        )
        valloader, val_profits = load_data(
            config['timestamp'],
            dtype='val',
            indexes=indexes,
            asset_class=asset_class,
            symbol=symbol,
            timeframe=timeframe,
            window_size=config['window_size'],
            batch_size=int(config['batch_size']),
            return_profit=True,
        )
        criterion, model, optimizer, scheduler = load_configuration(config)
        model.to(device)
        
        train_losses, train_aucs, train_accs = [], [], []
        val_losses, val_aucs, val_accs = [], [], []
        val_returns, val_returns_costless, val_sharpes = [], [], []
        val_sharpes_nc = []
        val_hold_means, val_hold_stds = [], []
        val_spread_costs, val_psrs, val_dsrs = [], [], []
        val_strategies, val_strategies_nc = [], []
        val_preds_list = []
        p_values = []
        start_time = time.time()
        max_time = 30 * 60
        patience = 20
        best_loss = float('inf')
        stopping = False
        best_val_auc = float('-inf')
        run_id = wandb.run.id
        
        while not stopping:
            try:
                train_losses, train_aucs, train_accs, model = train_loop(
                    device, config, model, optimizer, criterion, trainloader, 
                    train_losses, train_aucs, train_accs, config['weighted_loss'])
            except AssertionError as e:
                run.log({"Accuracy": 0, "error": f"AssertionError in train_loop: {str(e)}"})
                run.finish()
                return 0
            
            try:
                (
                    val_losses,
                    val_aucs,
                    val_accs,
                    val_returns,
                    val_returns_costless,
                    val_sharpes,
                    val_sharpes_nc,
                    val_hold_means,
                    val_hold_stds,
                    val_spread_costs,
                    val_psrs,
                    val_dsrs,
                    val_strategies,
                    val_strategies_nc,
                    val_preds_list,
                    p_values,
                    model,
                    best_val_auc,
                    patience,
                    best_loss,
                    stopping,
                ) = val_loop(
                    device,
                    model,
                    criterion,
                    valloader,
                    val_losses,
                    val_aucs,
                    val_accs,
                    val_returns,
                    val_returns_costless,
                    val_sharpes,
                    val_sharpes_nc,
                    val_hold_means,
                    val_hold_stds,
                    val_spread_costs,
                    val_psrs,
                    val_dsrs,
                    val_strategies,
                    val_strategies_nc,
                    val_preds_list,
                    p_values,
                    best_val_auc,
                    run_id,
                    scheduler,
                    start_time,
                    max_time,
                    patience,
                    best_loss,
                    val_profits,
                    asset_class,
                    timeframe,
                )
                
                # val_profitability(device, model, criterion, valloader, )

                
            except AssertionError as e:
                run.log({"Accuracy": 0, "error": f"AssertionError in val_loop: {str(e)}"})
                run.finish()
                return 0
        
        # Log best results and finish the run
        best_index = val_returns_costless.index(max(val_returns_costless))

        profits = val_strategies[best_index] if val_strategies else None
        profits_nc = val_strategies_nc[best_index] if val_strategies_nc else None
        preds = val_preds_list[best_index] if val_preds_list else []

        image = plot_results(
            train_losses,
            val_losses,
            val_returns_costless,
            val_profits,
            profits,
            profits_nc,
        )
        run.log({
            "Loss": val_losses[best_index],
            "AUC": val_aucs[best_index],
            "Accuracy": val_accs[best_index],
            "AnnualizedReturn": val_returns[best_index],
            "AnnualizedReturnCostless": val_returns_costless[best_index],
            "SharpeRatio": val_sharpes[best_index],
            "SharpeRatioCostless": val_sharpes_nc[best_index],
            "HoldMean": val_hold_means[best_index],
            "HoldStd": val_hold_stds[best_index],
            "SpreadCostPerMin": val_spread_costs[best_index],
            "ProbSharpeRatio": val_psrs[best_index],
            "DeflatedSharpeRatio": val_dsrs[best_index],
            "p-value": p_values[best_index],
            "image": image
        })
        run.summary["preds"] = [int(p) for p in preds]
        run.finish()
        return -max(val_aucs)
    
    # Catch any remaining exceptions so that the tuner continues
    except AssertionError as ae:
        run.log({"Accuracy": 0, "error": f"AssertionError caught: {str(ae)}"})
        run.finish()
        return 0
    except Exception as e:
        run.log({"Accuracy": 0, "error": f"Exception caught: {str(e)}"})
        run.finish()
        return 0
    

def create_hpo(timestamp, project='Hp-unnamed-BTCUSD-5'):
    print(f"Starting HPO for project: {project}")
    conf_dict = dict(num_iteration=0,
                     initial_random=750)
    
    configuration_space_pred["dataset"] = [project]
    configuration_space_pred["timestamp"] = [timestamp]
    tuner = Tuner(param_dict=configuration_space_pred,
                  objective=train_val_model,
                  conf_dict=conf_dict)
    tuner.minimize()
    error_runs = sum(1 for result in tuner.results if result == 0)
    if error_runs > 50:
        print(f"Dataset {project} skipped due to {error_runs} error runs.")
    return error_runs


def full_hpo(timestamp, prefix, name, first_block = None):
    dataset_direc = gen_dataset_direc(name=name)
    for asset_class in dataset_direc:
        for dataset in dataset_direc[asset_class]:
            print(f"Processing dataset: {dataset}")
            if first_block and dataset != first_block:
                continue
            first_block = False
            error_count = create_hpo(timestamp, project=f"{prefix}-{dataset}")
            if error_count > 50:
                print(f"Skipping dataset {dataset} because it had {error_count} error runs.")
                continue
            time.sleep(10)


if __name__ == "__main__":
    full_hpo(1751714414, 'Hp-3', 'custom')