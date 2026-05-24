"""
Prediction model utilities and training functions.

This module provides core functionality for neural network training including:
- Feature index retrieval from feature selection results
- Data loading with windowing and batch creation
- Training and validation loops with metric tracking
- Model evaluation with AUC, accuracy, and trading performance
- Visualization of predictions and trading results
- Integration with Weights & Biases for experiment tracking
"""

import io
import json
import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wandb
from matplotlib.gridspec import GridSpec
from PIL import Image
from scipy.stats import kurtosis, norm, skew
from sklearn.metrics import accuracy_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

from helpers.config import DEFAULT_BROKER, processed_dir

plt.switch_backend('Agg')


def get_feature_indexes(timestamp, symbol, timeframe, num_features, method, base_model=None, broker=DEFAULT_BROKER):

    file_path = processed_dir(broker) / f'fs_results_{timestamp}.json'

    with open(file_path, 'r') as json_file:
        results = json.load(json_file)

    i_methods = ['pc_', 'anova_', 'mi_', 'mrmr_']
    e_methods = ['mlp_', 'lightgbm_', 'xgboost_', 'rf_']
    w_methods = ['ga_', 'pso_', 'sa_', 'rfe_']
    base_models = ['LGBM', 'XGB', 'RF', 'SVM']
    
    if method in i_methods:
        indexes = results[f'{symbol}_{timeframe}']['i'][method][str(num_features)]
    elif method in e_methods:
        indexes = results[f'{symbol}_{timeframe}']['e'][method][str(num_features)]
    elif method in w_methods:
        if base_model in base_models:
            indexes = results[f'{symbol}_{timeframe}']['w'][method][base_model][str(num_features)]
        else:
            print("can't find method")
            return
    else:
        print("can't find method")
        return
    return indexes

def load_data(
    timestamp,
    dtype,
    indexes,
    asset_class,
    symbol,
    timeframe,
    window_size,
    batch_size,
    broker=DEFAULT_BROKER,
    return_profit=False,
    all_profit_columns=False,
):

    pdir = processed_dir(broker)
    X = np.load(pdir / f"{symbol}_{timeframe}_X_{dtype}_{timestamp}.npy")
    y = np.load(pdir / f"{symbol}_{timeframe}_y_{dtype}_{timestamp}.npy")
    w = np.load(pdir / f"{symbol}_{timeframe}_w_{dtype}_{timestamp}.npy")
    w = np.abs(w)
    w = w / w.mean()

    indexes = [int(index) for index in indexes]
    X = X[:, indexes]

    largest_window_size = 16
    X_windowed = np.array(
        [
            X[(i + largest_window_size - window_size) : (i + largest_window_size)]
            for i in range(len(X) - largest_window_size + 1)
        ]
    )
    y_windowed = y[(largest_window_size - 1) :]
    w_windowed = w[(largest_window_size - 1) :]

    y_converted = y_windowed.reshape(-1, 1).astype(float)
    X_tensor = torch.tensor(X_windowed, dtype=torch.float32)
    y_tensor = torch.tensor(y_converted, dtype=torch.float32)

    w_tensor = torch.tensor(w_windowed, dtype=torch.float32)

    dataset = TensorDataset(X_tensor, y_tensor, w_tensor)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    if return_profit:
        profit_path = pdir / f"{symbol}_{timeframe}_profit_{dtype}_raw_{timestamp}.csv"
        if os.path.exists(profit_path):
            profit_df = (
                pd.read_csv(profit_path)
                .iloc[largest_window_size - 1 :]
                .reset_index(drop=True)
            )
            if not profit_df.empty:
                first_close = profit_df["close"].iloc[0]
                if isinstance(first_close, (float, int)):
                    digits = str(first_close).split(".")
                    decimals = len(digits[1]) if len(digits) > 1 else 0
                    if decimals:
                        profit_df["spread"] = profit_df["spread"] / (10 ** decimals)
            if all_profit_columns:
                profits = profit_df[["time", "high", "low", "open", "next_change", "spread", "close"]].to_numpy()
            else:
                profits = profit_df[["next_change", "spread", "close"]].to_numpy()
        else:
            profits = None
        return dataloader, profits

    return dataloader



def auc_confidence(auc, number_n, number_p):
    q_1 = auc/(2-auc)
    q_2 = (2*auc**2)/(1+auc)
    standard_error = np.sqrt(auc*(1-auc)+(number_p-1)*(q_1-auc**2)+(number_n-1)*(q_2-auc**2))/np.sqrt(number_p*number_n)
    z_score = (auc-0.5)/(standard_error)
    p_value = norm.sf(z_score)
    return p_value

def accuracy_confidence(acc, n_total, chance=0.5):
    se = np.sqrt(chance * (1 - chance) / n_total)
    z = (acc - chance) / se
    p_value = norm.sf(z)
    return p_value


def compute_strategy_stats(
    preds,
    profit_array,
    asset_class,
    timeframe,
    n_runs: int = 750,
):
    """Return multiple trading statistics for given predictions."""
    if profit_array is None or len(preds) == 0:
        return (
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            np.array([]),
            np.array([]),
        )

    position = preds[0]
    step_profits = []
    step_profits_costless = []
    cumulative_profits = []
    cumulative_profits_costless = []
    hold_durations = []
    hold_len = 1
    total_spread_cost = 0.0
    position_changes = 0
    cum_profit = 0.0
    cum_profit_nc = 0.0
    for i, pred in enumerate(preds):
        next_change, spread, close = profit_array[i]
        spread_cost = spread / close
        profit_nc = next_change if position == 1 else -next_change
        profit = profit_nc
        change = i + 1 < len(preds) and preds[i + 1] != position
        if change:
            profit -= spread_cost
            total_spread_cost += spread_cost
            hold_durations.append(hold_len * int(timeframe))
            hold_len = 1
            position_changes += 1
        else:
            hold_len += 1
        step_profits.append(profit)
        step_profits_costless.append(profit_nc)
        cum_profit += profit
        cum_profit_nc += profit_nc
        cumulative_profits.append(cum_profit)
        cumulative_profits_costless.append(cum_profit_nc)
        position = pred
    hold_durations.append(hold_len * int(timeframe))

    profits = np.array(step_profits)
    profits_costless = np.array(step_profits_costless)
    cumulative_profits = np.array(cumulative_profits)
    cumulative_profits_costless = np.array(cumulative_profits_costless)

    mean_return = profits.mean()
    std_return = profits.std()
    std_return_nc = profits_costless.std()

    if asset_class in ["forex", "commodities_and_indices"]:
        factor = 252 * 24 * 60 / int(timeframe)
    elif asset_class == "crypto":
        factor = 365 * 24 * 60 / int(timeframe)
    else:
        factor = 252 * 6.5 * 60 / int(timeframe)

    annualized_return = mean_return * factor
    annualized_return_costless = profits_costless.mean() * factor
    sharpe = (mean_return / std_return) * np.sqrt(factor) if std_return != 0 else 0.0
    sharpe_nc = (
        (profits_costless.mean() / std_return_nc) * np.sqrt(factor)
        if std_return_nc != 0
        else 0.0
    )

    hold_mean = float(np.mean(hold_durations)) if hold_durations else 0.0
    hold_std = float(np.std(hold_durations)) if hold_durations else 0.0
    spread_cost_per_min = total_spread_cost / (len(preds) * int(timeframe))

    if len(profits) > 1 and std_return != 0:
        s = skew(profits)
        k = kurtosis(profits, fisher=False)
        denom = np.sqrt(1 - s * sharpe + ((k - 1) / 4) * sharpe ** 2)
        z = sharpe * np.sqrt(len(profits) - 1) / denom
        psr = norm.cdf(z)
        dsr = norm.cdf(z - norm.ppf(1 - 1 / n_runs))
    else:
        psr = 0.0
        dsr = 0.0

    return (
        annualized_return,
        annualized_return_costless,
        sharpe,
        sharpe_nc,
        hold_mean,
        hold_std,
        spread_cost_per_min,
        psr,
        dsr,
        cumulative_profits,
        cumulative_profits_costless,
    )

def plot_results(
    train_losses,
    val_losses,
    val_returns_costless,
    asset_array,
    strategy_costs,
    strategy_costless,
):
    """Generate result plots for wandb with custom layout."""

    # find best epoch index
    best_idx = val_returns_costless.index(max(val_returns_costless)) if val_returns_costless else -1

    # set up GridSpec: 3 rows, 2 cols but we'll span rows 1 & 2
    fig = plt.figure(figsize=(14, 12))
    gs = GridSpec(3, 2, figure=fig, height_ratios=[1, 1, 1])

    # Top-left: Val Loss
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(train_losses, label="Training", color="blue")
    ax1.plot(val_losses, label="Validation", color="orange")
    ax1.set_xlabel("Epoch")
    ax1.set_title(
        f"Val Loss: {round(val_losses[best_idx], 3)}"
        if best_idx >= 0 else "Val Loss"
    )
    ax1.legend()
    ax1.grid(False)

    # Top-right: Val Annualized Return Costless
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(val_returns_costless, label="Validation", color="green")
    ax2.set_xlabel("Epoch")
    ax2.set_title(
        f"Val AnnualizedReturnCostless: {round(val_returns_costless[best_idx], 3)}"
        if best_idx >= 0 else "Val AnnualizedReturnCostless"
    )
    ax2.legend()
    ax2.grid(False)

    # Middle row spanning both columns: Val Asset
    ax3 = fig.add_subplot(gs[1, :])
    if asset_array is not None:
        price_change = asset_array[:, 0]
        spread_pct = asset_array[:, 1] / asset_array[:, 2]
        # left axis: price change
        ax3.plot(price_change, label="Price Change %", color="b")
        # if you still want volume on left
        if asset_array.shape[1] > 3:
            vol = asset_array[:, 3]
            ax3.plot(vol, label="Volume", color="g", alpha=0.3)
        ax3.set_xlabel("Step")
        ax3.set_ylabel("Price Change % / Volume")
        # right axis: spread %
        ax3b = ax3.twinx()
        ax3b.plot(spread_pct, label="Spread %", color="r")
        ax3b.set_ylabel("Spread %")
        # legends
        ax3.legend(loc="upper left")
        ax3b.legend(loc="upper right")
    ax3.set_title("Val Asset")
    ax3.grid(False)

    # Bottom row spanning both columns: Val Strategy
    ax4 = fig.add_subplot(gs[2, :])
    if strategy_costless is not None and strategy_costs is not None:
        ax4.plot(strategy_costless, label="No Costs", color="blue")
        ax4.plot(strategy_costs, label="With Costs", color="orange")
    ax4.set_xlabel("Step")
    ax4.set_title("Val Strategy")
    ax4.legend()
    ax4.grid(False)

    plt.tight_layout()

    # render to wandb.Image
    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    image = Image.open(buf)
    image_np = np.array(image)
    wandb_image = wandb.Image(image_np, caption="Training Results")

    plt.close(fig)
    return wandb_image


def train_loop(device, config, model, optimizer, criterion, trainloader, train_losses, train_aucs, train_accs, weighted_loss):
    model.train()
    train_running_loss = 0.0
    train_labels = [] 
    train_preds = []
    for inputs, labels, sample_weights in trainloader:
        inputs, labels = inputs.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        if weighted_loss:
            loss = (loss * sample_weights).mean()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), config['clip_value'])
        optimizer.step()
        
        train_running_loss += loss.item() * inputs.size(0)
        
        train_preds.extend(outputs.detach().cpu().numpy())
        train_labels.extend(labels.cpu().numpy())
    
    train_loss = train_running_loss / len(trainloader.dataset)
    train_losses.append(train_loss)
    train_auc = roc_auc_score(train_labels, train_preds)
    train_aucs.append(train_auc)
    train_acc = accuracy_score(train_labels, (np.array(train_preds) >= 0.5).astype(int))
    train_accs.append(train_acc)
    return train_losses, train_aucs, train_accs, model


def val_loop(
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
    val_sharpes_costless,
    val_hold_means,
    val_hold_stds,
    val_spread_costs,
    val_psrs,
    val_dsrs,
    val_strategies,
    val_strategies_costless,
    val_preds,
    p_values,
    best_val_auc,
    run_id,
    scheduler,
    start_time,
    max_time,
    patience,
    best_loss,
    profit_array,
    asset_class,
    timeframe,
):
    model.eval()
    val_running_loss = 0.0
    val_labels = []
    raw_preds = []
    with torch.no_grad():
        for batch in valloader:
            if len(batch) == 3:
                inputs, labels, sample_weights = batch
            else:
                inputs, labels = batch

            inputs, labels = inputs.to(device), labels.to(device)

            outputs = model(inputs)
            loss = criterion(outputs, labels)
            if loss.dim() > 0:
                loss = loss.mean()
            val_running_loss += loss.item() * inputs.size(0)

            raw_preds.extend(outputs.detach().cpu().numpy())
            val_labels.extend(labels.cpu().numpy())
            
    if np.isnan(raw_preds).any():
        for name, param in model.named_parameters():
            if torch.isnan(param).any():
                print(f"NaN found in weights of layer: {name}")
            if torch.isinf(param).any():
                print(f"Infinity found in weights of layer: {name}")
        for name, param in model.named_parameters():
            if param.grad is not None:
                if torch.isnan(param.grad).any():
                    print(f"NaN found in gradients of layer: {name}")
                if torch.isinf(param.grad).any():
                    print(f"Infinity found in gradients of layer: {name}")
        sys.exit()
    val_loss = val_running_loss / len(valloader.dataset)
    val_losses.append(val_loss)
    val_auc = roc_auc_score(val_labels, raw_preds)
    val_aucs.append(val_auc)
    val_acc = accuracy_score(val_labels, (np.array(raw_preds) >= 0.5).astype(int))
    val_accs.append(val_acc)
    # number_n = sum(1 for label in val_labels if label == 0)
    # number_p = sum(1 for label in val_labels if label == 1)
    n_total = len(val_labels)
    p_value = accuracy_confidence(val_acc, n_total, chance=0.5)
    p_values.append(p_value)

    preds_binary = (np.array(raw_preds) >= 0.5).astype(int).flatten()
    (
        ann_ret,
        ann_ret_costless,
        sharpe,
        sharpe_nc,
        hold_mean,
        hold_std,
        spread_cost,
        psr,
        dsr,
        strategy,
        strategy_nc,
    ) = compute_strategy_stats(preds_binary, profit_array, asset_class, timeframe)
    val_returns.append(ann_ret)
    val_returns_costless.append(ann_ret_costless)
    val_sharpes.append(sharpe)
    val_sharpes_costless.append(sharpe_nc)
    val_hold_means.append(hold_mean)
    val_hold_stds.append(hold_std)
    val_spread_costs.append(spread_cost)
    val_psrs.append(psr)
    val_dsrs.append(dsr)
    val_strategies.append(strategy)
    val_strategies_costless.append(strategy_nc)
    val_preds.append(preds_binary)

    if val_auc > best_val_auc:
        best_val_auc = val_auc
        from helpers.config import models_dir
        model_path = models_dir() / f"{run_id}.pth"
        torch.save(model.state_dict(), model_path)
    if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
        scheduler.step(val_loss)
    else:
        scheduler.step() 
    # progress_bar.update(1)
    elapsed_time = time.time() - start_time
    if elapsed_time > max_time:
        print("Stopped training due to time")
        stopping = True
    else:
        stopping = False
    
    if val_losses[-1] < best_loss * (1 - 0.001):
        patience = 20
        best_loss = val_losses[-1]
    else:
        patience -= 1
    
    if patience == 0:
        stopping = True
    else:
        stopping = False
    return (
        val_losses,
        val_aucs,
        val_accs,
        val_returns,
        val_returns_costless,
        val_sharpes,
        val_sharpes_costless,
        val_hold_means,
        val_hold_stds,
        val_spread_costs,
        val_psrs,
        val_dsrs,
        val_strategies,
        val_strategies_costless,
        val_preds,
        p_values,
        model,
        best_val_auc,
        patience,
        best_loss,
        stopping,
    )

def test_loop(model, testloader, device='cpu'):
    model.eval()
    test_labels = []
    test_preds = []
    with torch.no_grad():
        for inputs, labels in testloader:
            inputs, labels = inputs.to(device), labels.to(device)
            
            outputs = model(inputs)
            test_preds.extend(outputs.detach().cpu().numpy())
            test_labels.extend(labels.cpu().numpy())
    test_auc = roc_auc_score(test_labels, test_preds)
    
    return test_auc


if __name__ == "__main__":
    # cs = setup_configuration_space()
    # default_config = cs.get_default_configuration()
    # train_val_model(default_config)
    
    pass
    
    
    
    
    
    
    
    
    
    
    
    