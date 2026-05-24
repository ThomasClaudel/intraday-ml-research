"""
STEP 4: Ensemble Construction and Out-of-Sample Evaluation.

For each asset, this script:
    * pulls the top-N runs of the Step-3 W&B sweep,
    * loads their checkpoints,
    * ensembles their predictions on the held-out test split,
    * simulates a spread-adjusted trading strategy and stores diagnostic plots.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import wandb
from matplotlib.gridspec import GridSpec

from helpers.config import processed_dir, wandb_login, DEFAULT_BROKER
from helpers.data_dictionary import find_asset_class
from helpers.evaluation import (
    execute_trading_strategy,
    load_models_and_eval_on_data,
    plot_test_val_comparison,
)
from helpers.load_conf import load_configuration
from helpers.preds_funcs import get_feature_indexes, load_data

wandb_login()


def find_best_models(project_name):

    api = wandb.Api()
    runs = api.runs(f'thomas-project/{project_name}')
    sorted_runs = sorted(runs, key=lambda run: run.summary.get('Accuracy', 0), reverse=True)[:5]
    model_ids = [run.id for run in sorted_runs]
    return model_ids

def compute_change_probability(outputs_window):
    change_count = 0
    for i in range(1, len(outputs_window)):
        if outputs_window[i] != outputs_window[i - 1]:
            change_count += 1
    probability = change_count / (len(outputs_window)-1) if (len(outputs_window)-1) > 0 else 0
    return probability

def compute_running_accuracy(signed_price_changes_window, outputs_window):
    matches = 0
    window_size = len(signed_price_changes_window)
    
    for real_change, output in zip(signed_price_changes_window, outputs_window):
        if (real_change >= 0 and output == 1) or (real_change < 0 and output == 0):
            matches += 1
    return matches / window_size if window_size > 0 else 0

def plot_strategy_results(
    real_prices, 
    spreads, 
    profits, 
    doesnt_match, 
    outputs, 
    symbol, 
    timeframe,
    strategy_name="simple",
    ensemble_probs=None,
    avg_correct_confidence=None,
    avg_incorrect_confidence=None
):
    spreads = spreads[16-1:]
    real_prices = real_prices[16-1:]
    
    signed_price_changes = np.diff(real_prices)
    abs_price_changes = np.abs(signed_price_changes)
    
    spreads = spreads[:-1]
    real_prices = real_prices[:-1]
    outputs = outputs[:-1]
    profits = profits[:-1]

    if symbol != 'XAUUSD':
        total_spreads = spreads
        raw = False
    else:
        total_spreads = spreads + (6/251000) * real_prices
        raw = True

    window_size = 200
    running_avg_price_changes = np.convolve(abs_price_changes, np.ones(window_size), 'valid') / window_size
    running_avg_spreads = np.convolve(total_spreads, np.ones(window_size), 'valid') / window_size

    running_required_accuracies = []
    running_real_accuracies = []
    running_change_probabilities = []

    for i in range(window_size, len(abs_price_changes) + 1):
        signed_price_changes_window = signed_price_changes[i - window_size:i]
        outputs_window = outputs[i - window_size:i]

        running_real_accuracy = compute_running_accuracy(signed_price_changes_window, outputs_window)
        window_change_probability = compute_change_probability(outputs_window)

        A_window = abs_price_changes[i - window_size:i]
        C_window = total_spreads[i - window_size:i] * window_change_probability
        sum_A = np.sum(A_window)
        sum_C = np.sum(C_window)
        if sum_A != 0:
            B = 0.5 * (1 + sum_C / sum_A)
        else:
            B = None

        running_change_probabilities.append(window_change_probability)
        running_required_accuracies.append(B)
        running_real_accuracies.append(running_real_accuracy)

    fig, (ax1, ax3, ax5) = plt.subplots(3, 1, figsize=(12, 9))
    
    ax1.plot(
        running_avg_price_changes,
        label=f'{window_size} Running Avg Price Changes',
        color='b'
    )
    ax1.tick_params(axis='y', labelcolor='b')

    ax2 = ax1.twinx()
    ax2.plot(
        running_avg_spreads,
        label=f'{window_size} Running Avg Spreads (incl. commissions), Raw={raw}',
        color='r'
    )
    ax2.tick_params(axis='y', labelcolor='r')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')
    ax2.set_title(f'{strategy_name} Strategy | Running Avg Spreads & Price Changes (doesn\'t match: {doesnt_match})')

    ax3.plot(running_required_accuracies, label='Running Required Accuracies', color='g')
    ax3.plot(running_real_accuracies, label='Running Real Accuracies', color='y')
    ax3.tick_params(axis='y', labelcolor='b')
    
    running_confidences = None
    if ensemble_probs is not None:
        confs = np.abs(ensemble_probs[:len(outputs)] - 0.5)
        running_confidences = np.convolve(confs, np.ones(window_size), 'valid') / window_size

    if avg_correct_confidence is not None and avg_incorrect_confidence is not None:
        ax3.set_title(
            f'Required Accuracy vs. Real Accuracy; '
            f'{avg_correct_confidence:.2f} correct vs {avg_incorrect_confidence:.2f} incorrect'
        )
    else:
        ax3.set_title(f'Required Accuracy vs. Real Accuracy')

    ax3.legend(loc='upper left')

    if running_confidences is not None:
        ax7 = ax3.twinx()
        ax7.plot(running_confidences, label='Running Confidence', color='r')
        ax7.tick_params(axis='y', labelcolor='r')
        ax7.legend(loc='upper right')

    ax5.plot(profits[window_size:], label='Profits', color='b')
    ax5.set_title('Profits and Change Probability')
    ax5.set_xlabel(f'{timeframe} minute ticks')
    ax5.legend(loc='upper left')
    ax3.tick_params(axis='y', labelcolor='b')

    ax6 = ax5.twinx()
    ax6.plot(running_change_probabilities, label='Prob of Changing Direction', color='r')
    ax6.tick_params(axis='y', labelcolor='r')
    ax6.legend(loc='upper left')

    fig.tight_layout()
    from helpers.config import analysis_dir
    out_dir = analysis_dir(DEFAULT_BROKER) / 'strategy_plots'
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / f'{symbol}_{timeframe}_{strategy_name}_strat.png')
    plt.close(fig)
    return



def ensemble_performance(timestamp, symbol, timeframe, model_ids, broker=DEFAULT_BROKER):

    asset_class = find_asset_class(symbol, timeframe)
    profit_data_path = processed_dir(broker) / f'{symbol}_{timeframe}_profit_test.npy'

    val_accs, test_accs, outputs, labels, val_outputs, val_labels, val_ensemble_probs, test_ensemble_probs = load_models_and_eval_on_data(timestamp, symbol, timeframe, model_ids)

    plot_test_val_comparison(val_accs, test_accs, symbol, timeframe)

    profit_data = np.load(profit_data_path)
    bid_prices = profit_data[:, 0]
    spreads = profit_data[:, 1]
    real_prices = bid_prices + 0.5*spreads

    outputs_array = np.array(outputs)
    labels_array = np.array(labels)
    correct_mask = (outputs_array == labels_array)

    correct_confidences = np.abs(test_ensemble_probs[correct_mask] - 0.5)
    incorrect_confidences = np.abs(test_ensemble_probs[~correct_mask] - 0.5)

    avg_correct_confidence = correct_confidences.mean() if len(correct_confidences) > 0 else 0.0
    avg_incorrect_confidence = incorrect_confidences.mean() if len(incorrect_confidences) > 0 else 0.0

    for strat in ["basic"]:
        profits, doesnt_match = execute_trading_strategy(
            strat, outputs_array, labels_array, bid_prices, spreads, symbol
        )

        plot_strategy_results(
            real_prices=real_prices,
            spreads=spreads,
            profits=profits,
            doesnt_match=doesnt_match,
            outputs=outputs_array,
            symbol=symbol,
            timeframe=timeframe,
            strategy_name=strat,
            ensemble_probs=test_ensemble_probs,
            avg_correct_confidence=avg_correct_confidence,
            avg_incorrect_confidence=avg_incorrect_confidence
        )

if __name__ == "__main__":
    import argparse

    from helpers.data_dictionary import gen_dataset_direc

    parser = argparse.ArgumentParser(description="Run ensemble evaluation for all configured assets.")
    parser.add_argument("--timestamp", type=int, required=True,
                        help="Run timestamp used by step 0 / step 3.")
    parser.add_argument("--dataset", default="custom",
                        help="Name of the asset config (see asset_configs/assets_<name>.json).")
    parser.add_argument("--project-prefix", default="Hp-3",
                        help="W&B project prefix used in step 3.")
    args = parser.parse_args()

    asset_classes = gen_dataset_direc(name=args.dataset)

    for asset_class in asset_classes:
        for dataset in asset_classes[asset_class]:
            symbol, timeframe = dataset.split('-')
            project_name = f'{args.project_prefix}-{symbol}-{timeframe}'
            model_ids = find_best_models(project_name)
            if model_ids:
                ensemble_performance(args.timestamp, symbol, timeframe, model_ids)
