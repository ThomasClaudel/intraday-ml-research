"""
Trading strategy evaluation and performance metrics.

This module implements trading simulation logic including profit/loss calculation,
position management, spread/commission handling, and statistical analysis. It computes
metrics like accuracy, p-values, Sharpe ratios, and generates visualization plots
for trading performance evaluation.
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from sklearn.metrics import accuracy_score
from helpers.preds_funcs import get_feature_indexes, load_data
from helpers.data_dictionary import find_asset_class
from helpers.load_conf import load_configuration
import torch
import wandb
import io
from PIL import Image
from scipy.stats import binomtest

def execute_trading_strategy(outputs, labels, perc_price_changes, perc_spreads, symbol):

    profit = 0
    profits = [0]    
    individual_profits = []          
    previous_output_decided = None
    rights = 0
    wrongs = 0
    neutrals = 0

    for i, output in enumerate(outputs):
        output = outputs[i]
        label = labels[i]

        perc_spread = perc_spreads[i]
        perc_price_change = perc_price_changes[i]

        real_price_movement = 0 if perc_price_change < 0 else 1
        if output is None:
            neutrals += 1
        elif output == label:
            rights += 1
        else:
            wrongs += 1

        if symbol != 'XAUUSD':
            perc_commission = 0
        else:
            perc_commission = (6 / 251000)

        output_decided = output

        if output_decided == 1 and previous_output_decided == 0:
            change_profit = - perc_spread - perc_commission + perc_price_change
        elif output_decided == 0 and previous_output_decided == 1:
            change_profit = - perc_spread - perc_commission - perc_price_change
        elif output_decided == 1 and previous_output_decided == 1:
            change_profit = perc_price_change
        elif output_decided == 0 and previous_output_decided == 0:
            change_profit = -perc_price_change
        elif output_decided is None and previous_output_decided == 1:
            change_profit = -0.5 * perc_spread - 0.5 * perc_commission
        elif output_decided is None and previous_output_decided == 0:
            change_profit = -0.5 * perc_spread - 0.5 * perc_commission
        elif output_decided is None and previous_output_decided is None:
            change_profit = 0
        elif output_decided == 1 and previous_output_decided is None:
            change_profit = -0.5 * perc_spread - 0.5 * perc_commission + perc_price_change
        elif output_decided == 0 and previous_output_decided is None:
            change_profit = -0.5 * perc_spread - 0.5 * perc_commission - perc_price_change
        elif output_decided is None and previous_output_decided == 1:
            change_profit = -0.5 * perc_spread - 0.5 * perc_commission
        elif output_decided is None and previous_output_decided == 0:
            change_profit = -0.5 * perc_spread - 0.5 * perc_commission
        else:
            change_profit = 0

        profit += change_profit
        profits.append(profit)
        individual_profits.append(change_profit)
        previous_output_decided = output_decided

    if (rights + wrongs) == 0:
        accuracy = 0
        p_value = 0
        accuracy = 0
    else:
        accuracy = rights / (rights + wrongs)
        total = rights + wrongs
        result = binomtest(rights, total, p=0.5, alternative='two-sided')
        p_value = result.pvalue

    active = (wrongs + rights) / len(outputs)

    return profits, individual_profits, accuracy, p_value, active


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
        elif output is None:
            window_size += -1
    return matches / window_size if window_size > 0 else 0



def plot_strategy_results(
    price_changes,
    spreads,
    profits,
    profits_meta,
    profits_pred,
    accuracy,
    accuracy_meta,
    accuracy_pred,
    sharpe,
    sharpe_meta,
    sharpe_pred,
    active,
    active_meta,
    active_pred,
    outputs,
    symbol,
    timeframe,
    run = False
):
    
    abs_price_changes = np.abs(price_changes)

    if symbol != 'XAUUSD':
        perc_total_spreads = spreads
        raw = False
    else:
        perc_total_spreads = spreads + (6/251000)
        raw = True

    window_size = 200
    running_avg_price_changes = np.convolve(abs_price_changes, np.ones(window_size), 'valid') / window_size
    running_avg_spreads = np.convolve(perc_total_spreads, np.ones(window_size), 'valid') / window_size

    running_required_accuracies = []
    running_real_accuracies = []
    running_change_probabilities = []

    for i in range(window_size, len(abs_price_changes) + 1):
        perc_price_changes_window = price_changes[i - window_size:i]
        outputs_window = outputs[i - window_size:i]

        running_real_accuracy = compute_running_accuracy(perc_price_changes_window, outputs_window)
        window_change_probability = compute_change_probability(outputs_window)

        A_window = abs_price_changes[i - window_size:i]
        C_window = perc_total_spreads[i - window_size:i] * window_change_probability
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
    ax2.set_title(f'Running Avg Spreads & Price Changes (Acc: {accuracy:.2f}, Act: {active:.2f}, Acc Meta: {accuracy_meta:.2f}, Act Meta: {active_meta:.2f}, Acc Pred: {accuracy_pred:.2f}, Act Pred: {active_pred:.2f})')

    ax3.plot(running_required_accuracies, label='Running Required Accuracies', color='g')
    ax3.plot(running_real_accuracies, label='Running Real Accuracies', color='y')
    ax3.tick_params(axis='y', labelcolor='b')
    ax3.set_title(f'Required Accuracy vs. Real Accuracy')
    ax3.legend(loc='upper left')

    ax4 = ax3.twinx()
    ax4.plot(running_change_probabilities, label='Prob of Changing Direction', color='r')
    ax4.tick_params(axis='y', labelcolor='r')
    ax4.legend(loc='upper right')

    ax5.plot(profits[window_size:], label=f'Pred-Meta {sharpe:.2f}', color='b')
    ax5.plot(profits_meta[window_size:], label=f'Meta {sharpe_meta:.2f}', color='g')
    ax5.plot(profits_pred[window_size:], label=f'Pred {sharpe_pred:.2f}', color='r')
    ax5.set_title('Profits and Change Probability')
    ax5.set_xlabel(f'{timeframe} minute ticks')
    ax5.legend(loc='upper left')
    ax3.tick_params(axis='y', labelcolor='b')

    fig.tight_layout()

    if run:
        buf = io.BytesIO()
        plt.savefig(buf, format='png')
        buf.seek(0)
        image = Image.open(buf)
        image_np = np.array(image)
        wandb_image = wandb.Image(image_np, caption="Example Plot")
        
        plt.close()
        return wandb_image

    plt.savefig(f'dataset_profitability_results_tickmill_March_2025/{symbol}_{timeframe}_strat.png')
    plt.close(fig)
    return




def plot_test_val_comparison(val_accs, test_accs, symbol, timeframe):
    model_val_accs = val_accs[:-1]
    model_test_accs = test_accs[:-1]
    x = range(len(model_test_accs))
    width = 0.35

    fig = plt.figure(figsize=(9, 5))
    gs = GridSpec(1, 3, figure=fig)
    ax1 = fig.add_subplot(gs[0, :2])
    ax1.bar(x, model_test_accs, width, label='Test Acc')
    ax1.bar([i + width for i in x], model_val_accs, width, label='Validation Acc') 

    ax1.set_ylabel('Acc')
    ax1.set_title('Test and Validation Acc')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f'Model {i+1}' for i in x])
    ax1.legend()
    ax1.set_ylim(bottom=0.5)

    ax2 = fig.add_subplot(gs[0, 2])
    ensemble_test_acc = test_accs[-1]
    ensemble_val_acc = val_accs[-1]

    ax2.bar(0, [ensemble_test_acc], width, label='Test Acc')
    ax2.bar(0.35, [ensemble_val_acc], width, label='Validation Acc')
    ax2.set_ylabel('Acc')
    ax2.set_title('Ensemble Acc')
    ax2.legend()
    ax2.set_ylim(bottom=0.5)
    ax2.set_xticks([])
    fig.tight_layout()
    plt.savefig(f'model_results/Hp-1-{symbol}-{timeframe}.png')
    pass


def ensembled_eval_loop(models, dataloaders, combination='average-rounding'):
    all_predictions = []
    all_labels = []
    all_ensemble_probs = [] 

    dataloader_iters = [iter(dataloader) for dataloader in dataloaders]
    individual_predictions = [[] for _ in models]

    # ACCOUNT FOR WEIGHTS IN NEXT RUN

    for batch_idx, (data, labels) in enumerate(dataloaders[0]):
        batch_predictions = []

        for model_idx, (model, dataloader_iter) in enumerate(zip(models, dataloader_iters)):
            model.eval()
            with torch.no_grad():
                data, _ = next(dataloader_iter)
                outputs = model(data)
                if combination == 'majority-individual-probability':
                    preds = np.random.binomial(1, outputs.cpu().numpy())
                else:
                    preds = (outputs > 0.5).int().cpu().numpy()
                batch_predictions.append(preds)
                individual_predictions[model_idx].extend(preds.flatten())

        batch_predictions = np.array(batch_predictions)
        ensemble_prob_batch = np.mean(batch_predictions, axis=0).flatten()

        if combination == 'average-rounding':
            final_batch_preds = (ensemble_prob_batch >= 0.5).astype(int)
        elif combination == 'average-probability':
            final_batch_preds = np.random.binomial(1, ensemble_prob_batch)
        elif combination in ['majority', 'majority-individual-probability']:
            final_batch_preds = np.apply_along_axis(
                lambda x: np.bincount(x.flatten()).argmax(), axis=0, arr=batch_predictions
            )
        else:
            raise ValueError(f"Invalid combination method: {combination}")

        final_batch_preds = final_batch_preds.flatten()

        all_predictions.extend(final_batch_preds)
        all_labels.extend(labels.cpu().numpy().flatten())
        all_ensemble_probs.extend(ensemble_prob_batch)

    all_acc_score = [accuracy_score(all_labels, preds) for preds in individual_predictions]
    ensemble_acc_score = accuracy_score(all_labels, all_predictions)
    all_acc_score.append(ensemble_acc_score)

    all_ensemble_probs = np.array(all_ensemble_probs)
    return all_acc_score, all_predictions, all_labels, all_ensemble_probs


def load_models_and_eval_on_data(timestamp,project, symbol, timeframe, model_ids, combination='average-rounding'):

    models = []
    valloaders = []
    testloaders = []
    asset_class = find_asset_class(symbol, timeframe)

    for model_id in model_ids:

        api = wandb.Api()
        run = api.run(f"{project}/{model_id}")

        config = run.config
        indexes = get_feature_indexes(symbol=symbol, timeframe=timeframe, num_features=config['num_features'], method=config['method'])
        valloader = load_data(timestamp, dtype='val', indexes=indexes, symbol=symbol, asset_class=asset_class, timeframe=timeframe, window_size=config['window_size'], batch_size=32)
        testloader = load_data(timestamp, dtype='test', indexes=indexes, symbol=symbol, asset_class=asset_class, timeframe=timeframe, window_size=config['window_size'], batch_size=32)
        _, model, _, _ = load_configuration(config)

        from helpers.config import models_dir
        model_path = models_dir() / f"{model_id}.pth"

        model.load_state_dict(torch.load(model_path, weights_only=False))
            
        models.append(model)
        valloaders.append(valloader)
        testloaders.append(testloader)

    val_accs, val_outputs, val_labels, val_ensemble_probs = ensembled_eval_loop(models, valloaders, combination=combination)

    test_accs, outputs, labels, test_ensemble_probs = ensembled_eval_loop(models, testloaders, combination=combination)

    return val_accs, test_accs, outputs, labels, val_outputs, val_labels, val_ensemble_probs, test_ensemble_probs


def find_best_models(project_name, picking='Accuracy'):
    print(f"[find_best_models] Using project name: {project_name}")

    api = wandb.Api()
    runs = api.runs(project_name)
    print(f"[find_best_models] Found {len(runs)} runs for project '{project_name}'.")
    print(runs)
    sorted_runs = sorted(runs, key=lambda run: run.summary.get(picking, 0), reverse=True)[:5]
    model_ids = [run.id for run in sorted_runs]
    print(f"[find_best_models] Selected Top 5 model IDs: {model_ids}")
    return model_ids
