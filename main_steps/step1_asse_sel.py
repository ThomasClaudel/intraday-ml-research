"""
STEP 1: Asset Selection and Profitability Analysis

This script analyzes trading profitability across different assets and timeframes by:
- Computing required prediction accuracy thresholds considering spreads and commissions
- Calculating average price movements and spread costs for each asset
- Visualizing running accuracy requirements over time windows
- Identifying which assets/timeframes are potentially profitable for trading
- Helping select the most suitable assets for model training
"""

import os

import matplotlib.pyplot as plt
import numpy as np

from helpers.config import analysis_dir, processed_dir, DEFAULT_BROKER


def analyse_dataset_profitability(symbol, timeframe, broker_class, is_crypto=False, broker=DEFAULT_BROKER):

    src = processed_dir(broker) / f'{symbol}_{broker_class}_{timeframe}_profit_test_break.npy' if is_crypto \
        else processed_dir(broker) / f'{symbol}_{timeframe}_profit_test_break.npy'
    prices_spreads = np.load(src)



    if broker_class == 'forexs':
        base_currency = symbol[:3]
        raw = True
        if base_currency == 'EUR':
            contract_size = 110000
        elif base_currency == 'USD':
            contract_size = 100000
        elif base_currency == 'AUD':
            contract_size = 67000
        elif base_currency == 'NZD':
            contract_size = 62000
        elif base_currency == 'GBP':
            contract_size = 131000
        elif base_currency == 'CAD':
            contract_size = 74000
        elif base_currency == 'CHF':
            contract_size = 118000
        elif base_currency == 'XAU':
            contract_size = 251000
        elif base_currency == 'XAG':
            contract_size = 144000
    else:
        raw = False

    prices = prices_spreads[:, 0]
    spreads = prices_spreads[:, 1]
    price_changes = np.abs(np.diff(prices) / prices[:-1]) * 100
    absolute_price_changes = np.abs(np.diff(prices))
    spreads = spreads[:-1]
    prices  = prices[:-1]
    
    change_factor = 0.5

    if broker_class=="fxopen":
        felt_total_spreads = (spreads +  prices* 0.0012 )* change_factor
    elif not raw:
        felt_total_spreads = spreads * change_factor
    else:
        felt_total_spreads = (spreads + prices * (6/(contract_size))) * change_factor
    total_required_accuracy = 0.5 * (1 + (np.sum(felt_total_spreads)/np.sum(absolute_price_changes)))

    avg_price_change = np.mean(price_changes)
    avg_spread = np.mean(felt_total_spreads)
    
    print("Total Required Accuracy:", total_required_accuracy)
    print("Average Price Movement:", avg_price_change)
    print("Average Spread:", avg_spread)

    spread_pct = (felt_total_spreads / prices) * 100

    window_size = int( (100/int(timeframe)) * 15)
    running_avg_price_changes = np.convolve(price_changes, np.ones(window_size), 'valid') / window_size
    running_avg_spreads = np.convolve(spread_pct, np.ones(window_size), 'valid') / window_size

    running_required_accuracies = []
    for i in range(window_size, len(price_changes) + 1):
        A_window = price_changes[i - window_size:i]
        C_window = spread_pct[i - window_size:i]
        sum_A = np.sum(A_window)
        sum_C = np.sum(C_window)
        if sum_A != 0:
            B = 0.5 * (1 + sum_C / sum_A)
        else:
            B = None 

        running_required_accuracies.append(B)


    fig, (ax1, ax3) = plt.subplots(2, 1, figsize=(12, 8))

    ax1.plot(running_avg_price_changes, label=f'{window_size} Running Average Price Changes', color='b')
    ax1.tick_params(axis='y', labelcolor='b')

    ax2 = ax1.twinx()
    ax2.plot(running_avg_spreads, label=f'{window_size} Running Average Spreads assuming {change_factor*100}% Change Factor (incl. commissions), Raw = {raw}', color='r')
    ax2.tick_params(axis='y', labelcolor='r')
    ax1.legend(loc='upper left')
    ax2.legend(loc='upper right')

    ax1.set_title('{} {}, Average Spreads: {}, Average Price Movement: {}'.format(symbol, timeframe, round(avg_spread, 3), round(avg_price_change, 3)))

    ax3.plot(running_required_accuracies, label='Running accuracies', color='g')
    ax3.set_xlabel(f'{timeframe} minute ticks')
    ax3.tick_params(axis='y', labelcolor='g')
    ax3.set_title(f'Total Required Accuracy: {round(total_required_accuracy, 3)}')

    fig.tight_layout()

    out_dir = analysis_dir(broker) / ('crypto_profitability' if is_crypto else 'asset_profitability') / broker_class
    out_dir.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_dir / f'{symbol}_{timeframe}_profitability.png')
    plt.close(fig)


def full_dataset_profitability_analysis(is_crypto=True, broker=DEFAULT_BROKER):
    base_dir = processed_dir(broker)
    for path in base_dir.glob('*_profit_test_break.npy'):
        name = path.stem.replace('_profit_test_break', '')
        parts = name.split('_')
        if len(parts) < 2:
            continue
        symbol, timeframe = parts[0], parts[1]
        try:
            analyse_dataset_profitability(symbol, timeframe,
                                          broker_class=broker,
                                          is_crypto=is_crypto,
                                          broker=broker)
        except Exception as exc:
            print(f"[step1] {symbol}-{timeframe} failed: {exc}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Profitability analysis per asset.")
    parser.add_argument("--crypto", action="store_true", help="Treat data as crypto data.")
    parser.add_argument("--broker", default=DEFAULT_BROKER)
    args = parser.parse_args()
    full_dataset_profitability_analysis(is_crypto=args.crypto, broker=args.broker)

    