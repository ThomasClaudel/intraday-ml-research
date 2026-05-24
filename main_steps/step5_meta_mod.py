"""
STEP 5: Meta-model training.

A gradient-boosting / MLP meta-model is trained on top of the Step-4 ensemble's
outputs combined with hand-crafted market-regime features (RSI, ATR, Bollinger
width, rolling ensemble accuracy / profit). Its job is to decide *when* to
trust the ensemble signal. The model is tuned end-to-end with Mango HPO.
"""

import argparse
import os
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import ta
import torch
import wandb
import xgboost as xgb
from catboost import CatBoostClassifier
from mango import Tuner, scheduler
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

from helpers.config import DEFAULT_BROKER, processed_dir, wandb_login
from helpers.data_dictionary import find_asset_class, gen_dataset_direc
from helpers.evaluation import (
    execute_trading_strategy,
    find_best_models,
    load_models_and_eval_on_data,
    plot_strategy_results,
)
from helpers.hpo_configuration import configuration_space_basic
from helpers.technical_indicators import calculate_label, calculate_required_accuracy

os.environ.setdefault("WANDB_MODE", "online")
os.environ.setdefault("WANDB_DISABLE_CODE", "true")
wandb_login()

def feat_stand_conv(df):
    df = df.copy()
    df['spread_change'] = df['spread'].diff()
    df['volume_change'] = df['volume'].diff()
    df['price_change'] = df['close'].diff()
    df['price_change_abs'] = df['price_change'].abs()
    df['price_direction'] = (df['price_change'] > 0).astype(int)
    df['price_change_minus_spread'] = df['price_change_abs'] - df['spread'].abs()
    df['RSI'] = ta.momentum.RSIIndicator(close=df['close'], window=14, fillna=True).rsi()
    df['ATR'] = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], 
                                               close=df['close'], window=14, fillna=True).average_true_range()
    bb_indicator = ta.volatility.BollingerBands(close=df['close'], window=20, window_dev=2, fillna=True)
    df['bb_width'] = bb_indicator.bollinger_wband()
    # df['volume_sma_20'] = ta.trend.SMAIndicator(close=df['volume'], window=20, fillna=True).sma_indicator()
    # df['relative_volume'] = df['volume'] / df['volume_sma_20']
    # df.drop(columns=['volume_sma_20'], inplace=True)
    df['ensemble_profit'] = np.where(df['ensemble_decision'].shift(1) == 1, df['price_change'], -df['price_change'])
    df['ensemble_accuracy'] = (df['ensemble_decision'].shift(1) == df['price_direction']).astype(int)

    df['required_accuracy'] = calculate_required_accuracy(df['price_change_abs'], df['spread'])
    
    indicators = {
        'ensemble_profit': df['ensemble_profit'],
        'ensemble_accuracy': df['ensemble_accuracy'],
        'spread_change': df['spread_change'],
        'price_change_abs': df['price_change_abs'],
        'price_change': df['price_change'],
        'volume_change': df['volume_change']
    }
    
    sma_windows = [5, 20, 100]
    for name, series in indicators.items():
        for window in sma_windows:
            col_name = f"{name}_sma_{window}"
            df[col_name] = ta.trend.SMAIndicator(close=series, window=window, fillna=True).sma_indicator()
    
    for window in sma_windows:
        col_name = f"required_accuracy_sma_{window}"
        df[col_name] = ta.trend.SMAIndicator(close=df['required_accuracy'], window=window, fillna=True).sma_indicator()
    
    ema_windows = [15, 80]
    for name, series in indicators.items():
        for window in ema_windows:
            col_name = f"{name}_ema_{window}"
            df[col_name] = ta.trend.EMAIndicator(close=series, window=window, fillna=True).ema_indicator()

    # Continuous-valued label kept for weighting (magnitude of next move);
    # binary direction label is the actual classification target.
    df['next_change'] = calculate_label(df['close'], meta_model=True)
    df['label'] = calculate_label(df['close'])

    nan_counts = df.isnull().sum()
    max_nan_col = nan_counts.idxmax()
    max_nan_val = nan_counts[max_nan_col]
    print(f"Column with the most NaN values: {max_nan_col} ({max_nan_val} NaNs)")

    df.dropna(inplace=True)

    return df
    


def divide_and_convert(df):
    weights_data = df['next_change'].abs()
    label_data = df['label']
    profit_data = df[['next_change']].copy()
    profit_data['current_spread'] = df['spread'] / df['close']
    
    for col in ['time']:
        if col in df.columns:
            df.drop(columns=[col], inplace=True)

    df.drop(columns=['next_change', 'close', 'open', 'high', 'low', 'label'], inplace=True)
    
    scaler = StandardScaler()
    X_raw = df.to_numpy()
    X = scaler.fit_transform(X_raw)
    y = label_data.to_numpy()
    profits = profit_data.to_numpy()
    weights = weights_data.to_numpy()

    ensemble_outputs = df['ensemble_decision'].to_numpy()
    
    return X, y, profits, weights, ensemble_outputs



def create_or_get_data(asset_class, symbol, timeframe, config, project, broker=DEFAULT_BROKER):
    data_types = ['train_x', 'train_y', 'train_weights', 'val_x', 'val_y', 'val_profits', 'val_ensemble_outputs']

    start_path = processed_dir(broker) / f'{symbol}_{timeframe}_meta_{config["ensemble_picking"]}'


    need_data_creation = any(
        not os.path.exists(f'{start_path}_{data_type}.npy')
        for data_type in data_types
    )

    if not need_data_creation:

        train_x, train_y, train_weights, val_x, val_y, val_profits, val_ensemble_outputs = [
            np.load(f'{start_path}_{data_type}.npy')
            for data_type in data_types
        ]

    else:
        raw_val_df = pd.read_csv(processed_dir(broker) / f'{symbol}_{timeframe}_profit_validation_raw.csv')
        raw_test_df = pd.read_csv(processed_dir(broker) / f'{symbol}_{timeframe}_profit_test_raw.csv')

        val_df = raw_val_df.iloc[15:].reset_index(drop=True)
        test_df = raw_test_df.iloc[15:].reset_index(drop=True)

        model_ids = find_best_models(project, config['ensemble_picking'])

        val_accs, test_accs, test_outputs, test_labels, val_outputs, val_labels, val_ensemble_probs, test_ensemble_probs = load_models_and_eval_on_data(project, symbol, timeframe, model_ids)
        
        if len(val_outputs) != len(val_df) or len(test_outputs) != len(test_df):
            print(f"Length mismatch: val_outputs {len(val_outputs)}, val_df {len(val_df)}, test_outputs {len(test_outputs)}, test_df {len(test_df)}")
            print(f"val_outputs: {val_outputs}, val_df: {val_df}")
            print(f"test_outputs: {test_outputs}, test_df: {test_df}")
            raise ValueError("Output length does not match dataframe length.")
    
        test_df['ensemble_decision'] = test_outputs
        test_df['ensemble_probs'] = test_ensemble_probs

        val_df['ensemble_decision'] = val_outputs
        val_df['ensemble_probs'] = val_ensemble_probs

        val_df_featured = feat_stand_conv(val_df)
        test_df_featured = feat_stand_conv(test_df)

        if len(val_df_featured) == 0 or len(test_df_featured) == 0:
            raise ValueError("No data after feature engineering.")

        full_df_featured = pd.concat([val_df_featured, test_df_featured], ignore_index=True)

        full_x, full_y, full_profits, full_weights, full_ensemble_outputs = divide_and_convert(full_df_featured)

        # Three-way time-ordered split of the concatenated val+test stream:
        #   [0,   T1)    meta-train     (~42% of the stream)
        #   [T1,  T1+T2) meta-validate  (~25%)
        #   [T1+T2, N)   meta-test      (~33%)
        # T1 ≈ 0.42·N, T2 ≈ 0.43103·(N-T1), chosen so the boundary lands
        # cleanly on the val/test stitch point.
        split_index_1 = int(len(full_x) * 0.42)
        train_x = full_x[:split_index_1]
        train_y = full_y[:split_index_1]
        train_weights = full_weights[:split_index_1]

        rest_x = full_x[split_index_1:]
        rest_y = full_y[split_index_1:]
        rest_profits = full_profits[split_index_1:]

        split_index_2 = int(len(rest_x) * 0.43103)

        val_x = rest_x[:split_index_2]
        val_y = rest_y[:split_index_2]
        val_ensemble_outputs = rest_ensemble_outputs[:split_index_2]
        val_profits = rest_profits[:split_index_2]

        test_x = rest_x[split_index_2:]
        test_y = rest_y[split_index_2:]
        test_profits = rest_profits[split_index_2:]

        split_index_3 = int(len(full_x) * 0.67)

        post_val_train_x = full_x[:split_index_3]
        post_val_train_y = full_y[:split_index_3]
        post_val_train_weights = full_weights[:split_index_3]


        # current data requirement
        np.save(f'{start_path}_train_x.npy', train_x)
        np.save(f'{start_path}_train_y.npy', train_y)
        np.save(f'{start_path}_train_weights.npy', train_weights)
        np.save(f'{start_path}_val_x.npy', val_x)
        np.save(f'{start_path}_val_y.npy', val_y)
        np.save(f'{start_path}_val_profits.npy', val_profits)
        np.save(f'{start_path}_val_ensemble_outputs.npy', val_ensemble_outputs)

        # future data requirement
        np.save(f'{start_path}_X_final_test.npy', test_x)
        np.save(f'{start_path}_final_test.npy', test_y)
        np.save(f'{start_path}_final_test.npy', test_profits)
        np.save(f'{start_path}_final_val_x.npy', post_val_train_x)
        np.save(f'{start_path}_final_val_y.npy', post_val_train_y)
        np.save(f'{start_path}_final_val_weights.npy', post_val_train_weights)

    return train_x, train_y, train_weights, val_x, val_y, val_profits, val_ensemble_outputs

@scheduler.parallel(n_jobs=24)
def train_val_model(**config):
    run= None
    #try:
    run = wandb.init(project=f"Hp-Meta-2-4-{config['dataset']}", config=config, dir="/tmp/my_run_dir")
    splitted = config['dataset'].split('-')
    symbol = splitted[0]
    timeframe = splitted[1]
    asset_class = find_asset_class(symbol, timeframe)

    project = f'thomas-project/Hp-2-1-{symbol}-{timeframe}'

    train_x, train_y, train_weights, val_x, val_y, val_profits, val_ensemble_outputs = create_or_get_data(asset_class, symbol, timeframe, config, project)


    print(len(train_x), len(val_x))

    if config['architecture'] == 'LightGBM':

        model = lgb.LGBMClassifier(
            objective='binary',
            learning_rate=config['learning_rate'],
            max_depth=config['depth'],
            num_leaves=config['nr_leaves'],
            n_estimators=config['iterations'],
        )

    elif config['architecture'] == 'XGBoost':

        model = xgb.XGBClassifier(
            objective='binary:logistic',
            learning_rate=config['learning_rate'],
            max_depth=config['depth'],
            min_child_weight=config['min_child_weight'],
            n_estimators=config['iterations']
        )

    elif config['architecture'] == 'CatBoost':
        model = CatBoostClassifier(
            loss_function='Logloss',
            learning_rate=config['learning_rate'],
            depth=config['depth'],
            iterations=config['iterations'],
            verbose=False,
            save_snapshot=False
        )


    if config['weighting']:
        model.fit(train_x, train_y, sample_weight=train_weights)
    else:
        model.fit(train_x, train_y)



    val_outputs = model.predict(val_x)
    final_outputs = np.where(val_outputs == val_ensemble_outputs, val_outputs, None)

    val_perc_price_changes = val_profits[:, 0]
    val_perc_spreads = val_profits[:, 1]
    perc_profits, ind_profits, accuracy, p_value, active = execute_trading_strategy(final_outputs, val_y, val_perc_price_changes, val_perc_spreads, symbol)
    perc_profits_meta, ind_profits_meta, accuracy_meta, p_value_meta, active_meta = execute_trading_strategy(val_outputs, val_y, val_perc_price_changes, val_perc_spreads, symbol)
    perc_profits_pred, ind_profits_pred, accuracy_pred, _, active_pred = execute_trading_strategy(val_ensemble_outputs, val_y, val_perc_price_changes, val_perc_spreads, symbol)

    if asset_class in ['forex', 'commodities_and_indices']:
        sharpe_multiplier = np.sqrt(252*24*60/int(timeframe))
    elif asset_class == 'crypto':
        sharpe_multiplier = np.sqrt(365*24*60/int(timeframe))
    elif asset_class in ['etfs', 'stocks', 'treasuries']:
        sharpe_multiplier = np.sqrt(252*6.5*60/int(timeframe))

    mean_return = np.mean(np.array(ind_profits))
    std_return = np.std(np.array(ind_profits))
    mean_return_meta = np.mean(np.array(ind_profits_meta))
    std_return_meta = np.std(np.array(ind_profits_meta))
    mean_return_pred = np.mean(np.array(ind_profits_pred))
    std_return_pred = np.std(np.array(ind_profits_pred))

    sharpe_ratio = ((mean_return / std_return) if std_return != 0 else 0)* sharpe_multiplier
    sharpe_ratio_meta = ((mean_return_meta / std_return_meta) if std_return_meta != 0 else 0)* sharpe_multiplier
    sharpe_ratio_pred = ((mean_return_pred / std_return_pred) if std_return_pred != 0 else 0)* sharpe_multiplier

    image = plot_strategy_results(
        price_changes=val_perc_price_changes,
        spreads=val_perc_spreads,
        profits=perc_profits,
        profits_meta=perc_profits_meta,
        profits_pred=perc_profits_pred,
        accuracy=accuracy,
        accuracy_meta=accuracy_meta,
        accuracy_pred=accuracy_pred,
        sharpe=sharpe_ratio,
        sharpe_meta=sharpe_ratio_meta,
        sharpe_pred=sharpe_ratio_pred,
        active=active,
        active_meta=active_meta,
        active_pred=active_pred,
        outputs=final_outputs,
        symbol=symbol,
        timeframe=timeframe,
        run=True,
    )

    run.log({
        "MinuteReturn": mean_return/int(timeframe),
        "SharpeRatio": sharpe_ratio,
        "Accuracy": accuracy,
        "p-value": p_value,
        "Active": active,
        "MinuteReturn_Meta": np.mean(np.array(ind_profits_meta))/int(timeframe),
        "SharpeRatio_Meta": sharpe_ratio_meta,
        "Accuracy_Meta": accuracy_meta,
        "p-value_Meta": p_value_meta,
        "Active_Meta": active_meta,
        "image": image,

    })
    run.finish()

    return -mean_return/int(timeframe)

def create_hpo(project='BTCUSD-5'):
    conf_dict = dict(num_iteration=0,
                     initial_random=750)

    configuration_space_basic["dataset"] = [project]
    tuner = Tuner(param_dict=configuration_space_basic,
                  objective=train_val_model,
                  conf_dict=conf_dict)
    tuner.minimize()
    error_runs = sum(1 for result in tuner.results if result == 0)
    if error_runs > 50:
        print(f"Dataset {project} skipped due to {error_runs} error runs.")
    return error_runs

def full_hpo(dataset_direc, only=None):
    """Run meta-model HPO for every asset in ``dataset_direc``.

    Parameters
    ----------
    dataset_direc : dict[str, list[str]]
        Output of :func:`helpers.data_dictionary.gen_dataset_direc`.
    only : str | None
        If given, restrict the run to a single ``<SYMBOL>-<TF>`` dataset
        (useful for debugging or partial re-runs).
    """
    for asset_class in dataset_direc:
        for dataset in dataset_direc[asset_class]:
            if only is not None and dataset != only:
                continue
            error_count = create_hpo(project=dataset)
            if error_count > 50:
                print(f"Skipping dataset {dataset} because it had {error_count} error runs.")
                continue
            time.sleep(10)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run meta-model HPO for all assets.")
    parser.add_argument("--dataset", default="custom",
                        help="Name of the asset config (see asset_configs/assets_<name>.json).")
    parser.add_argument("--only", default=None,
                        help="Optional <SYMBOL>-<TF> filter, e.g. BTCUSD-60.")
    args = parser.parse_args()
    full_hpo(gen_dataset_direc(name=args.dataset), only=args.only)