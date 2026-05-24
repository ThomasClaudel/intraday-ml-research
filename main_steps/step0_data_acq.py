

"""
STEP 0: Data Acquisition and Feature Engineering

This script handles data collection from brokers (MetaTrader 5 or local CSV files) and 
generates comprehensive technical indicators for trading analysis. It:
- Loads historical OHLCV price data for multiple assets and timeframes
- Computes 100+ technical indicators (moving averages, oscillators, volatility, volume)
- Creates time-based features and labels for price movement prediction
- Normalizes data and splits into train/validation/test sets
- Saves processed data as numpy arrays for downstream modeling
"""


import pandas as pd
import numpy as np
import ta
import json
from helpers.technical_indicators import *
from helpers.data_dictionary import gen_dataset_direc
import warnings
from sklearn.preprocessing import StandardScaler
import os
import time
import re

warnings.filterwarnings("ignore", category=RuntimeWarning, message="divide by zero encountered in scalar divide")
warnings.filterwarnings("ignore", category=pd.errors.PerformanceWarning)

MT5_ON = False
if MT5_ON:
    import MetaTrader5 as mt5

def _read_and_normalize(path, max_bars):
    df = pd.read_csv(path, sep=None, engine='python')
    
    df.columns = [re.sub(r'[<>]', '', col).strip().lower() for col in df.columns]
    
    if 'date' in df.columns and 'time' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['time']):
        df['time'] = pd.to_datetime(
            df['date'] + ' ' + df['time'],
            format='%Y.%m.%d %H:%M:%S'
        )
        df.drop(columns=['date'], inplace=True)
    
    elif 'time' in df.columns and not pd.api.types.is_datetime64_any_dtype(df['time']):
        df['time'] = pd.to_datetime(df['time'])
    
    else:
        raise ValueError(f"No parsable 'time' column in {path!r}. Found: {df.columns.tolist()}")
    
    df = df.sort_values('time')
    return df.tail(max_bars) if max_bars else df



def get_local_data(
    symbol,
    timeframe,
    broker,
    base_dir='data/broker_data',
    max_bars=False,
    update=False
):
    folder = os.path.join(base_dir, broker)
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{symbol}_{timeframe}.csv")

    print(f"Loading data for {symbol} on timeframe {timeframe} from {path}")

    if os.path.exists(path) and not update:
        return _read_and_normalize(path, max_bars)

    rates = mt5.copy_rates_from_pos(symbol, timeframe, 0, 10**9)
    df = pd.DataFrame(rates)
    if df.empty:
        return None
    df['time'] = pd.to_datetime(df['time'], unit='s')
    df = df.iloc[:, :-2].sort_values('time')

    if os.path.exists(path):
        existing = _read_and_normalize(path, max_bars=False)
        last_time = existing['time'].iloc[-1]
        first_time = df['time'].iloc[0]
        bar_secs  = int(timeframe) * 60

        if first_time > last_time + pd.Timedelta(seconds=bar_secs):
            df.to_csv(path, index=False)
        else:
            to_append = df[df['time'] > last_time]
            if not to_append.empty:
                to_append.to_csv(path, mode='a', header=False, index=False)
    else:
        df.to_csv(path, index=False)

    return _read_and_normalize(path, max_bars)


def compute_features(df):
    df['TS_M'], df['TS_H'], df['TS_D'], df['TN_M'], df['TN_H'], df['TN_D'] = calculate_time_features(df['time'])

    df['SMA_1'] = ta.trend.sma_indicator(df['close'], window=10)
    df['SMA_2'] = ta.trend.sma_indicator(df['close'], window=25)
    df['SMA_3'] = ta.trend.sma_indicator(df['close'], window=75)
    df['EMA_1'] = ta.trend.ema_indicator(df['close'], window=10)
    df['EMA_2'] = ta.trend.ema_indicator(df['close'], window=25)
    df['EMA_3'] = ta.trend.ema_indicator(df['close'], window=75)
    df['WMA_1'] = ta.trend.wma_indicator(df['close'], window=25)
    df['HMA_1'] = calculate_hma(df['close'], 25)
    df['DEMA_1'] = calculate_dema(df['close'], 25)
    df['TEMA_1'] = calculate_tema(df['close'], 25)
    df['TRIMA_1'] = calculate_trima(df['close'], 25)
    df['KAMA_1'] = ta.momentum.kama(df['close'], window=10)
    df['T3_1'] = calculate_t3(df['close'], 25)
    df['MAMA_M_1'], df['MAMA_F_1'] = calculate_mama(df['close'])

    bb_1 = ta.volatility.BollingerBands(close=df['close'], window=20, window_dev=2)
    df['BB_U_1'] = bb_1.bollinger_hband()
    df['BB_L_1'] = bb_1.bollinger_lband()
    bb_2 = ta.volatility.BollingerBands(close=df['close'], window=50, window_dev=2)
    df['BB_U_2'] = bb_2.bollinger_hband()
    df['BB_L_2'] = bb_2.bollinger_lband()
    atr_1 = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=10)
    df['ATR_1'] = atr_1.average_true_range()
    atr_2 = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=20)
    df['ATR_2'] = atr_2.average_true_range()
    keltner_1 = ta.volatility.KeltnerChannel(high=df['high'], low=df['low'], close=df['close'], window=20)
    df['KC_U_1'] = keltner_1.keltner_channel_hband()
    df['KC_L_1'] = keltner_1.keltner_channel_lband()
    donchian_1 = ta.volatility.DonchianChannel(high=df['high'], low=df['low'], close=df['close'], window=20)
    df['DC_U_1'] = donchian_1.donchian_channel_hband()
    df['DC_L_1'] = donchian_1.donchian_channel_lband()
    df['DC_M_1'] = donchian_1.donchian_channel_mband()
    atr_n = ta.volatility.AverageTrueRange(high=df['high'], low=df['low'], close=df['close'], window=14)
    df['NATR_1'] = atr_n.average_true_range() / df['close']
    df['UI_1'] = ulcer_index(df['close'], window=14)
    df['VB_U_1'], df['VB_L_1'] = calculate_volatility_flags(df['close'], df['BB_U_1'], df['BB_L_1'])

    stochastic_1 = ta.momentum.StochasticOscillator(high=df['high'], low=df['low'], close=df['close'], window=14, smooth_window=3)
    df['SO_K_1'], df['SO_D_1'] = stochastic_1.stoch(), stochastic_1.stoch_signal()
    df['SO_K_2'], df['SO_D_2'] = stochastic_oscillator_ema(df['high'], df['low'], df['close'])
    cci_1 = ta.trend.CCIIndicator(high=df['high'], low=df['low'], close=df['close'], window=20, constant=0.015)
    df['CCI_1'] = cci_1.cci()
    uo_1 = ta.momentum.UltimateOscillator(high=df['high'], low=df['low'], close=df['close'], window1=7, window2=14, window3=28)
    df['UO_1'] = uo_1.ultimate_oscillator()
    ao_1 = ta.trend.AroonIndicator(high=df['high'], low=df['low'], window=25)
    df['AO_1'] = ao_1.aroon_indicator()
    df['CMO_1'] = calculate_cmo(close=df['close'])
    df['CO_1'] = calculate_co(high=df['high'], low=df['low'], close=df['close'], volume=df['tickvol'])
    df['APO_1'] = calculate_apo(close=df['close'])

    macd_1 = ta.trend.MACD(close=df['close'], window_slow=26, window_fast=12, window_sign=9)
    df['MACD_M_1'], df['MACD_S_1'], df['MACD_H_1']  = macd_1.macd(), macd_1.macd_signal(), macd_1.macd_diff()
    adx_1 = ta.trend.ADXIndicator(high=df['high'], low=df['low'], close=df['close'], window=10)
    df['ADX_L_1'], df['ADX_P_1'], df['ADX_N_1']  = adx_1.adx(), adx_1.adx_pos(), adx_1.adx_neg()
    adx_2 = ta.trend.ADXIndicator(high=df['high'], low=df['low'], close=df['close'], window=20)
    df['ADX_L_2'], df['ADX_P_2'], df['ADX_N_2']  = adx_2.adx(), adx_2.adx_pos(), adx_2.adx_neg()
    sar_indicator = ta.trend.PSARIndicator(high=df['high'], low=df['low'], close=df['close'], step=0.02, max_step=0.2)
    df['SAR_1'] = sar_indicator.psar()
    ichimoku_1 = ta.trend.IchimokuIndicator(high=df['high'], low=df['low'], window1=9, window2=26, window3=52)
    df['IC_SA_1'], df['IC_SB_1'], df['IC_BL_1'], df['IC_CL_1'] = ichimoku_1.ichimoku_a(), ichimoku_1.ichimoku_b(), ichimoku_1.ichimoku_base_line(), ichimoku_1.ichimoku_conversion_line()
    aroon_1 = ta.trend.AroonIndicator(high=df['high'], low=df['low'], window=25)
    df['A_U_1'], df['A_D_1'] = aroon_1.aroon_up(), aroon_1.aroon_down()
    df['ENV_U_1'], df['ENV_L_1'] = calculate_env(df['close'], window=20, percentage=0.02)
    df['ADXR_1'] = calculate_adxr(high=df['high'], low=df['low'], close=df['close'], window=14)
    vi_1 = ta.trend.VortexIndicator(high=df['high'], low=df['low'], close=df['close'], window=14)
    df['VI_P_1'], df['VI_N_1'] = vi_1.vortex_indicator_pos(), vi_1.vortex_indicator_neg()
    ppo_1 = ta.momentum.PercentagePriceOscillator(close=df['close'], window_slow=26, window_fast=12, window_sign=9)
    df['PPO_L_1'], df['PPO_S_1'], df['PPO_H_1'] = ppo_1.ppo(), ppo_1.ppo_signal(), ppo_1.ppo_hist()
    df['LinReg_Slope'] = calculate_lrs(close=df['close'], window=14)
    df['STC_1'] = calculate_stc(close=df['close'])
    df['BBI_1'] = calculate_bbi(close=df['close'])

    df['V'] = df['tickvol']
    obv_indicator = ta.volume.OnBalanceVolumeIndicator(close=df['close'], volume=df['tickvol'])
    df['OBV'] = obv_indicator.on_balance_volume()
    mfi_1 = ta.volume.MFIIndicator(high=df['high'], low=df['low'], close=df['close'], volume=df['tickvol'], window=10)
    df['MFI_1'] = mfi_1.money_flow_index()
    mfi_2 = ta.volume.MFIIndicator(high=df['high'], low=df['low'], close=df['close'], volume=df['tickvol'], window=20)
    df['MFI_2'] = mfi_2.money_flow_index()
    adl = ta.volume.AccDistIndexIndicator(high=df['high'], low=df['low'], close=df['close'], volume=df['tickvol'])
    df['ADL'] = adl.acc_dist_index()
    cmf_1 = ta.volume.ChaikinMoneyFlowIndicator(high=df['high'], low=df['low'], close=df['close'], volume=df['tickvol'], window=10)
    df['CMF_1'] = cmf_1.chaikin_money_flow()
    cmf_2 = ta.volume.ChaikinMoneyFlowIndicator(high=df['high'], low=df['low'], close=df['close'], volume=df['tickvol'], window=20)
    df['CMF_2'] = cmf_2.chaikin_money_flow()
    df['ADO_1'] = calculate_ado(df['high'], df['low'], df['close'], df['tickvol'])
    df['VPT'] = calculate_vpt(df['close'], df['tickvol'])
    df['WVAD'] = calculate_wvad(df['high'], df['low'], df['close'], df['tickvol'])
    
    rsi_1 = ta.momentum.RSIIndicator(close=df['close'], window=10)
    df['RSI_1'] = rsi_1.rsi()
    rsi_2 = ta.momentum.RSIIndicator(close=df['close'], window=20)
    df['RSI_2'] = rsi_2.rsi()
    wr_1 = ta.momentum.WilliamsRIndicator(high=df['high'], low=df['low'], close=df['close'], lbp=14)
    df['WR_1'] = wr_1.williams_r()
    wr_2 = ta.momentum.WilliamsRIndicator(high=df['high'], low=df['low'], close=df['close'], lbp=28)
    df['WR_2'] = wr_2.williams_r()
    roc_1 = ta.momentum.ROCIndicator(close=df['close'], window=6)
    df['ROC_1'] = roc_1.roc()
    roc_2 = ta.momentum.ROCIndicator(close=df['close'], window=12)
    df['ROC_2'] = roc_2.roc()
    roc_3 = ta.momentum.ROCIndicator(close=df['close'], window=20)
    df['ROC_3'] = roc_3.roc()
    srsi_1 = ta.momentum.StochRSIIndicator(close=df['close'], window=14, smooth1=3, smooth2=3)
    df['SRSI_L_1'] = srsi_1.stochrsi()
    df['SRSI_K_1'] = srsi_1.stochrsi_k()
    df['SRSI_D_1'] = srsi_1.stochrsi_d()
    df['DPO_1'] = calculate_dpo(df['close'], window=20)
    df['SMI_L_1'], df['SMI_K_1'], df['SMI_D_1'] = calculate_smi(df['high'], df['low'], df['close'])
    tsi_1 = ta.momentum.TSIIndicator(close=df['close'], window_slow=25, window_fast=13)
    df['TSI_1'] = tsi_1.tsi()
    df['BBP_BU_1'], df['BBP_BE_1'] = calculate_bbp(df['high'], df['low'], df['close'], window=12)
    df['B_1'] = calculate_bias(df['close'], window=20)
    df['BOP'] = calculate_bop(df['open'], df['high'], df['low'], df['close'])
    df['RSV_1'] = calculate_rsv(df['high'], df['low'], df['close'], window=14)
    df['DI_1'] = calculate_di(df['close'], window=14)
    df['PSY_1'] = calculate_psy(df['close'], window=12)
    df['PFE_1'] = calculate_pfe(df['close'], window=10)
    df['DMX_1'] = calculate_dmx(df['close'], window=14)
    df['WMI_1'] = calculate_wmi(df['high'], df['low'], df['close'], df['open'])
    
    df['TYPP'], df['WCLP'], df['MEDP'], df['AVGP'], df['MIDP_1'], df['HH_1'], df['LL_1'], df['LR'], df['S_1'], df['K_1'] = calculate_price_features(df)
    
    df['label'] = calculate_label(df['close'])
    df['next_change'] = calculate_label(df['close'], meta_model=True)

    df.dropna(inplace=True)
    label_data = df['label']
    weight_data = df['next_change'].abs()
    df.drop(columns=['label', 'next_change'], inplace=True)
    
    return df, label_data, weight_data


def create_profit_set(df_input, label_data_input):
    df_set = df_input.copy()
    label_set = label_data_input.copy()

    df_set = df_set.rename(columns={'time': 'datetime'})
    df_set.set_index('datetime', inplace=True)

    label_set.index = df_set.index

    profit_set = df_set[['open', 'high', 'low', 'close', 'tickvol', 'vol', 'spread']].copy()
    profit_set['next_change'] = (df_set['close'].shift(-1) - df_set['close']) / df_set['close']
    profit_set['label']       = label_set

    profit_set.dropna(subset=['next_change'], inplace=True)

    df_set    = df_set.loc[profit_set.index]
    label_set = label_set.loc[profit_set.index]

    df_set.reset_index(drop=True, inplace=True)
    input_data_set = df_set.drop(columns=['time'], errors='ignore')

    profit_set = (
        profit_set
        .reset_index()
        .rename(columns={'datetime': 'time'})
    )

    return profit_set, input_data_set, label_set


def split_datasets(df_full, label_data_full, weight_data_full):

    split_index_1 = int(len(df_full) * 0.89)
    train_df = df_full.iloc[:split_index_1].copy()
    train_labels = label_data_full.iloc[:split_index_1].copy()
    train_weights = weight_data_full.iloc[:split_index_1].copy()

    test_df = df_full.iloc[split_index_1:].copy()
    test_labels = label_data_full.iloc[split_index_1:].copy()

    split_index_2 = int(len(train_df) * 0.76)
    real_train_df = train_df.iloc[:split_index_2].copy()
    real_train_labels = train_labels.iloc[:split_index_2].copy()
    real_train_weights = train_weights.iloc[:split_index_2].copy()

    val_df = train_df.iloc[split_index_2:].copy()
    val_labels = train_labels.iloc[split_index_2:].copy()

    return real_train_df, real_train_labels, real_train_weights, val_df, val_labels, test_df, test_labels


def normalize_split_and_save(
    input_data_train,
    label_data_train,
    weight_data_train,
    input_data_val,
    label_data_val,
    weight_data_val,
    input_data_test,
    label_data_test,
    weight_data_test,
    symbol,
    timeframe,
    asset_class,
    profit_test,
    profit_validation,
    timestamp,
    broker
):

    folder_path = f'data/processed_data/{broker}/'
    os.makedirs(folder_path, exist_ok=True)

    column_names = input_data_train.columns.tolist()

    with open(f'{folder_path}column_names_{timestamp}.json', 'w') as f:
        json.dump(column_names, f)

    X_train_orig = input_data_train.copy()
    y_train_orig = label_data_train.copy()
    w_train_orig = weight_data_train.copy()

    X_val_orig = input_data_val.copy()
    y_val_orig = label_data_val.copy()
    w_val_orig = weight_data_val.copy()

    X_test_orig = input_data_test.copy()
    y_test_orig = label_data_test.copy()
    w_test_orig = weight_data_test.copy()

    scaler = StandardScaler()
    scaler.fit(X_train_orig)
    X_train_scaled = scaler.transform(X_train_orig)
    X_val_scaled   = scaler.transform(X_val_orig)
    X_test_scaled  = scaler.transform(X_test_orig)

    y_train = y_train_orig.to_numpy()
    y_val   = y_val_orig.to_numpy()
    y_test  = y_test_orig.to_numpy()

    w_train = w_train_orig.to_numpy()
    w_val   = w_val_orig.to_numpy()
    w_test  = w_test_orig.to_numpy()

    intial_full_folder_path = f'{folder_path}{symbol}_{timeframe}'

    np.save(f'{intial_full_folder_path}_X_train_{timestamp}.npy', X_train_scaled)
    np.save(f'{intial_full_folder_path}_y_train_{timestamp}.npy', y_train)
    np.save(f'{intial_full_folder_path}_w_train_{timestamp}.npy', w_train)

    np.save(f'{intial_full_folder_path}_X_val_{timestamp}.npy', X_val_scaled)
    np.save(f'{intial_full_folder_path}_y_val_{timestamp}.npy', y_val)
    np.save(f'{intial_full_folder_path}_w_val_{timestamp}.npy', w_val)

    np.save(f'{intial_full_folder_path}_X_test_{timestamp}.npy', X_test_scaled)
    np.save(f'{intial_full_folder_path}_y_test_{timestamp}.npy', y_test)
    np.save(f'{intial_full_folder_path}_w_test_{timestamp}.npy', w_test)

    profit_test.to_csv(f'{intial_full_folder_path}_profit_test_raw_{timestamp}.csv', index=False)
    profit_validation.to_csv(f'{intial_full_folder_path}_profit_val_raw_{timestamp}.csv', index=False)


def process_symbol_timeframe(symbol, timeframe, asset_class, timestamp, broker, max_bars=30000):

    df_full = get_local_data(symbol, timeframe, broker, max_bars=max_bars)

    if df_full is None:
        return None
    df_full, label_data_full, weight_data_full = compute_features(df_full)

    real_train_df, real_train_labels, real_train_weights, val_df, val_labels, test_df, test_labels = split_datasets(df_full, label_data_full, weight_data_full)
    profit_test, input_data_test, label_data_test = create_profit_set(test_df, test_labels)
    profit_validation, input_data_val, label_data_val = create_profit_set(val_df, val_labels)
    
    weight_data_val = profit_validation['next_change'].copy()
    weight_data_test = profit_test['next_change'].copy()

    real_train_df.reset_index(drop=True, inplace=True)
    input_data_train = real_train_df.drop(columns=['time'], errors='ignore')
    label_data_train = real_train_labels.copy()
    weight_data_train = real_train_weights.copy()

    normalize_split_and_save(
        input_data_train,
        label_data_train,
        weight_data_train,
        input_data_val,
        label_data_val,
        weight_data_val,
        input_data_test,
        label_data_test,
        weight_data_test,
        symbol,
        timeframe,
        asset_class,
        profit_test,
        profit_validation,
        timestamp,
        broker
    )

    return True

def initialize_mt5_connection(broker):
    with open("demo_login_creds.json", "r") as file:
        login_creds = json.load(file)

    if not mt5.initialize(login=int(login_creds[broker]['account_number']), server=login_creds[broker]['server'], password=login_creds[broker]['password']):
        print("initialize() failed, error code =", mt5.last_error())

def main(broker='tickmill', timestamp=int(time.time())):
    if MT5_ON:
        initialize_mt5_connection(broker)
    datasets = gen_dataset_direc(name='custom')
    print(f"Timestamp for saving data: {timestamp}")

    for asset in datasets:
        for symbol_timeframe in datasets[asset]:
            print(f"{asset}: processing {symbol_timeframe.split('-')[0]} for timeframe {symbol_timeframe.split('-')[1]}...")

            if not process_symbol_timeframe(symbol_timeframe.split('-')[0], int(symbol_timeframe.split('-')[1]), asset, timestamp, broker, max_bars=45000):
                print(f"{asset}: skipping {symbol_timeframe.split('-')[0]} {symbol_timeframe.split('-')[1]}...")
                continue
            print(f"{asset}: finished processing {symbol_timeframe.split('-')[0]} for {symbol_timeframe.split('-')[1]}.")
    if MT5_ON:
        mt5.shutdown()

if __name__ == '__main__':
    main()