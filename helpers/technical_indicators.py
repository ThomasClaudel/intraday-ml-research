"""
Technical indicators for financial time series analysis.

This module implements advanced technical indicators for trading signals including:
- Moving averages: HMA (Hull), DEMA (Double Exponential), TEMA (Triple Exponential),
  TRIMA (Triangular), T3 (Tillson's)
- Adaptive indicators: MAMA/FAMA (MESA Adaptive Moving Average)
- Trend and momentum indicators using Hilbert Transform
- Time-based features for cyclical pattern detection
All indicators are optimized for efficient computation on price and volume data.
"""

import numpy as np
import pandas as pd
import ta

def calculate_hma(data, period):
    half_length = int(period / 2)
    sqrt_length = int(np.sqrt(period))
    wmaf = ta.trend.wma_indicator(data, window=half_length)
    wma2f = ta.trend.wma_indicator(data, window=period)
    raw_hma = 2 * wmaf - wma2f
    hma = ta.trend.wma_indicator(raw_hma, window=sqrt_length)
    return hma

def calculate_dema(data, period):
    ema1 = ta.trend.ema_indicator(data, window=period)
    ema2 = ta.trend.ema_indicator(ema1, window=period)
    dema = 2 * ema1 - ema2
    return dema

def calculate_tema(data, period):
    ema1 = ta.trend.ema_indicator(data, window=period)
    ema2 = ta.trend.ema_indicator(ema1, window=period)
    ema3 = ta.trend.ema_indicator(ema2, window=period)
    tema = 3 * (ema1 - ema2) + ema3
    return tema

def calculate_trima(data, period):
    return data.rolling(window=period).mean().rolling(window=period).mean()

def calculate_t3(data, period, volume_factor=0.7):
    e1 = ta.trend.ema_indicator(data, window=period)
    e2 = ta.trend.ema_indicator(e1, window=period)
    e3 = ta.trend.ema_indicator(e2, window=period)
    e4 = ta.trend.ema_indicator(e3, window=period)
    e5 = ta.trend.ema_indicator(e4, window=period)
    e6 = ta.trend.ema_indicator(e5, window=period)

    c1 = -volume_factor * volume_factor * volume_factor
    c2 = 3 * volume_factor * volume_factor + 3 * volume_factor * volume_factor * volume_factor
    c3 = -6 * volume_factor * volume_factor - 3 * volume_factor - 3 * volume_factor * volume_factor * volume_factor
    c4 = 1 + 3 * volume_factor + volume_factor * volume_factor * volume_factor + 3 * volume_factor * volume_factor

    t3 = c1 * e6 + c2 * e5 + c3 * e4 + c4 * e3
    return t3

def calculate_mama(data, fast_limit=0.5, slow_limit=0.05):
    # Pull out raw values & remember the index
    prices = data.to_numpy()
    idx    = data.index
    n      = len(prices)
    
    # Allocate everything as numpy arrays
    mama        = np.zeros(n)
    fama        = np.zeros(n)
    phase       = np.zeros(n)
    delta_phase = np.zeros(n)
    smooth      = np.zeros(n)
    detrender   = np.zeros(n)
    q1          = np.zeros(n)
    i1          = np.zeros(n)
    jI          = np.zeros(n)
    jQ          = np.zeros(n)
    re          = np.zeros(n)
    im          = np.zeros(n)
    period      = np.zeros(n)
    sp          = np.zeros(n)
    q2          = np.zeros(n)
    i2          = np.zeros(n)

    rad2Deg      = 180.0 / np.pi
    constDeg2Rad = np.pi   / 180.0
    lookback     = 6   # need at least 6 past points for the filters below

    for i in range(lookback, n):
        # smoothing window
        smooth[i] = (4*prices[i] + 3*prices[i-1] + 2*prices[i-2] + prices[i-3]) / 10
        
        # Hilbert Transform approximations
        detrender[i] = (
            0.0962 * smooth[i]
          + 0.5769 * smooth[i-2]
          - 0.5769 * smooth[i-4]
          - 0.0962 * smooth[i-6]
        ) * (0.075 * period[i-1] + 0.54)

        q1[i] = (
            0.0962 * detrender[i]
          + 0.5769 * detrender[i-2]
          - 0.5769 * detrender[i-4]
          - 0.0962 * detrender[i-6]
        ) * (0.075 * period[i-1] + 0.54)

        i1[i] = detrender[i-3]

        jI[i] = (
            0.0962 * i1[i]
          + 0.5769 * i1[i-2]
          - 0.5769 * i1[i-4]
          - 0.0962 * i1[i-6]
        ) * (0.075 * period[i-1] + 0.54)

        jQ[i] = (
            0.0962 * q1[i]
          + 0.5769 * q1[i-2]
          - 0.5769 * q1[i-4]
          - 0.0962 * q1[i-6]
        ) * (0.075 * period[i-1] + 0.54)

        i2[i] = i1[i] - jQ[i]
        q2[i] = q1[i] + jI[i]

        re[i] = i2[i]*i2[i-1] + q2[i]*q2[i-1]
        im[i] = i2[i]*q2[i-1] - q2[i]*i2[i-1]

        # phase period
        if re[i] != 0 and im[i] != 0:
            period[i] = 360.0 / (np.arctan(im[i]/re[i]) * rad2Deg)
        else:
            period[i] = period[i-1]

        # constrain & smooth period
        period[i] = np.clip(period[i], 6, 50)
        period[i] = 0.2*period[i] + 0.8*period[i-1]

        sp[i] = 0.33*period[i] + 0.67*sp[i-1]

        # delta phase & alpha
        delta_phase[i] = np.arctan(q1[i]/i1[i]) * rad2Deg
        delta_phase[i] = max(delta_phase[i], 1)

        alpha = fast_limit / delta_phase[i]

        # MAMA/FAMA recursion
        mama[i] = alpha*prices[i] + (1-alpha)*mama[i-1]
        fama[i] = 0.5*alpha*mama[i] + (1-0.5*alpha)*fama[i-1]

    # wrap back into pandas Series with the original index
    return pd.Series(mama, index=idx), pd.Series(fama, index=idx)

def ulcer_index(data, window):
    max_price = data.rolling(window, min_periods=1).max()
    drawdown = ((data - max_price) / max_price) * 100
    ulcer_index = np.sqrt((drawdown ** 2).rolling(window, min_periods=1).mean())
    return ulcer_index

def stochastic_oscillator_ema(high, low, close, lookback_period=14, smooth_k=3, smooth_d=3):
    df = pd.DataFrame({'high': high, 'low': low, 'close': close})
    df['Lowest_Low'] = df['low'].rolling(window=lookback_period).min()
    df['Highest_High'] = df['high'].rolling(window=lookback_period).max()
    df['%K'] = ((df['close'] - df['Lowest_Low']) / (df['Highest_High'] - df['Lowest_Low'])) * 100
    df['Smoothed_%K'] = df['%K'].ewm(span=smooth_k, adjust=False).mean()
    df['%D'] = df['Smoothed_%K'].ewm(span=smooth_d, adjust=False).mean()
    return df['Smoothed_%K'], df['%D']

def calculate_cmo(close, window=14):
    delta  = close.diff()
    gains  = delta.clip(lower=0)
    losses = -delta.clip(upper=0)

    sum_gains  = gains.rolling(window=window, min_periods=1).sum()
    sum_losses = losses.rolling(window=window, min_periods=1).sum()

    # 3) final CMO
    return 100 * (sum_gains - sum_losses) / (sum_gains + sum_losses)

def calculate_co(high, low, close, volume, window1=3, window2=10):
    adl_1 = ta.volume.AccDistIndexIndicator(high=high,low=low,close=close,volume=volume).acc_dist_index()
    fast_ema = ta.trend.ema_indicator(adl_1, window=window1)
    slow_ema = ta.trend.ema_indicator(adl_1, window=window2)
    return fast_ema - slow_ema

def calculate_apo(close, window1=12, window2=26):
    fast_ema = ta.trend.ema_indicator(close, window=window1)
    slow_ema = ta.trend.ema_indicator(close, window=window2)
    return fast_ema - slow_ema

def calculate_env(close, window=20, percentage=0.02):
    sma = close.rolling(window=window).mean()
    envelope_high = sma * (1 + percentage)
    envelope_low = sma * (1 - percentage)
    return envelope_high, envelope_low

def calculate_adxr(high, low, close, window=14):
    adx_ = ta.trend.ADXIndicator(high=high, low=low, close=close, window=window)
    adxr = (adx_.adx() + adx_.adx().shift(window)) / 2
    return adxr

def calculate_lrs(close, window=14):
    slopes = [0] * window
    for i in range(window, len(close)):
        y = close[i-window:i]
        x = np.arange(window)
        slope, intercept = np.polyfit(x, y, 1)
        slopes.append(slope)
    return pd.Series(slopes, index=close.index)

def calculate_stc(close, fast_period=23, slow_period=50, cycle=10):
    fast_ema = ta.trend.EMAIndicator(close, window=fast_period).ema_indicator()
    slow_ema = ta.trend.EMAIndicator(close, window=slow_period).ema_indicator()
    macd_line = fast_ema - slow_ema
    min_macd = macd_line.rolling(window=cycle).min()
    max_macd = macd_line.rolling(window=cycle).max()
    k_line = 100 * ((macd_line - min_macd) / (max_macd - min_macd))
    d_line = k_line.ewm(span=cycle, adjust=False).mean()
    stc = d_line.ewm(span=cycle, adjust=False).mean()
    return stc

def calculate_bbi(close, short_window=20, long_window=50):
    short_ma = close.rolling(window=short_window).mean()
    long_ma = close.rolling(window=long_window).mean()
    bull_bear = short_ma - long_ma
    return bull_bear

def calculate_ado(high, low, close, volume, fast_window=3, slow_window=10):
    ad_line = ta.volume.AccDistIndexIndicator(high=high, low=low, close=close, volume=volume).acc_dist_index()
    fast_ema = ta.trend.EMAIndicator(ad_line, window=fast_window).ema_indicator()
    slow_ema = ta.trend.EMAIndicator(ad_line, window=slow_window).ema_indicator()
    ad_oscillator = fast_ema - slow_ema
    return ad_oscillator

def calculate_vpt(close, volume):
    prices = close.to_numpy()
    vols   = volume.to_numpy()
    n      = len(prices)
    
    vpt_arr = np.zeros(n, dtype=float)
    
    for i in range(1, n):
        if prices[i-1] == 0:
            change = 0.0
        else:
            change = ((prices[i] - prices[i-1]) / prices[i-1]) * vols[i]
        vpt_arr[i] = vpt_arr[i-1] + change
    
    return pd.Series(vpt_arr, index=close.index)

def calculate_wvad(high, low, close, volume):
    wvad = ((close - low) - (high - close)) / (high - low) * volume
    return wvad.cumsum()

def calculate_dpo(close, window=20):
    sma = close.rolling(window=window).mean()
    dpo = close.shift(int(window / 2 + 1)) - sma
    return dpo

def calculate_smi(high, low, close, period=14, k_smooth=3, d_smooth=3):
    midpoint = (high + low) / 2
    hl_range = high - low
    close_deviation = close - midpoint
    smoothed_close_deviation = close_deviation.rolling(window=k_smooth).mean()
    smoothed_range = hl_range.rolling(window=k_smooth).mean()
    smi = 100 * (smoothed_close_deviation / (smoothed_range / 2))
    smi_k = smi.rolling(window=k_smooth).mean()
    smi_d = smi_k.rolling(window=d_smooth).mean()
    return smi, smi_k, smi_d

def calculate_bbp(high, low, close, window=12):
    ema = ta.trend.EMAIndicator(close, window=window).ema_indicator()
    bull_power = high - ema
    bear_power = low - ema
    return bull_power, bear_power

def calculate_bias(close, window=20):
    sma = close.rolling(window=window).mean()
    bias = (close - sma) / sma * 100
    return bias

def calculate_bop(open_price, high, low, close):
    bop = (close - open_price) / (high - low)
    return bop

def calculate_rsv(high, low, close, window=14):
    highest_high = high.rolling(window=window).max()
    lowest_low = low.rolling(window=window).min()
    rsv = (close - lowest_low) / (highest_high - lowest_low) * 100
    return rsv

def calculate_di(close, window=14):
    sma = close.rolling(window=window).mean()
    disparity_index = ((close - sma) / sma) * 100
    return disparity_index

def calculate_psy(close, window=12):
    up_days = close.diff() > 0
    psychological_line = up_days.rolling(window=window).sum() / window * 100
    return psychological_line

def calculate_pfe(close, window=10):
    distance = np.sqrt((close.diff(window)**2) + (window**2))
    efficiency_ratio = distance / close.diff().abs().rolling(window=window).sum()
    pfe = 100 * np.sign(close.diff(window)) * efficiency_ratio
    return pfe

def calculate_dmx(close, window=14):
    change = close.diff()
    avg_gain = change.where(change > 0, 0).rolling(window=window).mean()
    avg_loss = -change.where(change < 0, 0).rolling(window=window).mean()
    rs = avg_gain / avg_loss
    dmi = 100 - (100 / (1 + rs))
    return dmi

def calculate_wmi(high, low, close, open_price):
    upper_wick = high - np.maximum(close, open_price)
    lower_wick = np.minimum(close, open_price) - low
    wick_momentum = (upper_wick + lower_wick) / (high - low)
    return wick_momentum


def calculate_time_features(time_series):
    ts_m = np.sin(2 * np.pi * (time_series.dt.minute / 60))
    ts_h = np.sin(2 * np.pi * (time_series.dt.hour / 24))
    ts_d = np.sin(2 * np.pi * (time_series.dt.dayofweek / 7))
    tn_m = time_series.dt.minute / 60
    tn_h = time_series.dt.hour / 24
    tn_d = time_series.dt.dayofweek / 7
    return ts_m, ts_h, ts_d, tn_m, tn_h, tn_d

def calculate_price_features(df):
    typp = (df['high'] + df['low'] + df['close']) / 3
    wclp = (df['high'] + df['low'] + 2 * df['close']) / 4
    medp = (df['high'] + df['low']) / 2
    avgp = (df['open'] + df['high'] + df['low'] + df['close']) / 4
    midp = (df['close'].rolling(window=14).max() + df['close'].rolling(window=14).min()) / 2
    hh = df['high'].rolling(window=14).max()
    ll = df['low'].rolling(window=14).min()
    lr = np.log(df['close'] / df['close'].shift(1))
    skew = df['close'].rolling(window=30).skew()
    kurt = df['close'].rolling(window=30).kurt()
    return typp, wclp, medp, avgp, midp, hh, ll, lr, skew, kurt

def calculate_volatility_flags(close, bb_upper, bb_lower):
    vb_u = close > bb_upper
    vb_l = close > bb_lower
    return vb_u, vb_l

def calculate_label(close, meta_model=False):
    next_close = close.shift(-1)
    if meta_model:
        label = (next_close - close) / close
    else:
        label = (next_close > close).astype(int)
    return label


def calculate_required_accuracy(price_changes, spreads):
    return np.where(
        price_changes == 0,
        0.5,
        0.5 * (1 + spreads / price_changes)
    )