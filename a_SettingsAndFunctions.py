from tvDatafeed import TvDatafeed, Interval
import pandas as pd
import numpy as np
import os


# Variable settings
TV_USERNAME = 'V_PhucNguyen'
TV_PASSWORD = '@Tcinvest7979#'
TV_EXCHANGE = 'COMEX'
TV_SYMBOL = 'GC1!'
TV_INTERVAL = Interval.in_5_minute
TV_BARS = 2000
LOCAL_PATH = 'D:\\Python Projects\\z_LocalData.csv'

def get_tv_data(symbol=TV_SYMBOL, exchange=TV_EXCHANGE, interval=TV_INTERVAL, n_bars=TV_BARS):
    try:
        tv = TvDatafeed(TV_USERNAME, TV_PASSWORD)
        data = tv.get_hist(symbol=symbol, exchange=exchange, interval=interval, n_bars=n_bars)
        return data if data is not None and not data.empty else None
    except Exception as e:
        print(f"Error: {e}")
        return None

def load_local_data(data_path):
    """Load CSV and apply basic cleaning"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Data loaded: {df.shape}")
    return df

def extract_time_of_day(datetime_series):
    """
    Extract time of day as decimal hours from datetime series or index.

    Examples:
        13:15 -> 13.25
        13:45 -> 13.75
        15:00 -> 15.00
        09:30 -> 9.50

    Args:
        datetime_series: pandas Series or DatetimeIndex

    Returns:
        pandas Series of decimal hours (hour + minute/60)
    """
    # Ensure it's datetime type
    dt = pd.to_datetime(datetime_series)

    # Handle both Series and Index
    if isinstance(dt, pd.DatetimeIndex):
        hour = dt.hour
        minute = dt.minute
    else:
        hour = dt.dt.hour
        minute = dt.dt.minute

    # Convert to decimal: hour + (minute / 60)
    time_decimal = hour + (minute / 60.0)

    return time_decimal

def add_indicators(df):
    """
    Add technical indicators to the dataset:
    - Time of day (decimal hours for session patterns)
    - Heiken Ashi candles
    - MA(20)
    - RSI(13)
    - MA(7) on RSI
    - Swing points analysis (4 most recent swing highs and lows within 300 bars lookback)
    """
    df = df.copy()

    # Time of day feature (use the index if it's datetime, otherwise look for datetime column)
    if isinstance(df.index, pd.DatetimeIndex):
        df['time_of_day'] = extract_time_of_day(df.index)
    elif 'datetime' in df.columns:
        df['time_of_day'] = extract_time_of_day(df['datetime'])
    elif 'time' in df.columns:
        df['time_of_day'] = extract_time_of_day(df['time'])
    else:
        print("Warning: No datetime column found, skipping time_of_day feature")

    # Heiken Ashi
    df['HA_Close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4

    # Calculate HA_Open using iterative method
    ha_open = np.zeros(len(df))
    ha_open[0] = (df['open'].iloc[0] + df['close'].iloc[0]) / 2
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i-1] + df['HA_Close'].iloc[i-1]) / 2
    df['HA_Open'] = ha_open

    df['HA_High'] = df[['high', 'HA_Open', 'HA_Close']].max(axis=1)
    df['HA_Low'] = df[['low', 'HA_Open', 'HA_Close']].min(axis=1)

    # Moving Average (20)
    df['MA_20'] = df['close'].rolling(window=20).mean()

    # RSI (13)
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=13).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=13).mean()
    rs = gain / loss
    df['RSI_13'] = 100 - (100 / (1 + rs))

    # MA(7) on RSI
    df['RSI_MA_7'] = df['RSI_13'].rolling(window=7).mean()

    # SMA on high and low with period 10
    df['SMA_high_10'] = df['high'].rolling(window=10).mean()
    df['SMA_low_10'] = df['low'].rolling(window=10).mean()

    # Candle size ratio
    df['candle_size'] = (df['high'] - df['low']) / (df['SMA_high_10'] - df['SMA_low_10'])

    # Standard deviation from MA(20)
    df['standard_dev'] = df['close'] - df['MA_20']

    # Heiken Ashi trend changes - bars count since bullish/bearish change
    ha_bullish = (df['HA_Close'] > df['HA_Open']).astype(int)

    bars_since_bull = np.zeros(len(df))
    bars_since_bear = np.zeros(len(df))

    current_bull_count = 0
    current_bear_count = 0

    for i in range(len(df)):
        if ha_bullish.iloc[i] == 1:  # Currently bullish
            current_bull_count += 1
            current_bear_count = 0
        else:  # Currently bearish
            current_bear_count += 1
            current_bull_count = 0

        bars_since_bull[i] = current_bull_count
        bars_since_bear[i] = current_bear_count

    df['bars_since_HA_bull'] = bars_since_bull
    df['bars_since_HA_bear'] = bars_since_bear

    # Volume difference from SMA(10)
    # Handle both 'volume' and 'Volume' column names
    volume_col = 'Volume' if 'Volume' in df.columns else 'volume'
    df['SMA_volume_10'] = df[volume_col].rolling(window=10).mean()
    df['vol_diff'] = df[volume_col] - df['SMA_volume_10']

    # Swing points analysis
    df = add_swing_points_analysis(df, lookback=300, swing_period=10)

    return df

def add_swing_points_analysis(df, lookback=300, swing_period=10):
    """
    Add swing points analysis to the dataframe.
    For each row, looks back up to 'lookback' bars to find swing points.

    Swing high: highest 'high' among swing_period bars backward and forward
    Swing low: lowest 'low' among swing_period bars backward and forward

    Returns the 4 most recent swing highs and 4 most recent swing lows:
    - Bars count since each swing point
    - Delta price from current close to each swing point
    """
    df = df.copy()

    # First, detect all swing points in the entire dataset
    swing_highs = []  # List of (index, price) tuples
    swing_lows = []   # List of (index, price) tuples

    for i in range(swing_period, len(df) - swing_period):
        # Check if this is a swing high
        is_swing_high = True
        current_high = df['high'].iloc[i]

        for j in range(1, swing_period + 1):
            if current_high <= df['high'].iloc[i - j] or current_high <= df['high'].iloc[i + j]:
                is_swing_high = False
                break

        if is_swing_high:
            swing_highs.append((i, current_high))

        # Check if this is a swing low
        is_swing_low = True
        current_low = df['low'].iloc[i]

        for j in range(1, swing_period + 1):
            if current_low >= df['low'].iloc[i - j] or current_low >= df['low'].iloc[i + j]:
                is_swing_low = False
                break

        if is_swing_low:
            swing_lows.append((i, current_low))

    # Initialize columns for 4 swing highs and 4 swing lows
    for n in range(1, 5):
        df[f'SH{n}_bars'] = np.nan
        df[f'SH{n}_delta'] = np.nan
        df[f'SL{n}_bars'] = np.nan
        df[f'SL{n}_delta'] = np.nan

    # For each row, find the 4 most recent swing points within lookback period
    for i in range(len(df)):
        current_close = df['close'].iloc[i]

        # Find swing highs within lookback period (before current bar)
        recent_highs = [(idx, price) for idx, price in swing_highs if idx < i and i - idx <= lookback]
        recent_highs = sorted(recent_highs, key=lambda x: x[0], reverse=True)[:4]  # Get 4 most recent

        # Add swing high data
        for n, (idx, price) in enumerate(recent_highs, 1):
            df.loc[df.index[i], f'SH{n}_bars'] = i - idx
            df.loc[df.index[i], f'SH{n}_delta'] = current_close - price

        # Find swing lows within lookback period (before current bar)
        recent_lows = [(idx, price) for idx, price in swing_lows if idx < i and i - idx <= lookback]
        recent_lows = sorted(recent_lows, key=lambda x: x[0], reverse=True)[:4]  # Get 4 most recent

        # Add swing low data
        for n, (idx, price) in enumerate(recent_lows, 1):
            df.loc[df.index[i], f'SL{n}_bars'] = i - idx
            df.loc[df.index[i], f'SL{n}_delta'] = current_close - price

    return df

def rolling_window_scaler(df, window=300, exclude_cols=None):
    """
    Apply standard scaling using a rolling window.
    For each row, calculate mean and std from the previous 'window' rows
    and scale the current row using those statistics.

    Parameters:
    - df: DataFrame to scale
    - window: Rolling window size (default 300)
    - exclude_cols: List of columns to exclude from scaling (e.g., timestamp, volume)

    Returns:
    - Scaled DataFrame
    """
    df = df.copy()

    # Determine which columns to scale
    if exclude_cols is None:
        exclude_cols = []

    # Get numeric columns to scale
    cols_to_scale = [col for col in df.select_dtypes(include=[np.number]).columns
                     if col not in exclude_cols]

    # Create a scaled dataframe
    scaled_df = df.copy()

    # For each row, calculate rolling statistics and scale
    for i in range(len(df)):
        if i < window:
            # For early rows, use all available data up to current row
            window_start = 0
        else:
            # Use the rolling window
            window_start = i - window

        # Calculate mean and std for the window (excluding current row)
        if i > 0:
            window_data = df.iloc[window_start:i][cols_to_scale]
            mean = window_data.mean()
            std = window_data.std()

            # Avoid division by zero - if std is 0 or NaN, keep original value
            for col in cols_to_scale:
                if std[col] > 0 and not np.isnan(std[col]):
                    scaled_df.loc[scaled_df.index[i], col] = (df.loc[df.index[i], col] - mean[col]) / std[col]
                else:
                    scaled_df.loc[scaled_df.index[i], col] = 0.0

    print(f"Scaled {len(cols_to_scale)} columns using rolling window of {window} bars")
    return scaled_df
