try:
    from tvDatafeed import TvDatafeed, Interval
    TVDATAFEED_AVAILABLE = True
    print("✅ tvDatafeed import thành công!")
except ImportError as e:
    print(f"❌ Không thể import tvDatafeed: {e}")
    print("💡 Cài đặt bằng: pip install tvdatafeed")
    TVDATAFEED_AVAILABLE = False
    
    # Tạo mock classes để tránh lỗi
    class Interval:
        in_1_minute = "1m"
        in_3_minute = "3m"
        in_5_minute = "5m"
        in_15_minute = "15m"
        in_30_minute = "30m"
        in_45_minute = "45m"
        in_1_hour = "1h"
        in_2_hour = "2h"
        in_3_hour = "3h"
        in_4_hour = "4h"
        in_daily = "1d"
        in_weekly = "1w"
        in_monthly = "1M"

import pandas as pd
import numpy as np
import os


# Cài đặt biến
TV_USERNAME = 'V_PhucNguyen'
TV_PASSWORD = '@Tcinvest7979#'
TV_EXCHANGE = 'COMEX'
TV_SYMBOL = 'GC1!'
if TVDATAFEED_AVAILABLE:
    TV_INTERVAL = Interval.in_5_minute
else:
    TV_INTERVAL = None
TV_BARS = 2000
LOCAL_PATH = 'z_LocalData.csv'

def get_tv_data(symbol=TV_SYMBOL, exchange=TV_EXCHANGE, interval=TV_INTERVAL, n_bars=TV_BARS):
    """Hàm lấy dữ liệu từ TradingView"""
    if not TVDATAFEED_AVAILABLE:
        print("❌ tvdatafeed không khả dụng - sử dụng dữ liệu local")
        return None
    
    try:
        print("🔄 Đang kết nối TradingView...")
        tv = TvDatafeed(TV_USERNAME, TV_PASSWORD)
        print(f"📊 Đang tải dữ liệu {symbol} từ {exchange}...")
        data = tv.get_hist(symbol=symbol, exchange=exchange, interval=interval, n_bars=n_bars)
        if data is not None and not data.empty:
            print(f"✅ Tải thành công {len(data)} bars dữ liệu")
            return data
        else:
            print("❌ Không có dữ liệu trả về")
            return None
    except Exception as e:
        print(f"❌ Lỗi khi tải dữ liệu TradingView: {e}")
        return None

def load_local_data(data_path):
    """Tải file CSV và làm sạch dữ liệu cơ bản"""
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu: {data_path}")
    df = pd.read_csv(data_path)
    print(f"Dữ liệu đã tải: {df.shape}")
    return df

def extract_time_of_day(datetime_series):
    """
    Trích xuất thời gian trong ngày dưới dạng giờ thập phân từ series hoặc index kiểu datetime.

    Ví dụ:
        13:15 -> 13.25
        13:45 -> 13.75
        15:00 -> 15.00
        09:30 -> 9.50

    Tham số:
        datetime_series: pandas Series hoặc DatetimeIndex

    Trả về:
        pandas Series chứa giờ thập phân (giờ + phút/60)
    """
    # Đảm bảo đây là kiểu datetime
    dt = pd.to_datetime(datetime_series)

    # Xử lý cả Series và Index
    if isinstance(dt, pd.DatetimeIndex):
        hour = dt.hour
        minute = dt.minute
    else:
        hour = dt.dt.hour
        minute = dt.dt.minute

    # Chuyển đổi sang thập phân: giờ + (phút / 60)
    time_decimal = hour + (minute / 60.0)

    return time_decimal

def add_indicators(df):
    """
    Thêm các chỉ báo kỹ thuật vào bộ dữ liệu:
    - Thời gian trong ngày (giờ thập phân cho phiên giao dịch)
    - Nến Heiken Ashi
    - MA(20)
    - RSI(13)
    - MA(7) trên RSI
    - Phân tích điểm swing (4 swing cao/thấp gần nhất trong 300 bars)
    """
    df = df.copy()

    # Tính năng thời gian trong ngày (dùng index nếu là datetime, nếu không thì tìm cột datetime)
    if isinstance(df.index, pd.DatetimeIndex):
        df['time_of_day'] = extract_time_of_day(df.index)
    elif 'datetime' in df.columns:
        df['time_of_day'] = extract_time_of_day(df['datetime'])
    elif 'time' in df.columns:
        df['time_of_day'] = extract_time_of_day(df['time'])
    else:
        print("Cảnh báo: Không tìm thấy cột datetime, bỏ qua tính năng time_of_day")

    # Tính nến Heiken Ashi
    df['HA_Close'] = (df['open'] + df['high'] + df['low'] + df['close']) / 4

    # Tính HA_Open bằng phương pháp lặp
    ha_open = np.zeros(len(df))
    ha_open[0] = (df['open'].iloc[0] + df['close'].iloc[0]) / 2
    for i in range(1, len(df)):
        ha_open[i] = (ha_open[i-1] + df['HA_Close'].iloc[i-1]) / 2
    df['HA_Open'] = ha_open

    df['HA_High'] = df[['high', 'HA_Open', 'HA_Close']].max(axis=1)
    df['HA_Low'] = df[['low', 'HA_Open', 'HA_Close']].min(axis=1)

    # Đường trung bình động MA(20)
    df['MA_20'] = df['close'].rolling(window=20).mean()

    # Chỉ báo RSI (13)
    delta = df['close'].diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=13).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=13).mean()
    rs = gain / loss
    df['RSI_13'] = 100 - (100 / (1 + rs))

    # MA(7) trên RSI
    df['RSI_MA_7'] = df['RSI_13'].rolling(window=7).mean()

    # SMA trên high và low với chu kỳ 10
    df['SMA_high_10'] = df['high'].rolling(window=10).mean()
    df['SMA_low_10'] = df['low'].rolling(window=10).mean()

    # Tỷ lệ kích thước nến
    df['candle_size'] = (df['high'] - df['low']) / (df['SMA_high_10'] - df['SMA_low_10'])

    # Độ lệch chuẩn so với MA(20)
    df['standard_dev'] = df['close'] - df['MA_20']

    # Đếm số bars kể từ khi đổi xu hướng Heiken Ashi (tăng/giảm)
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

    # Chênh lệch khối lượng so với SMA(10)
    # Xử lý cả hai tên cột 'volume' và 'Volume'
    volume_col = 'Volume' if 'Volume' in df.columns else 'volume'
    df['SMA_volume_10'] = df[volume_col].rolling(window=10).mean()
    df['vol_diff'] = df[volume_col] - df['SMA_volume_10']

    # Phân tích điểm swing
    df = add_swing_points_analysis(df, lookback=300, swing_period=10)

    return df

def add_swing_points_analysis(df, lookback=300, swing_period=10):
    """
    Thêm phân tích điểm swing vào dataframe.
    Với mỗi dòng, sẽ xét lại 'lookback' bars để tìm các điểm swing.

    Swing high: Giá 'high' cao nhất trong swing_period bars trước và sau
    Swing low: Giá 'low' thấp nhất trong swing_period bars trước và sau

    Trả về 4 swing high và 4 swing low gần nhất:
    - Số bars kể từ mỗi điểm swing
    - Độ chênh lệch giá từ close hiện tại đến mỗi điểm swing
    """
    df = df.copy()

    # Đầu tiên, xác định tất cả các điểm swing trong toàn bộ dữ liệu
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

    # Khởi tạo các cột cho 4 swing high và 4 swing low
    for n in range(1, 5):
        df[f'SH{n}_bars'] = np.nan
        df[f'SH{n}_delta'] = np.nan
        df[f'SL{n}_bars'] = np.nan
        df[f'SL{n}_delta'] = np.nan

    # Với mỗi dòng, tìm 4 điểm swing gần nhất trong khoảng lookback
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
    Chuẩn hóa dữ liệu bằng cửa sổ rolling.
    Với mỗi dòng, tính mean và std từ 'window' dòng trước đó
    và chuẩn hóa dòng hiện tại bằng các thống kê đó.

    Tham số:
    - df: DataFrame cần chuẩn hóa
    - window: Kích thước cửa sổ rolling (mặc định 300)
    - exclude_cols: Danh sách các cột không chuẩn hóa (ví dụ: timestamp, volume)

    Trả về:
    - DataFrame đã được chuẩn hóa
    """
    df = df.copy()

    # Xác định các cột cần chuẩn hóa
    if exclude_cols is None:
        exclude_cols = []

    # Lấy các cột số để chuẩn hóa
    cols_to_scale = [col for col in df.select_dtypes(include=[np.number]).columns
                     if col not in exclude_cols]

    # Tạo dataframe đã chuẩn hóa
    scaled_df = df.copy()

    # Với mỗi dòng, tính toán rolling statistics và chuẩn hóa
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

            # Tránh chia cho 0 - nếu std là 0 hoặc NaN thì giữ nguyên giá trị gốc
            for col in cols_to_scale:
                if std[col] > 0 and not np.isnan(std[col]):
                    scaled_df.loc[scaled_df.index[i], col] = (df.loc[df.index[i], col] - mean[col]) / std[col]
                else:
                    scaled_df.loc[scaled_df.index[i], col] = 0.0

    print(f"Đã chuẩn hóa {len(cols_to_scale)} cột bằng cửa sổ rolling {window} bars")
    return scaled_df
