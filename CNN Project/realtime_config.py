# ==================== Cấu hình Dữ liệu Thời gian Thực ====================
"""
File cấu hình cho các tùy chọn dữ liệu thời gian thực trong c_TrainModel.py

Cách sử dụng:
1. Huấn luyện thông thường:
   python c_TrainModel.py

2. Demo dữ liệu thời gian thực:
   python c_TrainModel.py demo-data

3. Demo giao dịch thời gian thực:
   python c_TrainModel.py demo-trading

4. Huấn luyện với dữ liệu thời gian thực:
   python c_TrainModel.py realtime
"""

# ==================== Cấu hình Cơ bản ====================
REALTIME_CONFIG = {
    # Nguồn dữ liệu
    'data_source': 'tradingview',  # 'file', 'tradingview', 'mixed'
    'symbol': 'GC1!',              # Symbol để lấy dữ liệu - Vàng
    'exchange': 'COMEX',           # Sàn giao dịch
    'interval': '1h',              # Khung thời gian 1 giờ cho dữ liệu 1 tháng
    
    # Cập nhật dữ liệu
    'update_interval': 3600,       # Cập nhật mỗi 3600 giây (1 giờ)
    'realtime_buffer_size': 2000,  # Số bars tối đa trong buffer
    'initial_bars': 744,           # 31 ngày * 24 giờ = 744 bars (1 tháng)
    
    # Huấn luyện lại tự động
    'auto_retrain': True,          # Tự động huấn luyện lại khi có dữ liệu mới
    'retrain_threshold': 50,       # Huấn luyện lại sau khi có X bars mới
    'retrain_episodes': 3,         # Số episodes khi huấn luyện lại
    
    # Giao dịch thời gian thực
    'realtime_trading': False,     # Bật/tắt giao dịch thời gian thực
    'max_realtime_positions': 1,   # Số vị thế tối đa
    'min_confidence': 0.7,         # Confidence tối thiểu để mở vị thế
    
    # Quản lý rủi ro
    'max_drawdown': 100.0,         # Drawdown tối đa (điểm)
    'position_timeout': 20,        # Tự động đóng vị thế sau X bars
    
    # Logging
    'log_trades': True,            # Ghi log các giao dịch
    'log_file': 'realtime_trades.log',
    'save_realtime_data': True,    # Lưu dữ liệu thời gian thực
    'realtime_data_file': 'realtime_data.csv'
}

# ==================== Cấu hình Symbol ====================
SYMBOL_CONFIGS = {
    'BTCUSDT': {  # Bitcoin
        'exchange': 'BINANCE',
        'min_price_movement': 0.01,
        'contract_size': 1,
        'currency': 'USDT'
    },
    'GC1!': {  # Gold
        'exchange': 'COMEX',
        'min_price_movement': 0.1,
        'contract_size': 100,
        'currency': 'USD'
    },
    'CL1!': {  # Crude Oil
        'exchange': 'NYMEX', 
        'min_price_movement': 0.01,
        'contract_size': 1000,
        'currency': 'USD'
    },
    'ES1!': {  # S&P 500 E-mini
        'exchange': 'CME',
        'min_price_movement': 0.25,
        'contract_size': 50,
        'currency': 'USD'
    },
    'EURUSD': {  # EUR/USD
        'exchange': 'FX_IDC',
        'min_price_movement': 0.00001,
        'contract_size': 100000,
        'currency': 'USD'
    }
}

# ==================== Cấu hình Interval Mapping ====================
INTERVAL_MAPPING = {
    '1m': 'in_1_minute',
    '3m': 'in_3_minute', 
    '5m': 'in_5_minute',
    '15m': 'in_15_minute',
    '30m': 'in_30_minute',
    '1h': 'in_1_hour',
    '2h': 'in_2_hour',
    '4h': 'in_4_hour',
    '1d': 'in_daily',
    '1w': 'in_weekly'
}

# ==================== Hàm Tiện ích ====================
def get_interval_object(interval_str):
    """Chuyển đổi string interval thành object Interval"""
    try:
        from tvDatafeed import Interval
        interval_attr = INTERVAL_MAPPING.get(interval_str, 'in_5_minute')
        return getattr(Interval, interval_attr)
    except ImportError as e:
        print(f"❌ Không thể import tvdatafeed: {e}")
        print("💡 Cài đặt bằng: pip install tvdatafeed")
        return None
    except AttributeError as e:
        print(f"❌ Interval không hỗ trợ: {interval_str}")
        return None

def get_symbol_config(symbol):
    """Lấy cấu hình cho symbol"""
    return SYMBOL_CONFIGS.get(symbol, SYMBOL_CONFIGS['GC1!'])

def create_realtime_config_for_symbol(symbol, interval='5m'):
    """Tạo cấu hình thời gian thực cho symbol cụ thể"""
    symbol_config = get_symbol_config(symbol)
    
    config = REALTIME_CONFIG.copy()
    config.update({
        'symbol': symbol,
        'exchange': symbol_config['exchange'],
        'interval': interval,
        'min_price_movement': symbol_config['min_price_movement']
    })
    
    return config

# ==================== Presets ====================
QUICK_DEMO_CONFIG = {
    **REALTIME_CONFIG,
    'update_interval': 60,       # Cập nhật mỗi phút cho demo
    'initial_bars': 500,         # Ít bars hơn cho demo nhanh
    'retrain_threshold': 10,     # Huấn luyện lại sớm hơn
    'retrain_episodes': 1        # Ít episodes hơn
}

PRODUCTION_CONFIG = {
    **REALTIME_CONFIG,
    'update_interval': 300,      # 5 phút
    'realtime_buffer_size': 2000, # Buffer lớn hơn
    'initial_bars': 5000,        # Nhiều dữ liệu lịch sử
    'retrain_threshold': 100,    # Huấn luyện lại ít hơn
    'auto_retrain': True,
    'log_trades': True,
    'save_realtime_data': True
}

# ==================== Ví dụ Sử dụng ====================
if __name__ == "__main__":
    print("=" * 60)
    print("CẤU HÌNH DỮ LIỆU THỜI GIAN THỰC")
    print("=" * 60)
    
    print("📋 Các symbol có sẵn:")
    for symbol, config in SYMBOL_CONFIGS.items():
        print(f"   {symbol}: {config['exchange']} ({config['currency']})")
    
    print("\n⏰ Các interval có sẵn:")
    for interval_str in INTERVAL_MAPPING.keys():
        print(f"   {interval_str}")
    
    print("\n🔧 Cấu hình demo nhanh:")
    demo_config = create_realtime_config_for_symbol('GC1!', '5m')
    demo_config.update(QUICK_DEMO_CONFIG)
    
    for key, value in demo_config.items():
        if isinstance(value, str) and len(value) < 20:
            print(f"   {key}: {value}")
        elif isinstance(value, (int, float, bool)):
            print(f"   {key}: {value}")
    
    print(f"\n💡 Để sử dụng:")
    print(f"   from realtime_config import create_realtime_config_for_symbol, QUICK_DEMO_CONFIG")
    print(f"   config = create_realtime_config_for_symbol('GC1!', '5m')")
    print("=" * 60)
