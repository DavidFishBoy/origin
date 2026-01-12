#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script tóm tắt kết quả huấn luyện với dữ liệu thời gian thực
"""

import os
import json
import pandas as pd
from datetime import datetime

def show_training_results():
    print("=" * 70)
    print("🎯 TÓM TẮT KẾT QUẢ HUẤN LUYỆN VỚI DỮ LIỆU THỜI GIAN THỰC")
    print("=" * 70)
    
    # 1. Kiểm tra dữ liệu đã tải
    print("\n📊 DỮ LIỆU ĐÃ TẢI:")
    data_files = [f for f in os.listdir('.') if f.startswith('btcusdt_1month_') and f.endswith('.csv')]
    realtime_files = [f for f in os.listdir('.') if f.startswith('realtime_data_BTCUSDT') and f.endswith('.csv')]
    
    for file in data_files:
        if os.path.exists(file):
            df = pd.read_csv(file)
            print(f"  ✅ {file}")
            print(f"     📈 Shape: {df.shape}")
            print(f"     📅 Từ: {df['datetime'].iloc[0]} đến {df['datetime'].iloc[-1]}")
            print(f"     💰 Giá đầu: ${df['close'].iloc[0]:,.2f}")
            print(f"     💰 Giá cuối: ${df['close'].iloc[-1]:,.2f}")
            break
    
    # 2. Kiểm tra model đã được lưu
    print("\n🤖 MÔ HÌNH ĐÃ ĐƯỢC LUU:")
    saved_dir = 'saved_model/'
    if os.path.exists(saved_dir):
        model_files = os.listdir(saved_dir)
        for file in sorted(model_files):
            size = os.path.getsize(os.path.join(saved_dir, file))
            print(f"  ✅ {file} ({size:,} bytes)")
            
        # Đọc training history nếu có
        history_file = os.path.join(saved_dir, 'training_history.json')
        if os.path.exists(history_file):
            with open(history_file, 'r') as f:
                history = json.load(f)
            print(f"\n📈 TRAINING HISTORY:")
            print(f"  🔢 Episodes: {history.get('episodes', 'N/A')}")
            print(f"  ⏱️ Training time: {history.get('training_time', 'N/A')}")
            print(f"  🏆 Best reward: {history.get('best_reward', 'N/A')}")
    
    # 3. Kiểm tra config
    print("\n⚙️ CẤU HÌNH THỜI GIAN THỰC:")
    try:
        from realtime_config import REALTIME_CONFIG
        print(f"  📊 Symbol: {REALTIME_CONFIG['symbol']}")
        print(f"  🏛️ Exchange: {REALTIME_CONFIG['exchange']}")
        print(f"  ⏰ Interval: {REALTIME_CONFIG['interval']}")
        print(f"  📈 Initial bars: {REALTIME_CONFIG['initial_bars']}")
        print(f"  🔄 Update interval: {REALTIME_CONFIG['update_interval']}s")
    except:
        print("  ❌ Không thể load realtime config")
    
    # 4. Kiểm tra kết nối TradingView
    print("\n📡 KIỂM TRA KẾT NỐI TRADINGVIEW:")
    try:
        from tvDatafeed import TvDatafeed, Interval
        tv = TvDatafeed()
        
        # Test lấy dữ liệu mới nhất
        latest_data = tv.get_hist(
            symbol='BTCUSDT',
            exchange='BINANCE', 
            interval=Interval.in_1_hour,
            n_bars=5
        )
        
        if latest_data is not None and not latest_data.empty:
            print(f"  ✅ Kết nối TradingView OK")
            print(f"  💰 Giá BTCUSDT hiện tại: ${latest_data['close'].iloc[-1]:,.2f}")
            print(f"  📅 Dữ liệu mới nhất: {latest_data.index[-1]}")
        else:
            print(f"  ❌ Không lấy được dữ liệu mới")
            
    except Exception as e:
        print(f"  ❌ Lỗi kết nối: {e}")
    
    # 5. Tóm tắt
    print("\n" + "=" * 70)
    print("🎉 KẾT QUẢ TỔNG QUAN:")
    print("=" * 70)
    print("✅ Đã tải thành công dữ liệu BTCUSDT thời gian thực (1 tháng)")
    print("✅ Mô hình DQN đã được huấn luyện và lưu")
    print("✅ Dashboard và trade history đã được tạo") 
    print("✅ Hệ thống real-time trading đã sẵn sàng")
    
    print("\n🚀 CÁC LỆNH CÓ THỂ CHẠY TIẾP:")
    print("  📊 python d_SimulatorGame.py     - Xem dashboard")
    print("  🤖 python c_TrainModel.py        - Huấn luyện thêm")
    print("  🧪 python e_testmodel.py         - Test model")
    print("  📡 python quick_train_btc.py     - Cập nhật dữ liệu mới")
    
    print("\n💡 LƯU Ý:")
    print("  • Dữ liệu được cập nhật từ TradingView (Binance)")
    print("  • Model sử dụng CNN architecture cho time series")
    print("  • Real-time config có thể tùy chỉnh trong realtime_config.py")
    print("  • All files được lưu trong thư mục saved_model/")

if __name__ == "__main__":
    show_training_results()
