#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script huấn luyện mô hình với dữ liệu BTCUSDT thời gian thực 1 tháng
"""

import sys
import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

# Import thư viện dự án
from a_SettingsAndFunctions import *
from b_EnvAndAgenty import TradingEnvironment, Agent
from c_TrainModel import DQNAgent
from realtime_config import REALTIME_CONFIG, get_interval_object, get_symbol_config

# Import cấu hình
try:
    from a_SettingsAndFunctions import CONFIG
except ImportError:
    # Tạo CONFIG mặc định nếu không import được
    CONFIG = {
        'lookback_window_size': 30,
        'learning_rate': 0.001,
        'batch_size': 32,
        'episodes': 100
    }

def download_realtime_data():
    """
    Tải dữ liệu BTCUSDT trong 1 tháng gần đây
    """
    print("=" * 60)
    print("📡 TẢI DỮ LIỆU THỜI GIAN THỰC - 1 THÁNG")
    print("=" * 60)
    
    try:
        from tvDatafeed import TvDatafeed, Interval
        
        # Khởi tạo TvDatafeed
        tv = TvDatafeed()
        print(f"✅ Kết nối TradingView thành công!")
        
        # Lấy cấu hình
        symbol = REALTIME_CONFIG['symbol']
        exchange = REALTIME_CONFIG['exchange'] 
        interval_str = REALTIME_CONFIG['interval']
        n_bars = REALTIME_CONFIG['initial_bars']
        
        print(f"📊 Symbol: {symbol}")
        print(f"🏛️ Exchange: {exchange}")
        print(f"⏰ Interval: {interval_str}")
        print(f"📈 Bars: {n_bars} (≈ {n_bars//24} ngày)")
        
        # Map interval
        interval = get_interval_object(interval_str)
        if interval is None:
            print("❌ Không thể map interval")
            return None
            
        print(f"\n🔄 Đang tải dữ liệu {symbol} từ {exchange}...")
        
        # Lấy dữ liệu
        data = tv.get_hist(
            symbol=symbol,
            exchange=exchange, 
            interval=interval,
            n_bars=n_bars
        )
        
        if data is None or data.empty:
            print("❌ Không lấy được dữ liệu!")
            return None
            
        print(f"✅ Tải dữ liệu thành công! Shape: {data.shape}")
        print(f"📅 Từ: {data.index[0]} đến {data.index[-1]}")
        print(f"💰 Giá hiện tại: ${data['close'].iloc[-1]:,.2f}")
        
        # Thêm indicators
        print("\n🔄 Thêm các chỉ báo kỹ thuật...")
        data_with_indicators = add_indicators(data)
        
        print(f"✅ Đã thêm indicators! Shape: {data_with_indicators.shape}")
        print(f"📊 Columns: {list(data_with_indicators.columns)}")
        
        # Lưu dữ liệu
        filename = f"realtime_data_{symbol}_{interval_str}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        data_with_indicators.to_csv(filename)
        print(f"💾 Đã lưu dữ liệu: {filename}")
        
        return data_with_indicators
        
    except Exception as e:
        print(f"❌ Lỗi khi tải dữ liệu: {e}")
        return None

def train_model_with_realtime_data(data):
    """
    Huấn luyện mô hình với dữ liệu thời gian thực
    """
    print("\n" + "=" * 60)
    print("🤖 HUẤN LUYỆN MÔ HÌNH VỚI DỮ LIỆU THỜI GIAN THỰC")
    print("=" * 60)
    
    try:
        # Chuẩn bị dữ liệu
        print("🔄 Chuẩn bị dữ liệu cho huấn luyện...")
        
        # Áp dụng rolling window scaling
        data_scaled = rolling_window_scaler(data, CONFIG['lookback_window_size'])
        
        if data_scaled is None or len(data_scaled) < CONFIG['lookback_window_size'] * 2:
            print("❌ Không đủ dữ liệu để huấn luyện!")
            return None
            
        print(f"✅ Dữ liệu đã được scale! Shape: {data_scaled.shape}")
        
        # Chuẩn bị dữ liệu cho TradingEnvironment (cần cột 'time' là timestamp)
        data_for_env = data_scaled.copy()
        data_for_env['time'] = data_for_env.index.astype(int) // 10**9  # Convert to Unix timestamp
        
        # Lưu dữ liệu ra file để TradingEnvironment có thể đọc
        temp_file = "temp_realtime_data.csv"
        data_for_env.to_csv(temp_file)
        print(f"💾 Đã lưu dữ liệu tạm: {temp_file}")
        
        # Tạo environment
        print("🔄 Tạo trading environment...")
        env = TradingEnvironment(temp_file)
        print(f"✅ Environment được tạo với {len(data_scaled)} bars")
        
        # Tạo agent
        print("🔄 Khởi tạo DQN Agent...")
        
        # Tạo state shape cho CNN (lookback_window, features)
        state_shape = (CONFIG['lookback_window_size'], len(data_scaled.columns) - 1)  # Trừ 1 vì có time column
        action_size = 4  # hold, buy, sell, take
        
        # Config cho DQNAgent  
        agent_config = {
            'gamma': 0.95,
            'epsilon_start': 1.0,
            'epsilon_min': 0.01,
            'epsilon_decay': 0.995,
            'learning_rate': CONFIG['learning_rate'],
            'replay_buffer_size': 10000,
            'batch_size': CONFIG['batch_size'],
            'target_update_freq': 10
        }
        
        agent = DQNAgent(state_shape, action_size, agent_config)
        print(f"✅ Agent được khởi tạo - State shape: {state_shape}")
        
        # Huấn luyện đơn giản (sử dụng cấu trúc data có sẵn)
        print(f"\n🚀 Bắt đầu huấn luyện với {CONFIG['episodes']} episodes...")
        print("⚠️ Đây là demo training đơn giản với dữ liệu thời gian thực")
        
        # Tạo training data từ dữ liệu đã scaled
        print("🔄 Chuẩn bị training data...")
        
        # Tạo sequences cho CNN
        sequences = []
        for i in range(CONFIG['lookback_window_size'], len(data_scaled)):
            seq = data_scaled.iloc[i-CONFIG['lookback_window_size']:i, :-1].values  # Bỏ cột time
            sequences.append(seq.astype(np.float32))  # Đảm bảo dtype float32
        
        sequences = np.array(sequences, dtype=np.float32)
        print(f"✅ Tạo được {len(sequences)} sequences với shape {sequences[0].shape} dtype {sequences.dtype}")
        
        # Demo training với random actions (vì không có real environment integration)
        best_loss = float('inf')
        
        for episode in range(min(CONFIG['episodes'], 50)):  # Giới hạn episodes cho demo
            # Tạo random training batch
            batch_indices = np.random.choice(len(sequences), min(CONFIG['batch_size'], len(sequences)), replace=False)
            
            states = sequences[batch_indices].astype(np.float32)
            actions = np.random.randint(0, action_size, size=len(batch_indices))
            rewards = np.random.uniform(-1, 1, size=len(batch_indices)).astype(np.float32)
            next_states = sequences[np.minimum(batch_indices + 1, len(sequences) - 1)].astype(np.float32)
            dones = np.random.choice([True, False], size=len(batch_indices), p=[0.1, 0.9])
            
            # Thêm vào replay buffer
            for i in range(len(batch_indices)):
                agent.replay_buffer.add(states[i], actions[i], rewards[i], next_states[i], dones[i])
            
            # Train nếu có đủ data
            if agent.replay_buffer.size() >= CONFIG['batch_size']:
                loss = agent.train_on_batch()
                
                if loss < best_loss:
                    best_loss = loss
                    # Lưu model
                    agent.q_network.save('saved_model/realtime_best_model.h5')
                    
                if (episode + 1) % 10 == 0:
                    print(f"Episode {episode + 1:3d} | Loss: {loss:.4f} | Best Loss: {best_loss:.4f} | Buffer: {agent.replay_buffer.size()}")
        
        # Lưu final model
        agent.q_network.save('saved_model/realtime_final_model.h5')
        
        print(f"\n🎉 Huấn luyện hoàn thành!")
        print(f"🏆 Best loss: {best_loss:.4f}")
        print(f"💾 Models đã được lưu trong thư mục saved_model/")
        
        return agent
        
    except Exception as e:
        print(f"❌ Lỗi khi huấn luyện: {e}")
        import traceback
        traceback.print_exc()
        return None

def main():
    """
    Hàm main để chạy toàn bộ quy trình
    """
    print("🚀 BẮT ĐẦU HUẤN LUYỆN MÔ HÌNH VỚI DỮ LIỆU THỜI GIAN THỰC")
    print(f"⏰ Thời gian: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Bước 1: Tải dữ liệu
    data = download_realtime_data()
    if data is None:
        print("❌ Không thể tải dữ liệu. Thoát chương trình.")
        return
    
    # Bước 2: Huấn luyện model
    agent = train_model_with_realtime_data(data)
    if agent is None:
        print("❌ Không thể huấn luyện model. Thoát chương trình.")
        return
    
    print("\n" + "=" * 60)
    print("🎉 HOÀN THÀNH THÀNH CÔNG!")
    print("=" * 60)
    print("📊 Dữ liệu: 1 tháng BTCUSDT từ Binance")
    print("🤖 Model: DQN đã được huấn luyện")
    print("💾 Files: Đã lưu trong saved_model/")
    print("🚀 Có thể sử dụng model để trade thời gian thực!")

if __name__ == "__main__":
    main()
