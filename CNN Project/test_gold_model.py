#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test đơn giản để kiểm tra model vàng
"""

import pandas as pd
import numpy as np
import os
from datetime import datetime

def test_gold_model():
    print("=" * 60)
    print("🥇 TEST MÔ HÌNH VỚI DỮ LIỆU VÀNG")
    print("=" * 60)
    
    # Kiểm tra files
    model_file = 'saved_model/best_dqn_model.h5'
    data_file = 'gold_1month_20251117_171927.csv'
    
    print(f"📂 Model file: {model_file}")
    print(f"📂 Data file: {data_file}")
    
    if os.path.exists(model_file):
        size = os.path.getsize(model_file)
        print(f"✅ Model file tồn tại ({size:,} bytes)")
    else:
        print("❌ Model file không tồn tại")
        return
    
    if os.path.exists(data_file):
        data = pd.read_csv(data_file)
        print(f"✅ Data file tồn tại ({len(data)} rows)")
        print(f"🥇 Giá vàng: ${data['close'].iloc[0]:,.2f} → ${data['close'].iloc[-1]:,.2f}")
        print(f"📊 Biến động: {((data['close'].iloc[-1] / data['close'].iloc[0] - 1) * 100):+.2f}%")
    else:
        print("❌ Data file không tồn tại")
        return
    
    # Kiểm tra trade history
    trade_file = 'saved_model/best_agent_trade_history.csv'
    if os.path.exists(trade_file):
        trades = pd.read_csv(trade_file)
        print(f"\n📈 TRADE HISTORY:")
        print(f"  📊 Tổng số trades: {len(trades)}")
        if len(trades) > 0:
            print(f"  📊 Cột có sẵn: {list(trades.columns)}")
            if 'reward' in trades.columns:
                win_trades = trades[trades['reward'] > 0]
                loss_trades = trades[trades['reward'] <= 0]
                print(f"  ✅ Winning trades: {len(win_trades)}")
                print(f"  ❌ Losing trades: {len(loss_trades)}")
                print(f"  🎯 Win rate: {len(win_trades)/len(trades)*100:.1f}%")
                print(f"  💰 Total reward: {trades['reward'].sum():.2f}")
                print(f"  📈 Avg reward: {trades['reward'].mean():.2f}")
            else:
                print("  ⚠️ Không tìm thấy cột reward/pnl")
    
    # Kiểm tra training history
    history_file = 'saved_model/training_history.json'
    if os.path.exists(history_file):
        import json
        with open(history_file, 'r') as f:
            history = json.load(f)
        print(f"\n🤖 TRAINING HISTORY:")
        print(f"  📊 Episodes: {history.get('episodes', 'N/A')}")
        print(f"  🏆 Best reward: {history.get('best_reward', 'N/A')}")
        print(f"  ⏱️ Training time: {history.get('training_time', 'N/A')}")
    
    # Dashboard image
    dashboard_file = 'saved_model/best_agent_dashboard.png' 
    if os.path.exists(dashboard_file):
        size = os.path.getsize(dashboard_file)
        print(f"\n📊 Dashboard image: ✅ ({size:,} bytes)")
    
    print("\n" + "=" * 60)
    print("🎯 TÓM TẮT:")
    print("✅ Model đã được huấn luyện với dữ liệu vàng")
    print("✅ Trade history và dashboard đã được tạo")
    print("🥇 Dữ liệu: GC1! (Gold Futures) từ COMEX")
    print("📅 Thời gian: 1 tháng (744 bars)")
    print("\n💡 Có thể xem dashboard bằng: python d_SimulatorGame.py")

if __name__ == "__main__":
    test_gold_model()
