#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
CHẠY BÁO CÁO NHANH - Không cần training lại
"""

import os
from datetime import datetime

def quick_reports():
    print("🥇 BÁO CÁO NHANH - HỆ THỐNG TRADING VÀNG")
    print("=" * 70)
    print(f"⏰ Thời gian: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    
    # Kiểm tra files có sẵn
    print("\n📂 KIỂM TRA FILES:")
    
    files_to_check = [
        ("🥇 Dữ liệu vàng", "gold_1month_20251117_171927.csv", True),
        ("🤖 Model", "saved_model/best_dqn_model.h5", True),
        ("📈 Trade history", "saved_model/best_agent_trade_history.csv", True),
        ("📊 Dashboard", "saved_model/best_agent_dashboard.png", True),
        ("🔧 Training history", "saved_model/training_history.json", False)
    ]
    
    all_ready = True
    for name, path, required in files_to_check:
        if os.path.exists(path):
            size = os.path.getsize(path)
            print(f"  ✅ {name}: {path} ({size:,} bytes)")
        else:
            status = "❌ THIẾU" if required else "⚠️ Không có"
            print(f"  {status} {name}: {path}")
            if required:
                all_ready = False
    
    if not all_ready:
        print("\n❌ Một số file quan trọng bị thiếu!")
        print("💡 Chạy: python train_gold.py để tạo lại")
        return
    
    print("\n" + "=" * 70)
    print("📊 BÁO CÁO TỔNG QUAN")
    print("=" * 70)
    
    # Chạy báo cáo
    import subprocess
    
    reports = [
        ("📋 Báo cáo tổng quan", "python gold_summary.py"),
        ("🔍 Chi tiết model", "python test_gold_model.py")
    ]
    
    for name, command in reports:
        print(f"\n🔄 {name}...")
        try:
            result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                print("✅ Thành công!")
                # Hiển thị output
                print(result.stdout)
            else:
                print(f"❌ Lỗi: {result.stderr[-200:]}")
        except Exception as e:
            print(f"❌ Exception: {e}")
    
    print("\n" + "=" * 70)
    print("🚀 LỆNH TIẾP THEO")
    print("=" * 70)
    
    next_commands = [
        "📊 python d_SimulatorGame.py     # Xem dashboard trực quan",
        "🔄 python train_gold.py          # Cập nhật dữ liệu mới", 
        "🤖 python c_TrainModel.py        # Huấn luyện lại model",
        "📖 python gold_training_guide.py # Hướng dẫn đầy đủ"
    ]
    
    for cmd in next_commands:
        print(f"  {cmd}")
    
    print(f"\n💎 BÁO CÁO HOÀN TẤT! 🥇")

if __name__ == "__main__":
    quick_reports()
