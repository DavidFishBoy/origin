#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
DEMO TỰ ĐỘNG - Chạy toàn bộ quy trình huấn luyện và báo cáo vàng
"""

import subprocess
import time
import os
from datetime import datetime

def run_command(command, description):
    """Chạy lệnh và hiển thị kết quả"""
    print(f"\n{'='*60}")
    print(f"🔄 {description}")
    print(f"{'='*60}")
    print(f"💻 Lệnh: {command}")
    
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True, timeout=600)
        
        if result.returncode == 0:
            print(f"✅ THÀNH CÔNG!")
            print(f"📊 Output (100 ký tự cuối):")
            print(result.stdout[-100:] if result.stdout else "Không có output")
            return True
        else:
            print(f"❌ LỖI!")
            print(f"🚨 Error: {result.stderr[-200:]}")
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏰ TIMEOUT! Lệnh chạy quá lâu (>10 phút)")
        return False
    except Exception as e:
        print(f"❌ Exception: {e}")
        return False

def demo_full_pipeline():
    """Chạy toàn bộ pipeline tự động"""
    print("🥇 DEMO TỰ ĐỘNG - HỆ THỐNG TRADING VÀNG")
    print("=" * 80)
    print(f"⏰ Bắt đầu: {datetime.now().strftime('%H:%M:%S')}")
    print("\n🎯 Sẽ chạy các bước:")
    print("  1️⃣ Tải dữ liệu vàng mới nhất")
    print("  2️⃣ Chuẩn bị dữ liệu với indicators") 
    print("  3️⃣ Huấn luyện model DQN")
    print("  4️⃣ Tạo báo cáo kết quả")
    print("  5️⃣ Hiển thị dashboard")
    
    input("\n⏸️ Nhấn Enter để bắt đầu...")
    
    start_time = time.time()
    results = []
    
    # Bước 1: Tải dữ liệu vàng
    success = run_command("python train_gold.py", "BƯỚC 1: Tải dữ liệu vàng từ COMEX")
    results.append(("Tải dữ liệu vàng", success))
    
    if not success:
        print("❌ Không thể tiếp tục do lỗi tải dữ liệu")
        return
    
    # Bước 2: Chuẩn bị indicators
    success = run_command("python prepare_gold_data.py", "BƯỚC 2: Chuẩn bị technical indicators")
    results.append(("Chuẩn bị indicators", success))
    
    if not success:
        print("⚠️ Tiếp tục với dữ liệu có sẵn...")
    
    # Bước 3: Huấn luyện model
    success = run_command("python c_TrainModel.py", "BƯỚC 3: Huấn luyện model DQN")
    results.append(("Huấn luyện model", success))
    
    if not success:
        print("❌ Không thể tiếp tục do lỗi huấn luyện")
        return
    
    # Bước 4: Báo cáo tổng quan
    success = run_command("python gold_summary.py", "BƯỚC 4: Tạo báo cáo tổng quan")
    results.append(("Báo cáo tổng quan", success))
    
    # Bước 5: Báo cáo chi tiết
    success = run_command("python test_gold_model.py", "BƯỚC 5: Báo cáo chi tiết model")
    results.append(("Báo cáo chi tiết", success))
    
    # Tính thời gian
    end_time = time.time()
    duration = end_time - start_time
    
    # Tóm tắt kết quả
    print("\n" + "=" * 80)
    print("🎉 HOÀN THÀNH DEMO TỰ ĐỘNG!")
    print("=" * 80)
    print(f"⏱️ Tổng thời gian: {duration/60:.1f} phút")
    print(f"📅 Hoàn thành lúc: {datetime.now().strftime('%H:%M:%S')}")
    
    print("\n📊 KẾT QUẢ CÁC BƯỚC:")
    for step, success in results:
        status = "✅ THÀNH CÔNG" if success else "❌ THẤT BẠI"
        print(f"  • {step}: {status}")
    
    # Kiểm tra files đã tạo
    print("\n📂 FILES ĐÃ TẠO:")
    files_to_check = [
        ("🥇 Dữ liệu vàng", "gold_1month_*.csv"),
        ("🤖 Model tốt nhất", "saved_model/best_dqn_model.h5"),
        ("📈 Trade history", "saved_model/best_agent_trade_history.csv"),
        ("📊 Dashboard", "saved_model/best_agent_dashboard.png"),
        ("🔧 Training history", "saved_model/training_history.json")
    ]
    
    for name, pattern in files_to_check:
        if "*" in pattern:
            # Check for files with pattern
            import glob
            files = glob.glob(pattern)
            if files:
                print(f"  ✅ {name}: {files[0]}")
            else:
                print(f"  ❌ {name}: Không tìm thấy")
        else:
            if os.path.exists(pattern):
                size = os.path.getsize(pattern)
                print(f"  ✅ {name}: {pattern} ({size:,} bytes)")
            else:
                print(f"  ❌ {name}: {pattern} - Không tồn tại")
    
    print("\n🚀 LỆNH TIẾP THEO CÓ THỂ CHẠY:")
    print("  📊 python d_SimulatorGame.py    # Xem dashboard trực quan")
    print("  🔍 python e_testmodel.py        # Test model performance")
    print("  📡 python test_tvdatafeed.py    # Kiểm tra kết nối")
    print("  🔄 python train_gold.py         # Cập nhật dữ liệu mới")
    
    success_count = sum(1 for _, success in results if success)
    total_count = len(results)
    
    if success_count == total_count:
        print(f"\n🎉 HOÀN HẢO! Tất cả {total_count} bước đều thành công!")
        print("💎 Hệ thống trading vàng đã sẵn sàng!")
    else:
        print(f"\n⚠️ Hoàn thành {success_count}/{total_count} bước")
        print("💡 Kiểm tra lỗi và chạy lại các bước thất bại")

def show_quick_commands():
    """Hiển thị các lệnh nhanh"""
    print("🚀 CÁC LỆNH NHANH:")
    print("=" * 50)
    
    commands = [
        ("📊 Báo cáo nhanh", "python gold_summary.py"),
        ("🔍 Chi tiết model", "python test_gold_model.py"), 
        ("📈 Dashboard", "python d_SimulatorGame.py"),
        ("🔄 Cập nhật dữ liệu", "python train_gold.py"),
        ("🤖 Huấn luyện lại", "python c_TrainModel.py"),
        ("📡 Test kết nối", "python test_tvdatafeed.py"),
        ("🎯 Hướng dẫn đầy đủ", "python gold_training_guide.py")
    ]
    
    for i, (desc, cmd) in enumerate(commands, 1):
        print(f"  {i}. {desc}")
        print(f"     {cmd}")
        print()

if __name__ == "__main__":
    print("🥇 HỆ THỐNG TRADING VÀNG - DEMO TỰ ĐỘNG")
    print("=" * 60)
    
    choice = input("""
Chọn chế độ:
1. 🚀 Chạy demo tự động (toàn bộ pipeline)
2. 📋 Hiển thị lệnh nhanh
3. 📖 Xem hướng dẫn đầy đủ

Nhập lựa chọn (1/2/3): """).strip()
    
    if choice == "1":
        demo_full_pipeline()
    elif choice == "2":
        show_quick_commands()
    elif choice == "3":
        run_command("python gold_training_guide.py", "Hiển thị hướng dẫn đầy đủ")
    else:
        print("❌ Lựa chọn không hợp lệ!")
        print("💡 Chạy lại và chọn 1, 2, hoặc 3")
