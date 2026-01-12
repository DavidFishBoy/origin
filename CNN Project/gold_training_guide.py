#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
HƯỚNG DẪN HOÀN CHỈNH - HỆ THỐNG TRADING VÀNG
Hướng dẫn từng bước để huấn luyện và chạy báo cáo kết quả
"""

import os
import sys
from datetime import datetime

def show_gold_training_guide():
    print("=" * 80)
    print("🥇 HƯỚNG DẪN HOÀN CHỈNH - HỆ THỐNG TRADING VÀNG")
    print("=" * 80)
    print(f"📅 Ngày: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}")
    
    print("\n🎯 MỤC TIÊU:")
    print("  • Huấn luyện mô hình DQN với dữ liệu giá vàng thời gian thực")
    print("  • Tạo báo cáo kết quả chi tiết và dashboard")
    print("  • Thiết lập hệ thống trading tự động")
    
    print("\n" + "=" * 80)
    print("📋 BƯỚC 1: CHUẨN BỊ DỮ LIỆU VÀNG")
    print("=" * 80)
    
    print("1.1 🔍 Kiểm tra kết nối TradingView:")
    print("     python test_tvdatafeed.py")
    print("     ✅ Đảm bảo kết nối COMEX thành công")
    
    print("\n1.2 📡 Tải dữ liệu vàng mới nhất:")
    print("     python train_gold.py")
    print("     📊 Tải 744 bars (31 ngày) dữ liệu GC1! từ COMEX")
    print("     💾 Tạo file: gold_1month_YYYYMMDD_HHMMSS.csv")
    
    print("\n1.3 🔧 Chuẩn bị dữ liệu với technical indicators:")
    print("     python prepare_gold_data.py")
    print("     📈 Thêm 37 indicators (RSI, MA, Heiken Ashi, v.v.)")
    print("     💾 Tạo file: processed_gold_data_with_indicators.csv")
    
    print("\n" + "=" * 80)
    print("🤖 BƯỚC 2: HUẤN LUYỆN MÔ HÌNH")
    print("=" * 80)
    
    print("2.1 🏋️ Huấn luyện cơ bản:")
    print("     python c_TrainModel.py")
    print("     📊 5 episodes, 2 agents mỗi episode")
    print("     🧠 CNN architecture với DQN")
    print("     ⏱️ Thời gian: ~5-10 phút")
    
    print("\n2.2 🔄 Huấn luyện real-time:")
    print("     python c_TrainModel.py realtime")
    print("     📡 Tự động tải dữ liệu từ TradingView")
    print("     🔄 Cập nhật model với dữ liệu mới")
    
    print("\n2.3 📈 Tùy chỉnh training (nâng cao):")
    print("     • Sửa file realtime_config.py:")
    print("       - episodes: số lượng episodes")
    print("       - learning_rate: tốc độ học")
    print("       - batch_size: kích thước batch")
    
    print("\n" + "=" * 80)
    print("📊 BƯỚC 3: CHẠY BÁO CÁO KẾT QUẢ")
    print("=" * 80)
    
    print("3.1 📋 Báo cáo tổng quan:")
    print("     python gold_summary.py")
    print("     🎯 Hiển thị tất cả thông tin quan trọng:")
    print("       • Dữ liệu vàng đã tải")
    print("       • Kết quả huấn luyện") 
    print("       • Trade history và win rate")
    print("       • Kết nối TradingView")
    
    print("\n3.2 🔍 Báo cáo chi tiết model:")
    print("     python test_gold_model.py")
    print("     📈 Thông tin chi tiết:")
    print("       • Model size và architecture")
    print("       • Trade performance")
    print("       • Training history")
    
    print("\n3.3 📊 Dashboard trực quan:")
    print("     python d_SimulatorGame.py")
    print("     🎨 Hiển thị:")
    print("       • Biểu đồ giá vàng")
    print("       • Tín hiệu mua/bán")
    print("       • Equity curve")
    print("       • Drawdown analysis")
    
    print("\n3.4 🧪 Test model performance:")
    print("     python e_testmodel.py")
    print("     🔬 Chạy backtest trên toàn bộ dữ liệu")
    print("     📊 Tạo báo cáo test chi tiết")
    
    print("\n" + "=" * 80)
    print("⚙️ BƯỚC 4: CẤU HÌNH VÀ TỐI ƯU HÓA")
    print("=" * 80)
    
    print("4.1 🔧 Cấu hình real-time (realtime_config.py):")
    print("     • symbol: 'GC1!' (vàng futures)")
    print("     • exchange: 'COMEX'")
    print("     • interval: '1h' (1 giờ)")
    print("     • initial_bars: 744 (1 tháng)")
    print("     • update_interval: 3600 (1 giờ)")
    
    print("\n4.2 📈 Tùy chỉnh trading parameters:")
    print("     • max_drawdown: 100.0 (điểm dừng lỗ)")
    print("     • position_timeout: 20 (tự động đóng)")
    print("     • min_confidence: 0.7 (độ tin cậy tối thiểu)")
    
    print("\n" + "=" * 80)
    print("📂 CẤU TRÚC FILE QUAN TRỌNG")
    print("=" * 80)
    
    files_info = [
        ("📊 Dữ liệu:", [
            "gold_1month_*.csv - Dữ liệu vàng thô",
            "processed_gold_data_with_indicators.csv - Dữ liệu đã xử lý"
        ]),
        ("🤖 Models:", [
            "saved_model/best_dqn_model.h5 - Model tốt nhất",
            "saved_model/final_dqn_model.h5 - Model cuối cùng",
            "saved_model/training_history.json - Lịch sử training"
        ]),
        ("📈 Kết quả:", [
            "saved_model/best_agent_trade_history.csv - Lịch sử giao dịch",
            "saved_model/best_agent_dashboard.png - Dashboard image",
            "test_results/ - Kết quả test"
        ]),
        ("⚙️ Cấu hình:", [
            "realtime_config.py - Cấu hình real-time",
            "a_SettingsAndFunctions.py - Hàm xử lý dữ liệu"
        ])
    ]
    
    for category, files in files_info:
        print(f"\n{category}")
        for file in files:
            print(f"  • {file}")
    
    print("\n" + "=" * 80)
    print("🚀 QUY TRÌNH KHUYẾN NGHỊ")
    print("=" * 80)
    
    steps = [
        "1️⃣ python train_gold.py           # Tải dữ liệu vàng mới",
        "2️⃣ python prepare_gold_data.py    # Chuẩn bị indicators", 
        "3️⃣ python c_TrainModel.py         # Huấn luyện model",
        "4️⃣ python gold_summary.py         # Xem báo cáo tổng quan",
        "5️⃣ python d_SimulatorGame.py      # Xem dashboard",
        "6️⃣ python test_gold_model.py      # Kiểm tra chi tiết"
    ]
    
    print("\n🔄 QUY TRÌNH NHANH (một lệnh):")
    for step in steps:
        print(f"   {step}")
    
    print("\n" + "=" * 80)
    print("🎯 THÔNG SỐ QUAN TRỌNG CẦN THEO DÕI")
    print("=" * 80)
    
    metrics = [
        ("📊 Dữ liệu:", [
            "• Số lượng bars: 744 (1 tháng)",
            "• Biến động giá: +5.08% (tăng giá)",
            "• Khung thời gian: 1 giờ/bar"
        ]),
        ("🤖 Model Performance:", [
            "• Win Rate: 63.6% (mục tiêu > 60%)",
            "• Total Trades: 22",
            "• Avg Reward: -0.17 (có thể cải thiện)"
        ]),
        ("💰 Trading Results:", [
            "• Winning Trades: 14",
            "• Losing Trades: 8", 
            "• Best Win: +$3.92",
            "• Worst Loss: -$7.34"
        ])
    ]
    
    for category, items in metrics:
        print(f"\n{category}")
        for item in items:
            print(f"  {item}")
    
    print("\n" + "=" * 80)
    print("❗ LƯU Ý QUAN TRỌNG")
    print("=" * 80)
    
    warnings = [
        "⚠️ Kết nối Internet: Cần kết nối ổn định cho TradingView API",
        "⚠️ Dung lượng: Model ~54MB, cần đủ disk space",
        "⚠️ Thời gian: Training mất 5-10 phút tùy cấu hình máy",
        "⚠️ Dữ liệu: TradingView có giới hạn với tài khoản free",
        "⚠️ Real-time: Chỉ nên dùng cho demo, không phải lời khuyên đầu tư"
    ]
    
    for warning in warnings:
        print(f"  {warning}")
    
    print("\n" + "=" * 80)
    print("🔧 TROUBLESHOOTING - XỬ LÝ LỖI THƯỜNG GẶP")
    print("=" * 80)
    
    troubleshooting = [
        ("❌ Lỗi import tvDatafeed:", [
            "• Chạy: pip install tvdatafeed",
            "• Kiểm tra: python test_imports.py"
        ]),
        ("❌ Lỗi model shape không khớp:", [
            "• Xóa file saved_model/*.h5",
            "• Chạy lại: python c_TrainModel.py"
        ]),
        ("❌ Không tải được dữ liệu:", [
            "• Kiểm tra internet",
            "• Thử: python test_tvdatafeed.py"
        ]),
        ("❌ Dashboard không hiển thị:", [
            "• Cài đặt: pip install matplotlib",
            "• Chạy: python d_SimulatorGame.py"
        ])
    ]
    
    for problem, solutions in troubleshooting:
        print(f"\n{problem}")
        for solution in solutions:
            print(f"  {solution}")
    
    print("\n" + "=" * 80)
    print("🎉 HOÀN THÀNH!")
    print("=" * 80)
    print("✅ Bạn đã có hướng dẫn hoàn chỉnh để:")
    print("  • Huấn luyện model trading vàng với DQN")
    print("  • Tạo báo cáo kết quả chi tiết")
    print("  • Theo dõi performance qua dashboard")
    print("  • Tối ưu hóa tham số trading")
    
    print(f"\n💎 HỆ THỐNG TRADING VÀNG PROFESSIONAL READY! 🥇")
    print("=" * 80)

if __name__ == "__main__":
    show_gold_training_guide()
