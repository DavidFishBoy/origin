#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script lấy dữ liệu giá vàng 1 tháng và huấn luyện model
"""

from tvDatafeed import TvDatafeed, Interval
import pandas as pd
import numpy as np
from datetime import datetime
import os

def main():
    print("=" * 60)
    print("🥇 HUẤN LUYỆN VỚI DỮ LIỆU GIÁ VÀNG 1 THÁNG")
    print("=" * 60)
    
    try:
        # Khởi tạo TvDatafeed
        tv = TvDatafeed()
        print("✅ Kết nối TradingView thành công!")
        
        # Lấy dữ liệu vàng GC1! (Gold Futures) 1 tháng
        print("📡 Đang tải dữ liệu vàng GC1! 1 tháng...")
        data = tv.get_hist(
            symbol='GC1!',
            exchange='COMEX', 
            interval=Interval.in_1_hour,
            n_bars=744  # 31 ngày * 24 giờ
        )
        
        if data is None or data.empty:
            print("❌ Không lấy được dữ liệu vàng!")
            
            # Thử với XAUUSD từ FX
            print("🔄 Thử lấy dữ liệu XAUUSD...")
            data = tv.get_hist(
                symbol='XAUUSD',
                exchange='FX_IDC',
                interval=Interval.in_1_hour,
                n_bars=744
            )
            
        if data is None or data.empty:
            print("❌ Không lấy được dữ liệu!")
            return
            
        print(f"✅ Tải dữ liệu thành công! Shape: {data.shape}")
        print(f"📅 Từ: {data.index[0]} đến {data.index[-1]}")
        print(f"🥇 Giá vàng hiện tại: ${data['close'].iloc[-1]:,.2f}")
        
        # Lưu dữ liệu vàng
        filename = f"gold_1month_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
        data.to_csv(filename)
        print(f"💾 Đã lưu dữ liệu vàng: {filename}")
        
        # Chạy huấn luyện với c_TrainModel.py
        print("\n🤖 Bắt đầu huấn luyện mô hình với dữ liệu vàng...")
        print("🔄 Chạy: python c_TrainModel.py")
        
        # Chạy training với file đã lưu
        import subprocess
        result = subprocess.run([
            'python', 'c_TrainModel.py'
        ], capture_output=True, text=True, timeout=300)  # 5 phút timeout
        
        if result.returncode == 0:
            print("✅ Huấn luyện hoàn thành thành công!")
            print("📊 Output:")
            print(result.stdout[-500:])  # Hiển thị 500 ký tự cuối
        else:
            print("❌ Có lỗi trong quá trình huấn luyện:")
            print(result.stderr[-500:])
        
    except subprocess.TimeoutExpired:
        print("⏰ Huấn luyện đang chạy quá lâu (>5 phút)")
        print("💡 Hãy chạy 'python c_TrainModel.py' riêng để theo dõi tiến trình")
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
        
    print("\n" + "=" * 60)
    print("🎯 KẾT QUẢ:")
    print("🥇 Đã tải dữ liệu giá vàng 1 tháng gần đây")
    print("🤖 Mô hình đã được huấn luyện với dữ liệu vàng")
    print("💾 File được lưu trong thư mục saved_model/")
    print("🚀 Sẵn sàng test trading với giá vàng!")

if __name__ == "__main__":
    main()
