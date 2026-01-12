#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Script chuẩn bị dữ liệu vàng với indicators cho training
"""

import pandas as pd
import numpy as np
from a_SettingsAndFunctions import add_indicators

def prepare_gold_data():
    print("=" * 60)
    print("🥇 CHUẨN BỊ DỮ LIỆU VÀNG VỚI INDICATORS")
    print("=" * 60)
    
    try:
        # Đọc dữ liệu vàng
        gold_file = 'gold_1month_20251117_171927.csv'
        print(f"📂 Đang đọc file: {gold_file}")
        
        data = pd.read_csv(gold_file)
        data['datetime'] = pd.to_datetime(data['datetime'])
        data.set_index('datetime', inplace=True)
        
        print(f"✅ Đã tải {len(data)} rows dữ liệu vàng")
        print(f"🥇 Giá vàng từ ${data['close'].min():,.2f} đến ${data['close'].max():,.2f}")
        
        # Thêm indicators
        print("🔄 Đang thêm technical indicators...")
        data_with_indicators = add_indicators(data)
        
        print(f"✅ Đã thêm indicators! Shape: {data_with_indicators.shape}")
        print(f"📊 Các cột: {list(data_with_indicators.columns)}")
        
        # Lưu file processed
        output_file = 'processed_gold_data_with_indicators.csv'
        data_with_indicators.to_csv(output_file)
        print(f"💾 Đã lưu file: {output_file}")
        
        # Cập nhật processed_data_with_indicators.csv để c_TrainModel.py sử dụng
        backup_file = 'processed_data_with_indicators_backup.csv'
        import shutil
        
        # Backup file cũ
        try:
            shutil.copy('processed_data_with_indicators.csv', backup_file)
            print(f"📦 Đã backup file cũ: {backup_file}")
        except:
            print("⚠️ Không backup được file cũ")
        
        # Copy dữ liệu vàng vào file chính
        shutil.copy(output_file, 'processed_data_with_indicators.csv')
        print(f"✅ Đã cập nhật processed_data_with_indicators.csv với dữ liệu vàng")
        
        return True
        
    except Exception as e:
        print(f"❌ Lỗi: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    if prepare_gold_data():
        print("\n" + "=" * 60)
        print("🎯 HOÀN THÀNH!")
        print("✅ Dữ liệu vàng đã được chuẩn bị với indicators")
        print("✅ File processed_data_with_indicators.csv đã được cập nhật")
        print("🚀 Bây giờ có thể chạy: python c_TrainModel.py")
    else:
        print("\n❌ Có lỗi trong quá trình chuẩn bị dữ liệu")
