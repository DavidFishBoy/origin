#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Test Import - Kiểm tra tất cả các imports có hoạt động không
"""

def test_imports():
    """Kiểm tra tất cả imports"""
    print("=" * 60)
    print("KIỂM TRA IMPORTS")
    print("=" * 60)
    
    # Test basic imports
    try:
        import numpy as np
        print("✅ numpy - OK")
    except ImportError as e:
        print(f"❌ numpy - FAILED: {e}")
    
    try:
        import pandas as pd
        print("✅ pandas - OK")
    except ImportError as e:
        print(f"❌ pandas - FAILED: {e}")
    
    # Test TensorFlow
    try:
        import tensorflow as tf
        keras = tf.keras
        layers = tf.keras.layers
        print(f"✅ TensorFlow {tf.__version__} - OK")
    except ImportError as e:
        print(f"❌ TensorFlow - FAILED: {e}")
    
    # Test matplotlib
    try:
        import matplotlib
        matplotlib.use('TkAgg')
        import matplotlib.pyplot as plt
        print(f"✅ Matplotlib {matplotlib.__version__} - OK")
    except ImportError as e:
        print(f"❌ Matplotlib - FAILED: {e}")
    
    # Test tvdatafeed
    try:
        from tvDatafeed import TvDatafeed, Interval
        print("✅ tvdatafeed - OK")
    except ImportError as e:
        print(f"❌ tvdatafeed - FAILED: {e}")
    
    print("\n" + "=" * 60)
    print("KIỂM TRA MODULES CỦA DỰ ÁN")
    print("=" * 60)
    
    # Test project modules
    try:
        from a_SettingsAndFunctions import LOCAL_PATH, load_local_data, TVDATAFEED_AVAILABLE
        print("✅ a_SettingsAndFunctions - OK")
        print(f"   TVDATAFEED_AVAILABLE: {TVDATAFEED_AVAILABLE}")
    except ImportError as e:
        print(f"❌ a_SettingsAndFunctions - FAILED: {e}")
    
    try:
        from b_EnvAndAgenty import TradingEnvironment, Agent, Position
        print("✅ b_EnvAndAgenty - OK")
    except ImportError as e:
        print(f"❌ b_EnvAndAgenty - FAILED: {e}")
    
    try:
        from d_SimulatorGame import TradingLiveDashboard
        print("✅ d_SimulatorGame - OK")
    except ImportError as e:
        print(f"❌ d_SimulatorGame - FAILED: {e}")
    
    try:
        from realtime_config import REALTIME_CONFIG, create_realtime_config_for_symbol
        print("✅ realtime_config - OK")
    except ImportError as e:
        print(f"❌ realtime_config - FAILED: {e}")
    
    print("\n" + "=" * 60)
    print("KIỂM TRA HOÀN TẤT!")
    print("=" * 60)

if __name__ == "__main__":
    test_imports()
