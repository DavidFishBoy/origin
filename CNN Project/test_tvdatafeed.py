"""
Test file để kiểm tra chức năng tvDatafeed
"""

from tvDatafeed import TvDatafeed, Interval
import pandas as pd

def test_tvdatafeed():
    """
    Test chức năng lấy dữ liệu từ TradingView
    """
    print("🔄 Khởi tạo TvDatafeed...")
    
    try:
        # Khởi tạo TvDatafeed
        tv = TvDatafeed()
        print("✅ TvDatafeed khởi tạo thành công!")
        
        # Test lấy dữ liệu BTCUSDT
        print("\n🔄 Đang lấy dữ liệu BTCUSDT...")
        data = tv.get_hist(
            symbol='BTCUSDT',
            exchange='BINANCE',
            interval=Interval.in_1_hour,
            n_bars=
        )
        
        if data is not None and not data.empty:
            print(f"✅ Lấy dữ liệu thành công! Shape: {data.shape}")
            print("\n📊 Dữ liệu mẫu:")
            print(data.head())
            print(f"\n📈 Giá cuối cùng: ${data['close'].iloc[-1]:.2f}")
            return True
        else:
            print("❌ Không lấy được dữ liệu")
            return False
            
    except Exception as e:
        print(f"❌ Lỗi khi test tvDatafeed: {e}")
        return False

if __name__ == "__main__":
    print("=" * 60)
    print("TEST TVDATAFEED")
    print("=" * 60)
    
    result = test_tvdatafeed()
    
    print("\n" + "=" * 60)
    if result:
        print("🎉 TEST THÀNH CÔNG!")
        print("💡 tvDatafeed đã sẵn sàng sử dụng cho real-time trading!")
    else:
        print("⚠️ TEST THẤT BẠI!")
        print("💡 Có thể cần cấu hình thêm hoặc kiểm tra kết nối internet")
    print("=" * 60)
