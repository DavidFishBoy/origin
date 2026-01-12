# Import các hàm từ a_SettingsAndFunctions.py
from a_SettingsAndFunctions import os, pd, LOCAL_PATH, get_tv_data, load_local_data, add_indicators, rolling_window_scaler

# CHẠY CODE
if __name__ == "__main__":

    # Tải dữ liệu từ TradingView
    tv_data = get_tv_data()
    if tv_data is not None:
        tv_data = tv_data.drop(columns=['symbol'])
        print(tv_data.tail(10))
    else:
        print("Không thể tải dữ liệu TradingView")

    # Tải từ file CSV local
    local_data = load_local_data(LOCAL_PATH)
    local_data['time'] = pd.to_datetime(local_data['time'], unit='s') + pd.Timedelta(hours=7)
    local_data.set_index('time', inplace=True)
    local_data.index.name = 'datetime'  # Đổi tên index để khớp với định dạng tv_data

    # Thêm chỉ báo vào local_data
    selected_dataset = local_data  # Chuyển đổi giữa chế độ tv_data và local_data
    selected_dataset = add_indicators(selected_dataset)
    # Loại bỏ các dòng có NaN trong cột swing point
    selected_dataset = selected_dataset.dropna(subset=['SH4_bars', 'SH4_delta', 'SL4_bars', 'SL4_delta'])
    print(f"\nKích thước dữ liệu sau khi loại bỏ dòng NaN: {selected_dataset.shape}")

    # Áp dụng rolling window scaling (loại trừ cột giá và time_of_day)
    print("\nĐang áp dụng rolling window scaler...")
    selected_dataset = rolling_window_scaler(selected_dataset, window=300,
                                             exclude_cols=['open', 'high', 'low', 'close', 'Volume', 'time_of_day'])

    print(selected_dataset.tail(10))

    output_path = os.path.join(os.path.dirname(__file__), 'processed_data_with_indicators.csv')
    selected_dataset.to_csv(output_path)
    print(f"\nDữ liệu đã xử lý được lưu tại: {output_path}")
     
