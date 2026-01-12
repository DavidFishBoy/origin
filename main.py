# Import functions from a_SettingsAndFunctions.py
from a_SettingsAndFunctions import os, pd, LOCAL_PATH, get_tv_data, load_local_data, add_indicators, rolling_window_scaler

# RUN THE CODE
if __name__ == "__main__":

    # Download data from TradingView
    tv_data = get_tv_data()
    if tv_data is not None:
        tv_data = tv_data.drop(columns=['symbol'])
        print(tv_data.tail(10))
    else:
        print("Failed to download TradingView data")

    # Load from local CSV file
    local_data = load_local_data(LOCAL_PATH)
    local_data['time'] = pd.to_datetime(local_data['time'], unit='s') + pd.Timedelta(hours=7)
    local_data.set_index('time', inplace=True)
    local_data.index.name = 'datetime'  # Rename index to match tv_data format

    # Add indicators to local_data
    selected_dataset = local_data  #Switch tv_data and local_data mode
    selected_dataset = add_indicators(selected_dataset)
    # Remove rows with NaN in swing point columns
    selected_dataset = selected_dataset.dropna(subset=['SH4_bars', 'SH4_delta', 'SL4_bars', 'SL4_delta'])
    print(f"\nData shape after removing NaN rows: {selected_dataset.shape}")

    # Apply rolling window scaling (exclude price columns and time_of_day)
    print("\nApplying rolling window scaler...")
    selected_dataset = rolling_window_scaler(selected_dataset, window=300,
                                             exclude_cols=['open', 'high', 'low', 'close', 'Volume', 'time_of_day'])

    print(selected_dataset.tail(10))

    output_path = os.path.join(os.path.dirname(__file__), 'processed_data_with_indicators.csv')
    selected_dataset.to_csv(output_path)
    print(f"\nProcessed data saved to: {output_path}")
     
