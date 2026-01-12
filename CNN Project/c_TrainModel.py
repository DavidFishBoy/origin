import numpy as np
import pandas as pd

# Import TensorFlow với xử lý lỗi
try:
    import tensorflow as tf
    # Sử dụng tf.keras thay vì tensorflow.keras để tránh lỗi import
    keras = tf.keras
    layers = tf.keras.layers
    print("✅ TensorFlow import thành công!")
except ImportError as e:
    print(f"❌ Không thể import TensorFlow: {e}")
    print("💡 Cài đặt bằng: pip install tensorflow")
    raise

from collections import deque
import random
import json
import os
import time
import threading
from datetime import datetime, timedelta

from b_EnvAndAgenty import TradingEnvironment
from d_SimulatorGame import TradingLiveDashboard, extract_best_agent_data, extract_price_data, export_trade_history

# Import với xử lý lỗi
try:
    from a_SettingsAndFunctions import get_tv_data, add_indicators, rolling_window_scaler, TVDATAFEED_AVAILABLE
except ImportError as e:
    print(f"❌ Không thể import từ a_SettingsAndFunctions: {e}")
    # Tạo fallback
    TVDATAFEED_AVAILABLE = False
    def get_tv_data(*args, **kwargs):
        return None
    def add_indicators(df):
        return df
    def rolling_window_scaler(df, *args, **kwargs):
        return df


# ==================== Cấu hình ====================
CONFIG = {
    'observation_window': 30,  # Giảm từ 50 xuống 30
    'num_agents_per_episode': 2,  # Giảm từ 3 xuống 2
    'num_episodes': 5,  # Giảm từ 20 xuống 5 để test
    'train_split': 0.7,
    'learning_rate': 0.001,
    'gamma': 0.95,
    'epsilon_start': 1.0,
    'epsilon_min': 0.01,
    'epsilon_decay': 0.995,
    'replay_buffer_size': 5000,  # Giảm từ 10000 xuống 5000
    'batch_size': 32,  # Giảm từ 64 xuống 32
    'target_update_freq': 5,  # Giảm từ 10 xuống 5  
    'validation_freq': 5,  # Giảm từ 10 xuống 5
    'max_positions': 2,
    'model_save_path': 'saved_model',
    'inactivity_threshold': 200,  # Số bars không có hành động trước khi dừng
    'reward_threshold': -100,  # Drawdown tối đa từ peak reward (vd: -100 = dừng nếu giảm >100 từ peak)
    'reward_scale': 0.01,  # Tỷ lệ rewards cho neural network training (0.01 = chia cho 100)
    'max_position_bars': 10,  # Tự động đóng positions sau số bars này
    'enable_dashboard': True,  # Kích hoạt dashboard trực quan (cập nhật sau mỗi episode với hiệu suất tốt hơn)
    
    # ==================== Cấu hình Dữ liệu Thời gian Thực ====================
    'realtime_mode': False,  # Bật/tắt chế độ dữ liệu thời gian thực
    'data_source': 'file',  # 'file' hoặc 'tradingview' hoặc 'mixed'
    'update_interval': 300,  # Cập nhật dữ liệu mỗi 300 giây (5 phút)
    'realtime_buffer_size': 1000,  # Số bars dữ liệu thời gian thực tối đa
    'auto_retrain': False,  # Tự động huấn luyện lại khi có dữ liệu mới
    'retrain_threshold': 100,  # Huấn luyện lại sau khi có 100 bars mới
    'realtime_trading': False,  # Bật/tắt giao dịch thời gian thực
    'max_realtime_positions': 1,  # Số vị thế tối đa trong giao dịch thời gian thực
}


# ==================== Quản lý Dữ liệu Thời gian Thực ====================
class RealtimeDataManager:
    """Quản lý dữ liệu thời gian thực từ TradingView"""
    
    def __init__(self, config):
        self.config = config
        self.data_buffer = pd.DataFrame()
        self.last_update = None
        self.is_running = False
        self.update_thread = None
        self.lock = threading.Lock()
        
        # Callback khi có dữ liệu mới
        self.on_new_data_callback = None
        
        print(f"🔴 RealtimeDataManager khởi tạo:")
        print(f"   - Chế độ: {config.get('data_source', 'file')}")
        print(f"   - Cập nhật mỗi: {config.get('update_interval', 300)}s")
        print(f"   - Buffer tối đa: {config.get('realtime_buffer_size', 1000)} bars")
    
    def start_realtime_feed(self, symbol='GC1!', exchange='COMEX', interval=None):
        """Bắt đầu luồng dữ liệu thời gian thực"""
        if not TVDATAFEED_AVAILABLE:
            print("❌ tvdatafeed không khả dụng - không thể bắt đầu dữ liệu thời gian thực")
            return False
        
        if self.is_running:
            print("⚠️ Dữ liệu thời gian thực đã đang chạy")
            return True
        
        self.symbol = symbol
        self.exchange = exchange
        self.interval = interval
        self.is_running = True
        
        # Khởi tạo buffer với dữ liệu ban đầu
        initial_data = get_tv_data(symbol, exchange, interval, n_bars=100)
        if initial_data is not None:
            with self.lock:
                # Xử lý dữ liệu ban đầu
                processed_data = self._process_raw_data(initial_data)
                self.data_buffer = processed_data
                self.last_update = datetime.now()
            
            print(f"✅ Khởi tạo buffer với {len(self.data_buffer)} bars")
        
        # Bắt đầu thread cập nhật
        self.update_thread = threading.Thread(target=self._update_loop, daemon=True)
        self.update_thread.start()
        
        print(f"🟢 Bắt đầu dữ liệu thời gian thực cho {symbol}@{exchange}")
        return True
    
    def stop_realtime_feed(self):
        """Dừng luồng dữ liệu thời gian thực"""
        self.is_running = False
        if self.update_thread:
            self.update_thread.join(timeout=5)
        print("🔴 Đã dừng dữ liệu thời gian thực")
    
    def _update_loop(self):
        """Vòng lặp cập nhật dữ liệu"""
        while self.is_running:
            try:
                # Lấy dữ liệu mới
                new_data = get_tv_data(
                    self.symbol, 
                    self.exchange, 
                    self.interval, 
                    n_bars=50  # Lấy ít bars hơn để cập nhật
                )
                
                if new_data is not None:
                    with self.lock:
                        # Xử lý dữ liệu mới
                        processed_new_data = self._process_raw_data(new_data)
                        
                        # Kiểm tra dữ liệu mới
                        if len(processed_new_data) > 0:
                            # Kết hợp với buffer hiện tại
                            combined_data = pd.concat([self.data_buffer, processed_new_data])
                            
                            # Loại bỏ trùng lặp dựa trên datetime
                            combined_data = combined_data.drop_duplicates(subset=['datetime'], keep='last')
                            combined_data = combined_data.sort_values('datetime').reset_index(drop=True)
                            
                            # Giới hạn kích thước buffer
                            max_size = self.config.get('realtime_buffer_size', 1000)
                            if len(combined_data) > max_size:
                                combined_data = combined_data.tail(max_size).reset_index(drop=True)
                            
                            # Tính số bars mới
                            new_bars_count = len(combined_data) - len(self.data_buffer)
                            
                            if new_bars_count > 0:
                                self.data_buffer = combined_data
                                self.last_update = datetime.now()
                                
                                print(f"📊 Cập nhật dữ liệu: +{new_bars_count} bars mới (Tổng: {len(self.data_buffer)})")
                                
                                # Gọi callback nếu có
                                if self.on_new_data_callback:
                                    self.on_new_data_callback(new_bars_count, self.data_buffer.copy())
                        
                # Chờ đến lần cập nhật tiếp theo
                time.sleep(self.config.get('update_interval', 300))
                
            except Exception as e:
                print(f"❌ Lỗi cập nhật dữ liệu thời gian thực: {e}")
                time.sleep(60)  # Chờ 1 phút trước khi thử lại
    
    def _process_raw_data(self, raw_data):
        """Xử lý dữ liệu thô từ TradingView"""
        try:
            # Reset index để có datetime column
            processed_data = raw_data.reset_index()
            
            # Đảm bảo có cột datetime
            if 'datetime' not in processed_data.columns:
                processed_data['datetime'] = processed_data.index
            
            # Thêm các chỉ báo kỹ thuật
            processed_data = add_indicators(processed_data)
            
            # Loại bỏ NaN
            processed_data = processed_data.dropna()
            
            # Áp dụng scaling nếu có đủ dữ liệu
            if len(processed_data) >= 300:
                processed_data = rolling_window_scaler(
                    processed_data, 
                    window=min(300, len(processed_data)//2),
                    exclude_cols=['open', 'high', 'low', 'close', 'Volume', 'time_of_day', 'datetime']
                )
            
            return processed_data
            
        except Exception as e:
            print(f"❌ Lỗi xử lý dữ liệu: {e}")
            return pd.DataFrame()
    
    def get_latest_data(self, window_size=None):
        """Lấy dữ liệu mới nhất"""
        with self.lock:
            if window_size:
                return self.data_buffer.tail(window_size).copy()
            return self.data_buffer.copy()
    
    def get_status(self):
        """Lấy trạng thái hiện tại"""
        with self.lock:
            return {
                'is_running': self.is_running,
                'buffer_size': len(self.data_buffer),
                'last_update': self.last_update,
                'symbol': getattr(self, 'symbol', None),
                'exchange': getattr(self, 'exchange', None)
            }
    
    def set_new_data_callback(self, callback_func):
        """Đặt callback khi có dữ liệu mới"""
        self.on_new_data_callback = callback_func


# ==================== Giao dịch Thời gian Thực ====================
class RealtimeTrader:
    """Thực hiện giao dịch thời gian thực với mô hình đã huấn luyện"""
    
    def __init__(self, model_path, config):
        self.config = config
        self.model = None
        self.current_positions = []
        self.trade_history = []
        self.is_trading = False
        
        # Tải mô hình
        try:
            self.model = keras.models.load_model(model_path, compile=False)
            # Biên dịch lại với optimizer đúng
            self.model.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='mse'
            )
            print(f"✅ Đã tải mô hình từ {model_path}")
        except Exception as e:
            print(f"❌ Lỗi tải mô hình: {e}")
            return
        
        # Khởi tạo data manager
        self.data_manager = RealtimeDataManager(config)
        self.data_manager.set_new_data_callback(self._on_new_data)
    
    def start_trading(self, symbol='GC1!', exchange='COMEX', interval=None):
        """Bắt đầu giao dịch thời gian thực"""
        if not self.model:
            print("❌ Không có mô hình để giao dịch")
            return False
        
        if self.is_trading:
            print("⚠️ Giao dịch thời gian thực đã đang chạy")
            return True
        
        # Bắt đầu dữ liệu thời gian thực
        if self.data_manager.start_realtime_feed(symbol, exchange, interval):
            self.is_trading = True
            print(f"🟢 Bắt đầu giao dịch thời gian thực cho {symbol}@{exchange}")
            return True
        
        return False
    
    def stop_trading(self):
        """Dừng giao dịch thời gian thực"""
        self.is_trading = False
        self.data_manager.stop_realtime_feed()
        
        # Đóng tất cả vị thế
        if self.current_positions:
            print(f"🔴 Đóng {len(self.current_positions)} vị thế đang mở")
            # Ở đây bạn có thể thêm logic đóng vị thế thật
            self.current_positions = []
        
        print("🔴 Đã dừng giao dịch thời gian thực")
    
    def _on_new_data(self, new_bars_count, latest_data):
        """Callback khi có dữ liệu mới"""
        if not self.is_trading:
            return
        
        try:
            # Lấy observation window
            observation_window = self.config.get('observation_window', 30)
            
            if len(latest_data) >= observation_window:
                # Chuẩn bị dữ liệu cho mô hình
                feature_cols = [col for col in latest_data.columns if col != 'datetime']
                features = latest_data[feature_cols].values
                
                # Lấy cửa sổ quan sát cuối cùng
                observation = features[-observation_window:]
                
                # Dự đoán hành động
                observation_batch = np.expand_dims(observation, axis=0)
                q_values = self.model.predict(observation_batch, verbose=0)[0]
                action_idx = np.argmax(q_values)
                
                # Chuyển đổi sang hành động
                action_map = {0: 'hold', 1: 'buy', 2: 'sell', 3: 'take'}
                action = action_map[action_idx]
                confidence = q_values[action_idx]
                
                # Thực hiện hành động
                self._execute_action(action, confidence, latest_data.iloc[-1])
                
        except Exception as e:
            print(f"❌ Lỗi xử lý dữ liệu mới: {e}")
    
    def _execute_action(self, action, confidence, current_bar):
        """Thực hiện hành động giao dịch"""
        max_positions = self.config.get('max_realtime_positions', 1)
        current_time = current_bar['datetime']
        current_price = current_bar['close']
        
        print(f"🤖 [{current_time}] Hành động: {action} (Confidence: {confidence:.3f}) @ {current_price}")
        
        if action == 'buy' and len(self.current_positions) < max_positions:
            # Mở vị thế long
            position = {
                'type': 'buy',
                'entry_time': current_time,
                'entry_price': current_price,
                'confidence': confidence
            }
            self.current_positions.append(position)
            print(f"📈 Mở vị thế BUY @ {current_price}")
            
        elif action == 'sell' and len(self.current_positions) < max_positions:
            # Mở vị thế short
            position = {
                'type': 'sell',
                'entry_time': current_time,
                'entry_price': current_price,
                'confidence': confidence
            }
            self.current_positions.append(position)
            print(f"📉 Mở vị thế SELL @ {current_price}")
            
        elif action == 'take' and self.current_positions:
            # Đóng tất cả vị thế
            for position in self.current_positions:
                pnl = self._calculate_pnl(position, current_price)
                
                trade_record = {
                    'type': position['type'],
                    'entry_time': position['entry_time'],
                    'entry_price': position['entry_price'],
                    'exit_time': current_time,
                    'exit_price': current_price,
                    'pnl': pnl,
                    'confidence': position['confidence']
                }
                self.trade_history.append(trade_record)
                
                print(f"💰 Đóng vị thế {position['type'].upper()} @ {current_price} | P&L: {pnl:.2f}")
            
            self.current_positions = []
    
    def _calculate_pnl(self, position, current_price):
        """Tính P&L của vị thế"""
        if position['type'] == 'buy':
            return current_price - position['entry_price']
        else:  # sell
            return position['entry_price'] - current_price
    
    def get_status(self):
        """Lấy trạng thái giao dịch"""
        total_pnl = sum([self._calculate_pnl(pos, 0) for pos in self.current_positions])  # Giả sử giá hiện tại = 0
        
        return {
            'is_trading': self.is_trading,
            'open_positions': len(self.current_positions),
            'total_trades': len(self.trade_history),
            'current_positions': self.current_positions.copy(),
            'trade_history': self.trade_history.copy(),
            'data_status': self.data_manager.get_status()
        }


# ==================== Replay Buffer ====================
class ReplayBuffer:
    """Lưu trữ và lấy mẫu kinh nghiệm để huấn luyện"""
    def __init__(self, max_size=10000):
        self.buffer = deque(maxlen=max_size)

    def add(self, state, action, reward, next_state, done):
        """Thêm kinh nghiệm vào buffer"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Lấy mẫu batch ngẫu nhiên từ buffer"""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))

    def size(self):
        """Trả về kích thước buffer hiện tại"""
        return len(self.buffer)


# ==================== DQN Agent ====================
class DQNAgent:
    """Tác nhân Deep Q-Network với kiến trúc CNN"""
    def __init__(self, state_shape, action_size, config):
        self.state_shape = state_shape  # (50, 35)
        self.action_size = action_size  # 4: hold (giữ), buy (mua), sell (bán), take (chốt)
        self.config = config

        # Siêu tham số
        self.gamma = config['gamma']
        self.epsilon = config['epsilon_start']
        self.epsilon_min = config['epsilon_min']
        self.epsilon_decay = config['epsilon_decay']
        self.learning_rate = config['learning_rate']

        # Bộ đệm phát lại
        self.replay_buffer = ReplayBuffer(config['replay_buffer_size'])

        # Mạng Q
        self.q_network = self._build_model()
        self.target_network = self._build_model()
        self.update_target_network()

        # Thông số huấn luyện
        self.training_loss = []

    def _build_model(self):
        """Xây dựng mạng Q dựa trên CNN"""
        model = keras.Sequential([
            # Lớp đầu vào - reshape để thêm chiều kênh (50, 35) -> (50, 35, 1)
            layers.Input(shape=self.state_shape),
            layers.Reshape((*self.state_shape, 1)),

            # Khối CNN đầu tiên - trích xuất các mẫu cục bộ
            layers.Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same', name='conv_1'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.2),

            # Khối CNN thứ hai - trích xuất đặc trưng mức cao hơn
            layers.Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same', name='conv_2'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.2),

            # Khối CNN thứ ba - trích xuất đặc trưng sâu hơn
            layers.Conv2D(256, kernel_size=(3, 3), activation='relu', padding='same', name='conv_3'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),

            # Làm phẳng cho các lớp dense
            layers.Flatten(),

            # Các lớp dense cho ra quyết định
            layers.Dense(256, activation='relu', name='dense_1'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu', name='dense_2'),
            layers.Dropout(0.3),

            # Lớp đầu ra: Giá trị Q cho từng hành động
            layers.Dense(self.action_size, activation='linear', name='q_values')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse'
        )

        return model

    def update_target_network(self):
        """Sao chép trọng số từ mạng Q sang mạng đích"""
        self.target_network.set_weights(self.q_network.get_weights())

    def select_action(self, state, training=True):
        """Chọn hành động sử dụng chính sách epsilon-greedy"""
        if training and np.random.rand() < self.epsilon:
            # Hành động ngẫu nhiên (khám phá)
            return np.random.randint(self.action_size)
        else:
            # Hành động tốt nhất từ mạng Q (khai thác)
            try:
                state_batch = np.expand_dims(state, axis=0)
                q_values = self.q_network(state_batch, training=False).numpy()[0]
                return np.argmax(q_values)
            except Exception as e:
                print(f"Lỗi khi chọn hành động: {e}")
                # Quay lại hành động ngẫu nhiên
                return np.random.randint(self.action_size)

    def store_experience(self, state, action, reward, next_state, done):
        """Lưu trữ kinh nghiệm trong bộ đệm phát lại"""
        self.replay_buffer.add(state, action, reward, next_state, done)

    def train_on_batch(self):
        """Huấn luyện mạng Q trên một batch từ bộ đệm phát lại"""
        if self.replay_buffer.size() < self.config['batch_size']:
            return None

        # Lấy mẫu batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config['batch_size']
        )

        # Tính toán giá trị Q đích
        # Q(s,a) = r + gamma * max(Q'(s',a'))
        next_q_values = self.target_network.predict(next_states, verbose=0)
        max_next_q = np.max(next_q_values, axis=1)

        # Giá trị Q đích
        target_q_values = self.q_network.predict(states, verbose=0)
        for i in range(len(actions)):
            if dones[i]:
                target_q_values[i][actions[i]] = rewards[i]
            else:
                target_q_values[i][actions[i]] = rewards[i] + self.gamma * max_next_q[i]

        # Huấn luyện mạng Q
        try:
            history = self.q_network.fit(states, target_q_values, epochs=1, verbose=0, batch_size=min(32, len(states)))
            loss = history.history['loss'][0]
            self.training_loss.append(loss)
        except Exception as e:
            print(f"Lỗi huấn luyện: {e}")
            loss = 0
            self.training_loss.append(loss)

        return loss

    def decay_epsilon(self):
        """Giảm tỷ lệ khám phá"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save_model(self, filepath):
        """Lưu trọng số mạng Q"""
        self.q_network.save(filepath)
        print(f"Mô hình đã lưu tại {filepath}")

    def load_model(self, filepath):
        """Tải trọng số mạng Q"""
        self.q_network = keras.models.load_model(filepath)
        self.update_target_network()
        print(f"Mô hình đã tải từ {filepath}")


# ==================== Wrapper Môi trường Giao dịch ====================
class TradingEnvWrapper:
    """Wrapper cho TradingEnvironment để cung cấp cửa sổ quan sát"""
    def __init__(self, data, observation_window=50, max_positions=2,
                 inactivity_threshold=500, reward_threshold=-50, reward_scale=0.01,
                 max_position_bars=10):
        self.observation_window = observation_window
        self.max_positions = max_positions

        # Chuẩn bị dữ liệu
        self.data = data.copy()
        self.feature_columns = [col for col in data.columns if col != 'datetime']
        self.features = self.data[self.feature_columns].values

        # Ngưỡng chấm dứt và tỷ lệ phần thưởng
        self.inactivity_threshold = inactivity_threshold
        self.reward_threshold = reward_threshold
        self.reward_scale = reward_scale
        self.max_position_bars = max_position_bars

        # Tạo môi trường tùy chỉnh sử dụng chỉ số thay vì CSV
        self.env = self._create_environment()

    def _create_environment(self):
        """Tạo môi trường giao dịch với dữ liệu"""
        # Sửa đổi khởi tạo môi trường để sử dụng dữ liệu đã chuẩn bị
        env = TradingEnvironment.__new__(TradingEnvironment)

        # Thiết lập môi trường thủ công
        env.data = self.data[['datetime', 'open', 'close']].copy()
        env.data.reset_index(drop=True, inplace=True)
        env.raw_data = self.data

        env.current_bar = 0
        env.max_bars = len(env.data)
        env.agents = []
        env.terminated_agents = []

        # Đặt ngưỡng chấm dứt và tỷ lệ phần thưởng
        env.inactivity_threshold = self.inactivity_threshold
        env.reward_threshold = self.reward_threshold
        env.reward_scale = self.reward_scale
        env.max_position_bars = self.max_position_bars

        return env

    def reset(self, num_agents=1):
        """Đặt lại môi trường và thêm tác nhân"""
        self.env.current_bar = 0
        self.env.agents = []
        self.env.terminated_agents = []

        # Thêm tác nhân với tỷ lệ phần thưởng
        for _ in range(num_agents):
            self.env.add_agent(self.max_positions, reward_scale=self.reward_scale)

        return self._get_observations()

    def _get_observations(self):
        """Lấy cửa sổ quan sát cho mỗi tác nhân"""
        observations = {}

        current_bar = self.env.current_bar

        # Cần ít nhất observation_window thanh
        if current_bar < self.observation_window:
            # Đệm với số không nếu không đủ lịch sử
            window_start = 0
            padding = self.observation_window - current_bar
        else:
            window_start = current_bar - self.observation_window
            padding = 0

        window_end = current_bar

        # Trích xuất cửa sổ đặc trưng
        feature_window = self.features[window_start:window_end]

        # Đệm nếu cần thiết
        if padding > 0:
            pad_array = np.zeros((padding, len(self.feature_columns)))
            feature_window = np.vstack([pad_array, feature_window])

        # Quan sát giống nhau cho tất cả tác nhân
        observation = feature_window

        for agent in self.env.agents:
            observations[agent.agent_id] = observation.copy()

        return observations

    def step(self, agent_actions):
        """Thực hiện hành động và trả về quan sát, phần thưởng, hoàn thành"""
        # Chuyển đổi chỉ số hành động thành chuỗi hành động
        action_map = {0: 'hold', 1: 'buy', 2: 'sell', 3: 'take'}

        env_actions = {}
        for agent_id, action_idx in agent_actions.items():
            action_str = action_map[action_idx]
            env_actions[agent_id] = (action_str, None)  # None for position_id (take closes all)

        # Execute step in environment
        # Rewards are already normalized by reward_scale in the Agent class
        next_state, rewards, done = self.env.step(env_actions)

        # Get observations for remaining agents
        next_observations = self._get_observations() if not done else {}

        return next_observations, rewards, done

    def get_state(self):
        """Get current environment state"""
        return self.env.get_current_state()

    def get_summary(self):
        """Get environment summary"""
        return self.env.get_summary()

    def close_all_positions(self):
        """Close all agent positions"""
        self.env.close_all_agent_positions()


# ==================== Trainer ====================
class Trainer:
    """Điều phối viên huấn luyện chính với hỗ trợ dữ liệu thời gian thực"""
    def __init__(self, train_data, val_data, config):
        self.train_data = train_data
        self.val_data = val_data
        self.config = config

        # Environment
        self.train_env = TradingEnvWrapper(
            train_data,
            observation_window=config['observation_window'],
            max_positions=config['max_positions'],
            inactivity_threshold=config.get('inactivity_threshold', 200),
            reward_threshold=config.get('reward_threshold', -100),
            reward_scale=config.get('reward_scale', 0.01),
            max_position_bars=config.get('max_position_bars', 10)
        )
        self.val_env = TradingEnvWrapper(
            val_data,
            observation_window=config['observation_window'],
            max_positions=config['max_positions'],
            inactivity_threshold=config.get('inactivity_threshold', 200),
            reward_threshold=config.get('reward_threshold', -100),
            reward_scale=config.get('reward_scale', 0.01),
            max_position_bars=config.get('max_position_bars', 10)
        )

        # DQN Agent
        state_shape = (config['observation_window'], len(train_data.columns) - 1)  # -1 for datetime
        action_size = 4  # hold, buy, sell, take
        self.dqn_agent = DQNAgent(state_shape, action_size, config)
        
        # Quản lý dữ liệu thời gian thực
        self.realtime_manager = None
        self.realtime_trader = None
        if config.get('realtime_mode', False) and TVDATAFEED_AVAILABLE:
            self.realtime_manager = RealtimeDataManager(config)
            print("🟢 Chế độ dữ liệu thời gian thực: BẬT")

        # Live Dashboard (optional)
        self.dashboard = None
        if config.get('enable_dashboard', False):
            try:
                self.dashboard = TradingLiveDashboard(enable=True)
                print("Live Dashboard: ENABLED")
            except Exception as e:
                print(f"Warning: Could not initialize dashboard: {e}")
                self.dashboard = None

        # Training history
        self.history = {
            'episodes': [],
            'avg_rewards': [],
            'best_rewards': [],
            'val_rewards': [],
            'losses': []
        }

        # Best model tracking
        self.best_val_reward = -float('inf')
        self.best_episode_reward = -float('inf')  # Track best reward for dashboard updates

        # Create save directory
        os.makedirs(config['model_save_path'], exist_ok=True)

    def run_episode(self, env, training=True, episode_num=0, total_episodes=0):
        """Run one episode"""
        # Reset environment
        observations = env.reset(num_agents=self.config['num_agents_per_episode'])

        # Initialize dashboard for this episode
        if self.dashboard and training:
            self.dashboard.start_episode(episode_num, total_episodes)

        episode_data = {
            'rewards': [],
            'actions': [],
            'trades': []
        }

        step_count = 0
        max_steps = len(env.features) - env.observation_window

        # Progress tracking
        last_progress_print = 0
        progress_interval = max(1, max_steps // 20)  # Print 20 times per episode
        last_dashboard_refresh = 0
        dashboard_refresh_interval = max(1, max_steps // 100)  # Refresh dashboard 100 times per episode

        while step_count < max_steps:
            # Select actions for each agent
            agent_actions = {}
            for agent_id, obs in observations.items():
                action = self.dqn_agent.select_action(obs, training=training)
                agent_actions[agent_id] = action
                episode_data['actions'].append(action)

            # Execute actions
            next_observations, rewards, done = env.step(agent_actions)

            # Store experiences (if training)
            if training:
                for agent_id in observations.keys():
                    if agent_id in next_observations:
                        # Agent still active
                        self.dqn_agent.store_experience(
                            observations[agent_id],
                            agent_actions[agent_id],
                            rewards.get(agent_id, 0),
                            next_observations[agent_id],
                            False
                        )
                    else:
                        # Agent terminated
                        # Use zeros as dummy next state
                        dummy_next_state = np.zeros_like(observations[agent_id])
                        self.dqn_agent.store_experience(
                            observations[agent_id],
                            agent_actions[agent_id],
                            rewards.get(agent_id, 0),
                            dummy_next_state,
                            True
                        )

            # Collect rewards
            episode_data['rewards'].extend(rewards.values())

            # Update observations
            observations = next_observations

            # Check if all agents terminated - stop episode immediately
            if len(observations) == 0:
                break

            # DON'T train on every step - only collect experiences!
            # Training happens AFTER the episode ends

            step_count += 1

            # Print progress during episode
            if training and (step_count - last_progress_print >= progress_interval):
                active_count = len(observations)
                step_progress = (step_count / max_steps) * 100
                print(f"    Step {step_count}/{max_steps} ({step_progress:.1f}%) | Active agents: {active_count} | Buffer: {self.dqn_agent.replay_buffer.size()}", end='\r')
                last_progress_print = step_count

            # Keep dashboard responsive during training
            if self.dashboard and (step_count - last_dashboard_refresh >= dashboard_refresh_interval):
                self.dashboard.keep_responsive()
                last_dashboard_refresh = step_count

            if done:
                break

        # Clear progress line
        if training:
            print(" " * 120, end='\r')  # Clear the progress line

        # Close all positions
        env.close_all_positions()

        # Train on collected experiences (AFTER episode completes)
        if training and self.dqn_agent.replay_buffer.size() >= self.config['batch_size']:
            # Train multiple times on the collected experiences
            num_training_iterations = min(50, max(10, step_count // 100))  # 10-50 iterations based on episode length

            for _ in range(num_training_iterations):
                self.dqn_agent.train_on_batch()

        # Calculate statistics
        summary = env.get_summary()
        avg_reward = np.mean(episode_data['rewards']) if episode_data['rewards'] else 0
        total_reward = sum(episode_data['rewards'])

        # Count trades and win rate
        all_agents = env.env.agents + env.env.terminated_agents
        total_trades = sum(len(agent.closed_positions) for agent in all_agents)
        winning_trades = sum(1 for agent in all_agents
                           for pos in agent.closed_positions if pos.reward > 0)
        win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

        # Update dashboard only if this episode has better performance
        if self.dashboard and training:
            current_best_reward = summary['best_reward']

            # Only update dashboard if we have a new best performance
            if current_best_reward > self.best_episode_reward:
                self.best_episode_reward = current_best_reward

                # Extract final best agent data
                agent_data = extract_best_agent_data(env)
                price_data = extract_price_data(env, window_size=200)

                # Get final statistics
                avg_loss = np.mean(self.dqn_agent.training_loss[-100:]) if self.dqn_agent.training_loss else 0
                final_stats = {
                    'active_agents': summary['active_agents'],
                    'terminated_agents': summary['terminated_agents'],
                    'current_step': step_count,
                    'epsilon': self.dqn_agent.epsilon,
                    'loss': avg_loss
                }
                final_stats.update(agent_data['stats'])

                # Update dashboard with new best performance
                self.dashboard.update_best_agent(
                    price_data,
                    agent_data['trades'],
                    agent_data['equity_curve'],
                    final_stats,
                    trade_durations=agent_data.get('trade_durations', []),
                    trade_pnls=agent_data.get('trade_pnls', [])
                )
                print(f"  [DASHBOARD UPDATED] New best reward: {current_best_reward:.2f}")

        return {
            'avg_reward': avg_reward,
            'total_reward': total_reward,
            'best_reward': summary['best_reward'],
            'active_agents': summary['active_agents'],
            'terminated_agents': summary['terminated_agents'],
            'total_trades': total_trades,
            'win_rate': win_rate
        }

    def train(self):
        """Main training loop"""
        print("=" * 60)
        print("Starting Deep Q-Learning Training")
        print("=" * 60)
        print(f"Episodes: {self.config['num_episodes']}")
        print(f"Agents per episode: {self.config['num_agents_per_episode']}")
        print(f"Observation window: {self.config['observation_window']}")
        print(f"Training data size: {len(self.train_data)}")
        print(f"Validation data size: {len(self.val_data)}")
        print("=" * 60)

        for episode in range(1, self.config['num_episodes'] + 1):
            episode_start = time.time()

            # Run training episode
            train_stats = self.run_episode(
                self.train_env,
                training=True,
                episode_num=episode,
                total_episodes=self.config['num_episodes']
            )

            # Decay epsilon
            self.dqn_agent.decay_epsilon()

            # Update target network
            if episode % self.config['target_update_freq'] == 0:
                self.dqn_agent.update_target_network()

            # Validation
            if episode % self.config['validation_freq'] == 0:
                val_stats = self.run_episode(self.val_env, training=False)
                val_reward = val_stats['best_reward']

                # Save best model
                if val_reward > self.best_val_reward:
                    self.best_val_reward = val_reward
                    model_path = os.path.join(
                        self.config['model_save_path'],
                        'best_dqn_model.h5'
                    )
                    self.dqn_agent.save_model(model_path)
                    print(f"  [NEW BEST] Validation reward: {val_reward:.2f}")
            else:
                val_reward = None

            # Get average loss
            avg_loss = np.mean(self.dqn_agent.training_loss[-100:]) if self.dqn_agent.training_loss else 0

            # Store history
            self.history['episodes'].append(episode)
            self.history['avg_rewards'].append(train_stats['avg_reward'])
            self.history['best_rewards'].append(train_stats['best_reward'])
            self.history['val_rewards'].append(val_reward)
            self.history['losses'].append(avg_loss)

            # Print progress
            episode_time = time.time() - episode_start
            progress_pct = (episode / self.config['num_episodes']) * 100

            # Create progress bar (using ASCII characters for Windows compatibility)
            bar_length = 30
            filled = int(bar_length * episode / self.config['num_episodes'])
            bar = '=' * filled + '-' * (bar_length - filled)

            print(f"\n[{bar}] {progress_pct:.1f}%")
            print(f"Episode {episode}/{self.config['num_episodes']} | Time: {episode_time:.1f}s")
            print(f"  Rewards -> Avg: {train_stats['avg_reward']:.2f} | Best: {train_stats['best_reward']:.2f}")
            print(f"  Agents  -> Active: {train_stats['active_agents']} | Terminated: {train_stats['terminated_agents']}")
            print(f"  Trading -> Trades: {train_stats['total_trades']} | Win Rate: {train_stats['win_rate']:.1f}%")
            print(f"  Learning-> Epsilon: {self.dqn_agent.epsilon:.4f} | Loss: {avg_loss:.4f}")
            print(f"  Buffer  -> Size: {self.dqn_agent.replay_buffer.size()}/{self.config['replay_buffer_size']}")

            if val_reward is not None:
                print(f"  Validation -> Reward: {val_reward:.2f} | Best So Far: {self.best_val_reward:.2f}")

        # Save final model
        final_model_path = os.path.join(
            self.config['model_save_path'],
            'final_dqn_model.h5'
        )
        self.dqn_agent.save_model(final_model_path)

        # Save training history
        history_path = os.path.join(
            self.config['model_save_path'],
            'training_history.json'
        )
        with open(history_path, 'w') as f:
            json.dump(self.history, f, indent=2)

        # Save config
        config_path = os.path.join(
            self.config['model_save_path'],
            'model_config.json'
        )
        with open(config_path, 'w') as f:
            json.dump(self.config, f, indent=2)

        print("\n" + "=" * 70)
        print("TRAINING COMPLETE!")
        print("=" * 70)
        print(f"Total Episodes: {self.config['num_episodes']}")
        print(f"Best Validation Reward: {self.best_val_reward:.2f}")
        print(f"Final Epsilon: {self.dqn_agent.epsilon:.4f}")
        print(f"Total Experiences Collected: {self.dqn_agent.replay_buffer.size()}")
        print(f"\nModels saved to: {self.config['model_save_path']}")
        print(f"  - best_dqn_model.h5 (Best validation performance)")
        print(f"  - final_dqn_model.h5 (Final model)")
        print(f"  - training_history.json (All metrics)")
        print(f"  - model_config.json (Hyperparameters)")

        # Export best agent trade history
        print("\n" + "=" * 70)
        print("Exporting best agent trade history...")
        print("=" * 70)
        trade_history_path = os.path.join(
            self.config['model_save_path'],
            'best_agent_trade_history.csv'
        )
        try:
            # Run final validation to get best agent
            val_stats = self.run_episode(self.val_env, training=False)
            trade_df = export_trade_history(self.val_env, trade_history_path)
        except Exception as e:
            print(f"Error exporting trade history: {e}")

        # Save dashboard image
        if self.dashboard:
            print("\n" + "=" * 70)
            print("Saving dashboard image...")
            print("=" * 70)
            dashboard_image_path = os.path.join(
                self.config['model_save_path'],
                'best_agent_dashboard.png'
            )
            self.dashboard.save_image(dashboard_image_path)

        # Close dashboard if enabled
        if self.dashboard:
            print(f"\nDashboard will remain open. Close the window when done viewing.")
            # Keep dashboard window open - user can close it manually
            # self.dashboard.close()  # Uncomment this to auto-close

        print("=" * 70)


# ==================== Utility Functions ====================
def create_realtime_config(base_config):
    """Tạo cấu hình cho chế độ dữ liệu thời gian thực"""
    realtime_config = base_config.copy()
    realtime_config.update({
        'realtime_mode': True,
        'data_source': 'tradingview',
        'update_interval': 300,  # 5 phút
        'realtime_buffer_size': 2000,
        'auto_retrain': True,
        'retrain_threshold': 50,
        'realtime_trading': False,  # Tắt giao dịch thật mặc định
        'max_realtime_positions': 1
    })
    return realtime_config

def demo_realtime_data():
    """Demo chế độ dữ liệu thời gian thực"""
    if not TVDATAFEED_AVAILABLE:
        print("❌ tvdatafeed không khả dụng - không thể demo dữ liệu thời gian thực")
        return
    
    print("=" * 70)
    print("DEMO DỮ LIỆU THỜI GIAN THỰC")
    print("=" * 70)
    
    # Tạo cấu hình thời gian thực
    rt_config = create_realtime_config(CONFIG)
    
    # Khởi tạo data manager
    data_manager = RealtimeDataManager(rt_config)
    
    def on_new_data(new_bars, latest_data):
        print(f"📊 Nhận được {new_bars} bars mới, tổng cộng: {len(latest_data)}")
        if len(latest_data) > 0:
            latest_bar = latest_data.iloc[-1]
            print(f"   Bars mới nhất: {latest_bar['datetime']} | Close: {latest_bar['close']:.2f}")
    
    data_manager.set_new_data_callback(on_new_data)
    
    # Bắt đầu luồng dữ liệu
    if data_manager.start_realtime_feed(symbol='GC1!', exchange='COMEX'):
        print("✅ Đang chạy demo trong 60 giây...")
        print("   Nhấn Ctrl+C để dừng sớm")
        
        try:
            time.sleep(60)  # Chạy demo 1 phút
        except KeyboardInterrupt:
            print("\n⏹️ Dừng demo bởi người dùng")
        
        data_manager.stop_realtime_feed()
        
        # Hiển thị thống kê
        status = data_manager.get_status()
        print(f"\n📊 Thống kê demo:")
        print(f"   Buffer size: {status['buffer_size']}")
        print(f"   Last update: {status['last_update']}")
    
    print("=" * 70)

def demo_realtime_trading():
    """Demo giao dịch thời gian thực"""
    if not TVDATAFEED_AVAILABLE:
        print("❌ tvdatafeed không khả dụng - không thể demo giao dịch thời gian thực")
        return
    
    print("=" * 70)
    print("DEMO GIAO DỊCH THỜI GIAN THỰC")
    print("=" * 70)
    print("⚠️  ĐÂY CHỈ LÀ DEMO - KHÔNG GIAO DỊCH THẬT")
    print("=" * 70)
    
    # Kiểm tra mô hình có tồn tại không
    model_path = os.path.join(CONFIG['model_save_path'], 'best_dqn_model.h5')
    if not os.path.exists(model_path):
        print(f"❌ Không tìm thấy mô hình tại {model_path}")
        print("   Vui lòng huấn luyện mô hình trước")
        return
    
    # Tạo cấu hình giao dịch thời gian thực
    rt_config = create_realtime_config(CONFIG)
    rt_config['realtime_trading'] = True
    
    # Khởi tạo trader
    trader = RealtimeTrader(model_path, rt_config)
    
    # Bắt đầu giao dịch demo
    if trader.start_trading(symbol='GC1!', exchange='COMEX'):
        print("✅ Đang chạy giao dịch demo trong 120 giây...")
        print("   Nhấn Ctrl+C để dừng sớm")
        
        try:
            # Hiển thị trạng thái định kỳ
            for i in range(24):  # 2 phút, mỗi 5 giây hiển thị 1 lần
                time.sleep(5)
                status = trader.get_status()
                print(f"📊 [{datetime.now().strftime('%H:%M:%S')}] "
                      f"Vị thế: {status['open_positions']} | "
                      f"Giao dịch: {status['total_trades']} | "
                      f"Data: {status['data_status']['buffer_size']} bars")
                
        except KeyboardInterrupt:
            print("\n⏹️ Dừng giao dịch demo bởi người dùng")
        
        trader.stop_trading()
        
        # Hiển thị kết quả
        final_status = trader.get_status()
        print(f"\n📊 Kết quả demo:")
        print(f"   Tổng giao dịch: {final_status['total_trades']}")
        if final_status['trade_history']:
            total_pnl = sum([trade['pnl'] for trade in final_status['trade_history']])
            print(f"   P&L tổng cộng: {total_pnl:.2f}")
            print(f"   Giao dịch gần nhất:")
            for trade in final_status['trade_history'][-3:]:  # 3 giao dịch cuối
                print(f"     {trade['type'].upper()} @ {trade['entry_price']:.2f} -> {trade['exit_price']:.2f} | P&L: {trade['pnl']:.2f}")
    
    print("=" * 70)

# ==================== Main ====================
if __name__ == "__main__":
    import sys
    
    # Kiểm tra tham số dòng lệnh
    if len(sys.argv) > 1:
        mode = sys.argv[1].lower()
        
        if mode == 'demo-data':
            demo_realtime_data()
            sys.exit(0)
        elif mode == 'demo-trading':
            demo_realtime_trading()
            sys.exit(0)
        elif mode == 'realtime':
            print("🟢 Chế độ huấn luyện với dữ liệu thời gian thực")
            CONFIG.update(create_realtime_config(CONFIG))
        elif mode == 'help':
            print("Cách sử dụng:")
            print("  python c_TrainModel.py               - Huấn luyện thông thường")
            print("  python c_TrainModel.py demo-data     - Demo dữ liệu thời gian thực")
            print("  python c_TrainModel.py demo-trading  - Demo giao dịch thời gian thực")
            print("  python c_TrainModel.py realtime      - Huấn luyện với dữ liệu thời gian thực")
            print("  python c_TrainModel.py help          - Hiển thị trợ giúp")
            sys.exit(0)
    
    print("=" * 70)
    print("HUẤN LUYỆN MÔ HÌNH DQN")
    print("=" * 70)
    
    # Kiểm tra chế độ dữ liệu
    data_source = CONFIG.get('data_source', 'file')
    print(f"📊 Nguồn dữ liệu: {data_source}")
    print(f"🕒 Chế độ thời gian thực: {'BẬT' if CONFIG.get('realtime_mode', False) else 'TẮT'}")
    
    if CONFIG.get('realtime_mode', False) and not TVDATAFEED_AVAILABLE:
        print("❌ Chế độ thời gian thực yêu cầu tvdatafeed")
        print("   Cài đặt: pip install tvdatafeed")
        print("   Chuyển về chế độ file...")
        CONFIG['realtime_mode'] = False
        CONFIG['data_source'] = 'file'
    
    # Tải dữ liệu
    if CONFIG.get('data_source', 'file') == 'tradingview' and TVDATAFEED_AVAILABLE:
        print("📡 Đang tải dữ liệu từ TradingView...")
        
        # Lấy dữ liệu từ TradingView
        raw_data = get_tv_data(symbol='GC1!', exchange='COMEX', n_bars=5000)
        if raw_data is not None:
            # Xử lý dữ liệu
            raw_data.reset_index(inplace=True)
            if 'datetime' not in raw_data.columns:
                raw_data['datetime'] = raw_data.index
            
            # Thêm indicators
            data = add_indicators(raw_data)
            data = data.dropna()
            
            # Scaling
            if len(data) >= 300:
                data = rolling_window_scaler(
                    data, 
                    window=300,
                    exclude_cols=['open', 'high', 'low', 'close', 'Volume', 'time_of_day', 'datetime']
                )
            
            print(f"✅ Đã tải {len(data)} bars từ TradingView")
        else:
            print("❌ Không thể tải dữ liệu từ TradingView, chuyển sang file local")
            CONFIG['data_source'] = 'file'
    
    if CONFIG.get('data_source', 'file') == 'file':
        print("📂 Đang tải dữ liệu từ file...")
        data_path = 'processed_data_with_indicators.csv'
        data = pd.read_csv(data_path)
        print(f"✅ Đã tải {len(data)} rows từ {data_path}")

    print(f"📊 Dữ liệu: {data.shape}")
    print(f"📋 Cột: {list(data.columns[:5])}... (hiển thị 5 đầu)")

    # Chuyển đổi datetime
    data['datetime'] = pd.to_datetime(data['datetime'])

    # Chia dữ liệu: 70% train, 30% validation
    split_idx = int(len(data) * CONFIG['train_split'])
    train_data = data.iloc[:split_idx].reset_index(drop=True)
    val_data = data.iloc[split_idx:].reset_index(drop=True)

    print(f"🏋️ Dữ liệu huấn luyện: {len(train_data)} rows")
    print(f"🧪 Dữ liệu validation: {len(val_data)} rows")

    # Kiểm tra NaN
    nan_count = train_data.isna().sum().sum()
    if nan_count > 0:
        print(f"⚠️ CẢNH BÁO: Dữ liệu chứa {nan_count} giá trị NaN")
        print("🔧 Đang điền giá trị NaN bằng 0...")
        train_data = train_data.fillna(0)
        val_data = val_data.fillna(0)

    # Tạo trainer
    print("🤖 Đang khởi tạo trainer...")
    trainer = Trainer(train_data, val_data, CONFIG)

    # Bắt đầu huấn luyện
    print("🚀 Bắt đầu huấn luyện...")
    trainer.train()
