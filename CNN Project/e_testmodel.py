"""
Test Model - Đánh giá mô hình DQN đã huấn luyện trên toàn bộ dataset
Tải mô hình tốt nhất từ D:\\Python Projects\\saved_model\\best_dqn_model.h5
và chạy trên toàn bộ dữ liệu vàng gold_1month_20251117_171927.csv
Tạo dashboard trực quan và lưu lịch sử giao dịch vào tradehistory.csv
"""

import numpy as np
import pandas as pd

# Import TensorFlow với xử lý lỗi
try:
    import tensorflow as tf
    keras = tf.keras
    print("✅ TensorFlow import thành công!")
except ImportError as e:
    print(f"❌ Không thể import TensorFlow: {e}")
    print("💡 Cài đặt bằng: pip install tensorflow")
    raise

import os
import time

try:
    from c_TrainModel import TradingEnvWrapper, DQNAgent, CONFIG
    from d_SimulatorGame import TradingLiveDashboard, extract_best_agent_data, extract_price_data, export_trade_history
except ImportError as e:
    print(f"❌ Lỗi import module: {e}")
    print("💡 Đảm bảo tất cả files có trong cùng thư mục")
    raise


# ==================== Cấu hình Test ====================
TEST_CONFIG = {
    'data_path': 'gold_1month_20251117_171927.csv',
    'model_path': 'saved_model\\best_dqn_model.h5',
    'observation_window': 50,
    'max_positions': 2,
    'inactivity_threshold': 999999,  # Tắt - không dừng sớm do không hoạt động
    'reward_threshold': -999999,      # Tắt - không dừng sớm do drawdown
    'reward_scale': 0.01,
    'max_position_bars': 10,
    'enable_dashboard': True,  # Tắt trong quá trình test để tăng tốc - chỉ hiển thị kết quả cuối
    'results_save_path': 'D:\\CNN Project\\test_results',
    'trade_history_path': 'D:\\CNN Project\\tradehistory.csv'
}


# ==================== Trình chạy Test ====================
class ModelTester:
    """Kiểm tra mô hình đã huấn luyện trên toàn bộ dataset"""

    def __init__(self, config):
        self.config = config

        # Tạo thư mục kết quả
        os.makedirs(config['results_save_path'], exist_ok=True)

        # Tải dữ liệu
        print("=" * 70)
        print("ĐANG TẢI DỮ LIỆU")
        print("=" * 70)
        print(f"Đường dẫn dữ liệu: {config['data_path']}")

        self.data = pd.read_csv(config['data_path'])
        print(f"Dữ liệu đã tải: {self.data.shape}")
        print(f"Các cột: {list(self.data.columns)}")

        # Chuyển đổi cột datetime sang định dạng datetime
        self.data['datetime'] = pd.to_datetime(self.data['datetime'])

        # Xử lý giá trị NaN
        nan_count = self.data.isna().sum().sum()
        if nan_count > 0:
            print(f"CẢNH BÁO: Dữ liệu chứa {nan_count} giá trị NaN")
            print("Đang điền giá trị NaN bằng 0...")
            self.data = self.data.fillna(0)

        # Tạo môi trường
        print("\nĐang tạo môi trường test...")
        self.env = TradingEnvWrapper(
            self.data,
            observation_window=config['observation_window'],
            max_positions=config['max_positions'],
            inactivity_threshold=config['inactivity_threshold'],
            reward_threshold=config['reward_threshold'],
            reward_scale=config['reward_scale'],
            max_position_bars=config['max_position_bars']
        )

        # Tải mô hình
        print("\n" + "=" * 70)
        print("ĐANG TẢI MÔ HÌNH")
        print("=" * 70)
        print(f"Đường dẫn mô hình: {config['model_path']}")

        # Tạo DQN agent
        state_shape = (config['observation_window'], len(self.data.columns) - 1)  # -1 cho datetime
        action_size = 4  # hold (giữ), buy (mua), sell (bán), take (chốt)

        # Tạo cấu hình tối thiểu cho DQN agent (chỉ cần cấu trúc mô hình)
        agent_config = {
            'gamma': 0.95,
            'epsilon_start': 0.0,  # Không khám phá trong quá trình test
            'epsilon_min': 0.0,
            'epsilon_decay': 1.0,
            'learning_rate': 0.001,
            'replay_buffer_size': 10000,
            'batch_size': 64
        }

        self.agent = DQNAgent(state_shape, action_size, agent_config)

        # Load the trained model
        try:
            # Tải với compile=False để tránh lỗi loss function
            self.agent.q_network = keras.models.load_model(config['model_path'], compile=False)
            # Biên dịch lại với optimizer và loss đúng
            self.agent.q_network.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='mse'
            )
            self.agent.update_target_network()
            print(f"[OK] Mô hình đã tải thành công!")
            print(f"     Kiến trúc mô hình: {len(self.agent.q_network.layers)} layers")
        except Exception as e:
            print(f"[LỖI] Lỗi khi tải mô hình: {e}")
            raise

        # Tạo dashboard
        self.dashboard = None
        if config.get('enable_dashboard', False):
            try:
                self.dashboard = TradingLiveDashboard(enable=True)
                print("\n[OK] Live Dashboard: ĐÃ KÍCH HOẠT")
            except Exception as e:
                print(f"\n[CẢNH BÁO] Không thể khởi tạo dashboard: {e}")
                self.dashboard = None

        print("\n" + "=" * 70)
        print("THIẾT LẬP HOÀN TẤT")
        print("=" * 70)

    def run_test(self):
        """Chạy mô hình trên toàn bộ dataset"""
        print("\n" + "=" * 70)
        print("ĐANG CHẠY TEST")
        print("=" * 70)
        print(f"Kích thước dataset: {len(self.data)} bars")
        print(f"Chế độ test: Không khám phá (epsilon = 0.0)")
        print("=" * 70)

        # Reset môi trường với một agent duy nhất
        observations = self.env.reset(num_agents=1)

        # Khởi tạo dashboard
        if self.dashboard:
            self.dashboard.start_episode(episode_num=1, total_episodes=1)

        # Vòng lặp test
        step_count = 0
        max_steps = len(self.env.features) - self.env.observation_window

        # Theo dõi tiến trình
        last_progress_print = 0
        progress_interval = max(1, max_steps // 20)  # In 20 lần
        last_dashboard_refresh = 0
        dashboard_refresh_interval = max(1, max_steps // 100)  # Refresh dashboard 100 lần

        start_time = time.time()

        while step_count < max_steps:
            # Chọn hành động cho mỗi agent (không khám phá)
            agent_actions = {}
            for agent_id, obs in observations.items():
                action = self.agent.select_action(obs, training=False)  # training=False nghĩa là không khám phá
                agent_actions[agent_id] = action

            # Thực thi hành động
            next_observations, rewards, done = self.env.step(agent_actions)

            # Cập nhật observations
            observations = next_observations

            # Kiểm tra nếu tất cả agent đã kết thúc
            if len(observations) == 0:
                print("\n[CẢNH BÁO] Tất cả agent đã kết thúc sớm!")
                break

            step_count += 1

            # In tiến trình
            if step_count - last_progress_print >= progress_interval:
                elapsed_time = time.time() - start_time
                steps_per_sec = step_count / elapsed_time if elapsed_time > 0 else 0
                eta_seconds = (max_steps - step_count) / steps_per_sec if steps_per_sec > 0 else 0

                step_progress = (step_count / max_steps) * 100
                print(f"  Tiến trình: {step_progress:.1f}% ({step_count}/{max_steps}) | "
                      f"Tốc độ: {steps_per_sec:.1f} steps/sec | Còn lại: {eta_seconds:.0f}s", end='\r')
                last_progress_print = step_count

            # Giữ dashboard phản hồi
            if self.dashboard and (step_count - last_dashboard_refresh >= dashboard_refresh_interval):
                self.dashboard.keep_responsive()
                last_dashboard_refresh = step_count

            if done:
                break

        # Xóa dòng tiến trình
        print(" " * 120, end='\r')

        # Đóng tất cả positions
        self.env.close_all_positions()

        # Calculate test duration
        test_duration = time.time() - start_time

        # Get statistics
        summary = self.env.get_summary()
        all_agents = self.env.env.agents + self.env.env.terminated_agents

        print("\n" + "=" * 70)
        print("TEST COMPLETE")
        print("=" * 70)
        print(f"Test duration: {test_duration:.2f} seconds")
        print(f"Steps completed: {step_count}/{max_steps}")
        print(f"Steps per second: {step_count/test_duration:.1f}")
        print()

        # Print agent statistics
        if all_agents:
            best_agent = max(all_agents, key=lambda a: a.cumulative_reward)

            total_trades = len(best_agent.closed_positions)
            long_trades = sum(1 for p in best_agent.closed_positions if p.action == 'buy')
            short_trades = sum(1 for p in best_agent.closed_positions if p.action == 'sell')
            winning_trades = sum(1 for p in best_agent.closed_positions if p.reward > 0)
            losing_trades = sum(1 for p in best_agent.closed_positions if p.reward <= 0)
            win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0

            total_profit = sum(p.reward for p in best_agent.closed_positions if p.reward > 0)
            total_loss = sum(p.reward for p in best_agent.closed_positions if p.reward < 0)
            avg_win = total_profit / winning_trades if winning_trades > 0 else 0
            avg_loss = total_loss / losing_trades if losing_trades > 0 else 0

            print("TRADING RESULTS")
            print("=" * 70)
            print(f"Total Trades:     {total_trades}")
            print(f"  Long Trades:    {long_trades}")
            print(f"  Short Trades:   {short_trades}")
            print(f"Winning Trades:   {winning_trades} ({win_rate:.1f}%)")
            print(f"Losing Trades:    {losing_trades}")
            print()
            print(f"Cumulative Reward: {best_agent.cumulative_reward:.2f}")
            print(f"Peak Reward:       {best_agent.peak_reward:.2f}")
            print(f"Total Profit:      {total_profit:.2f}")
            print(f"Total Loss:        {total_loss:.2f}")
            print(f"Average Win:       {avg_win:.2f}")
            print(f"Average Loss:      {avg_loss:.2f}")

            if winning_trades > 0 and losing_trades > 0:
                profit_factor = abs(total_profit / total_loss)
                print(f"Profit Factor:     {profit_factor:.2f}")

            print("=" * 70)

        # Update dashboard with final results
        if self.dashboard:
            print("\n" + "=" * 70)
            print("UPDATING DASHBOARD")
            print("=" * 70)

            # Extract data for dashboard
            agent_data = extract_best_agent_data(self.env)
            price_data = extract_price_data(self.env, window_size=min(500, len(self.data)))

            # Get final statistics
            final_stats = {
                'episode': 1,
                'total_episodes': 1,
                'active_agents': summary['active_agents'],
                'terminated_agents': summary['terminated_agents'],
                'current_step': step_count,
                'epsilon': 0.0,  # No exploration during testing
                'loss': 0.0  # No training during testing
            }
            final_stats.update(agent_data['stats'])

            # Update dashboard
            self.dashboard.update_best_agent(
                price_data,
                agent_data['trades'],
                agent_data['equity_curve'],
                final_stats,
                trade_durations=agent_data.get('trade_durations', []),
                trade_pnls=agent_data.get('trade_pnls', [])
            )

            # Save dashboard image
            dashboard_image_path = os.path.join(
                self.config['results_save_path'],
                'test_dashboard.png'
            )
            self.dashboard.save_image(dashboard_image_path)
            print(f"[OK] Dashboard image saved to: {dashboard_image_path}")

        # Export trade history
        print("\n" + "=" * 70)
        print("EXPORTING TRADE HISTORY")
        print("=" * 70)

        try:
            trade_df = export_trade_history(self.env, self.config['trade_history_path'])
            print(f"[OK] Trade history saved to: {self.config['trade_history_path']}")
        except Exception as e:
            print(f"[ERROR] Error exporting trade history: {e}")

        # Save test summary
        print("\n" + "=" * 70)
        print("SAVING TEST SUMMARY")
        print("=" * 70)

        summary_path = os.path.join(
            self.config['results_save_path'],
            'test_summary.txt'
        )

        with open(summary_path, 'w') as f:
            f.write("=" * 70 + "\n")
            f.write("MODEL TEST SUMMARY\n")
            f.write("=" * 70 + "\n\n")
            f.write(f"Model Path: {self.config['model_path']}\n")
            f.write(f"Data Path: {self.config['data_path']}\n")
            f.write(f"Test Date: {pd.Timestamp.now()}\n\n")
            f.write(f"Dataset Size: {len(self.data)} bars\n")
            f.write(f"Steps Completed: {step_count}/{max_steps}\n")
            f.write(f"Test Duration: {test_duration:.2f} seconds\n\n")

            if all_agents:
                f.write("=" * 70 + "\n")
                f.write("TRADING RESULTS\n")
                f.write("=" * 70 + "\n")
                f.write(f"Total Trades:     {total_trades}\n")
                f.write(f"  Long Trades:    {long_trades}\n")
                f.write(f"  Short Trades:   {short_trades}\n")
                f.write(f"Winning Trades:   {winning_trades} ({win_rate:.1f}%)\n")
                f.write(f"Losing Trades:    {losing_trades}\n\n")
                f.write(f"Cumulative Reward: {best_agent.cumulative_reward:.2f}\n")
                f.write(f"Peak Reward:       {best_agent.peak_reward:.2f}\n")
                f.write(f"Total Profit:      {total_profit:.2f}\n")
                f.write(f"Total Loss:        {total_loss:.2f}\n")
                f.write(f"Average Win:       {avg_win:.2f}\n")
                f.write(f"Average Loss:      {avg_loss:.2f}\n")

                if winning_trades > 0 and losing_trades > 0:
                    profit_factor = abs(total_profit / total_loss)
                    f.write(f"Profit Factor:     {profit_factor:.2f}\n")

        print(f"[OK] Test summary saved to: {summary_path}")

        # Keep dashboard open
        if self.dashboard:
            print("\n" + "=" * 70)
            print("Dashboard window is open. Close it when done viewing.")
            print("=" * 70)
            print("\nPress Enter to close and exit (or close the dashboard window manually)...")
            try:
                input()
            except (EOFError, KeyboardInterrupt):
                # Handle non-interactive runs or Ctrl+C
                pass

        print("\n" + "=" * 70)
        print("ALL DONE!")
        print("=" * 70)


# ==================== Main ====================
if __name__ == "__main__":
    print("\n" + "=" * 70)
    print("MODEL TESTING SCRIPT")
    print("=" * 70)
    print(f"Model: {TEST_CONFIG['model_path']}")
    print(f"Data:  {TEST_CONFIG['data_path']}")
    print("=" * 70)

    # Create tester
    tester = ModelTester(TEST_CONFIG)

    # Run test
    tester.run_test()
