"""
Trading Live Dashboard - Trực quan hóa thời gian thực trong quá trình huấn luyện
Sử dụng matplotlib cho cập nhật trực tiếp nhẹ và mượt mà
"""

# Import matplotlib với xử lý lỗi
try:
    import matplotlib
    matplotlib.use('TkAgg')  # Sử dụng backend TkAgg cho Windows
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    from matplotlib.patches import Rectangle
    from matplotlib.animation import FuncAnimation
    print("✅ Matplotlib import thành công!")
except ImportError as e:
    print(f"❌ Không thể import matplotlib: {e}")
    print("💡 Cài đặt bằng: pip install matplotlib")
    # Tạo mock classes
    class plt:
        @staticmethod
        def ion(): pass
        @staticmethod
        def style(): pass
        @staticmethod
        def figure(*args, **kwargs): return None
        @staticmethod
        def tight_layout(): pass
    
    class gridspec:
        @staticmethod
        def GridSpec(*args, **kwargs): return None

import numpy as np
import pandas as pd
from collections import deque
import threading


class TradingLiveDashboard:
    """
    Dashboard trực tiếp nhẹ cho trực quan hóa huấn luyện
    - Biểu đồ giá với mũi tên mua/bán
    - Biểu đồ vốn chủ sở hữu và drawdown
    - Bảng thống kê
    - Cập nhật thời gian thực trong quá trình huấn luyện
    """

    def __init__(self, enable=True):
        """
        Khởi tạo dashboard trực tiếp

        Args:
            enable: Nếu False, dashboard bị tắt (cho huấn luyện headless)
        """
        self.enabled = enable
        if not self.enabled:
            return

        # Lưu trữ dữ liệu
        self.price_data = []
        self.buy_signals = []  # [(step, price), ...]
        self.sell_signals = []  # [(step, price), ...]
        self.close_signals = []  # [(step, price), ...] cho việc đóng vị thế
        self.equity_curve = []  # [(step, equity), ...]
        self.drawdown_curve = []  # [(step, drawdown), ...]
        self.trade_durations = []  # Danh sách thời gian giữ giao dịch tính bằng thanh
        self.trade_pnls = []  # Danh sách P&L của các giao dịch

        # Thống kê
        self.stats = {
            'episode': 0,
            'total_episodes': 0,
            'total_trades': 0,
            'long_trades': 0,
            'short_trades': 0,
            'win_rate': 0.0,
            'active_agents': 0,
            'terminated_agents': 0,
            'best_reward': 0.0,
            'current_step': 0,
            'epsilon': 1.0,
            'loss': 0.0
        }

        # Thiết lập matplotlib cho chế độ tương tác
        plt.ion()
        self.fig = None
        self.axes = None
        self._setup_figure()

    def _setup_figure(self):
        """Tạo hình với tất cả các subplot"""
        # Tạo hình với chủ đề tối
        plt.style.use('dark_background')
        self.fig = plt.figure(figsize=(16, 10))
        self.fig.canvas.manager.set_window_title('Trading Live Dashboard')

        # Đặt chế độ không chặn
        plt.ion()

        # Tạo bố cục lưới
        # Bố cục mới:
        # - Hàng 0: Biểu đồ giá (toàn bộ chiều rộng)
        # - Hàng 1: Equity+Drawdown (2 cột trái), Thống kê (phải)
        # - Hàng 2: Biểu đồ thời gian (trái), Biểu đồ P&L (giữa), Thống kê tiếp tục (phải)
        gs = gridspec.GridSpec(3, 3, figure=self.fig, hspace=0.3, wspace=0.3,
                              height_ratios=[2, 1, 1], width_ratios=[1, 1, 1.2])

        # Tạo các subplot
        self.ax_price = self.fig.add_subplot(gs[0, :])  # Biểu đồ giá (trên, toàn bộ chiều rộng)
        self.ax_equity = self.fig.add_subplot(gs[1, 0:2])  # Kết hợp Equity+Drawdown (trải 2 cột)
        self.ax_duration = self.fig.add_subplot(gs[2, 0])  # Biểu đồ thời gian giao dịch
        self.ax_pnl = self.fig.add_subplot(gs[2, 1])  # Biểu đồ P&L giao dịch
        self.ax_stats = self.fig.add_subplot(gs[1:, 2])  # Bảng thống kê (trải 2 hàng)

        # Định dạng các trục
        self._style_axes()

        # Vẽ ban đầu
        plt.tight_layout()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()

    def _style_axes(self):
        """Apply styling to all axes"""
        # Price chart
        self.ax_price.set_title('Price Chart with Best Agent Trades', fontsize=14, fontweight='bold')
        self.ax_price.set_xlabel('Step', fontsize=10)
        self.ax_price.set_ylabel('Price', fontsize=10)
        self.ax_price.grid(True, alpha=0.3, linestyle='--')

        # Equity + Drawdown chart (combined)
        self.ax_equity.set_title('Equity Curve & Drawdown (Best Agent)', fontsize=12, fontweight='bold')
        self.ax_equity.set_xlabel('Step', fontsize=10)
        self.ax_equity.set_ylabel('Value', fontsize=10)
        self.ax_equity.grid(True, alpha=0.3, linestyle='--')

        # Trade duration histogram
        self.ax_duration.set_title('Trade Duration Distribution', fontsize=12, fontweight='bold')
        self.ax_duration.set_xlabel('Holding Duration (Bars)', fontsize=10)
        self.ax_duration.set_ylabel('Frequency', fontsize=10)
        self.ax_duration.grid(True, alpha=0.3, linestyle='--', axis='y')

        # Trade P&L histogram
        self.ax_pnl.set_title('Trade P&L Distribution', fontsize=12, fontweight='bold')
        self.ax_pnl.set_xlabel('P&L', fontsize=10)
        self.ax_pnl.set_ylabel('Frequency', fontsize=10)
        self.ax_pnl.grid(True, alpha=0.3, linestyle='--', axis='y')

        # Statistics panel
        self.ax_stats.set_title('Training Statistics', fontsize=12, fontweight='bold')
        self.ax_stats.axis('off')

    def start_episode(self, episode_num, total_episodes):
        """Start a new episode"""
        if not self.enabled:
            return

        self.stats['episode'] = episode_num
        self.stats['total_episodes'] = total_episodes

        # Clear episode data
        self.price_data = []
        self.buy_signals = []
        self.sell_signals = []
        self.close_signals = []
        self.equity_curve = []
        self.drawdown_curve = []
        self.trade_durations = []
        self.trade_pnls = []

        # Process GUI events to keep dashboard responsive
        try:
            self.fig.canvas.flush_events()
            plt.pause(0.001)
        except:
            pass

    def update_best_agent(self, price_data, trades, equity_curve, stats, trade_durations=None, trade_pnls=None):
        """
        Update dashboard with best agent's performance

        Args:
            price_data: List of prices [(step, price), ...]
            trades: List of trades [{'step': int, 'action': 'buy'/'sell'/'close', 'price': float}, ...]
            equity_curve: List of equity [(step, reward), ...]
            stats: Dict with training statistics
            trade_durations: List of trade holding durations in bars
            trade_pnls: List of trade P&Ls
        """
        if not self.enabled:
            return

        # Update data
        self.price_data = price_data
        self.equity_curve = equity_curve

        # Separate buy, sell, and close signals
        self.buy_signals = [(t['step'], t['price']) for t in trades if t['action'] == 'buy']
        self.sell_signals = [(t['step'], t['price']) for t in trades if t['action'] == 'sell']
        self.close_signals = [(t['step'], t['price']) for t in trades if t['action'] == 'close']

        # Update trade statistics
        self.trade_durations = trade_durations if trade_durations else []
        self.trade_pnls = trade_pnls if trade_pnls else []

        # Calculate drawdown
        if equity_curve:
            equity_values = [e[1] for e in equity_curve]
            peak = np.maximum.accumulate(equity_values)
            drawdown = equity_values - peak
            self.drawdown_curve = [(equity_curve[i][0], dd) for i, dd in enumerate(drawdown)]

        # Update statistics
        self.stats.update(stats)

        # Render the update
        self.render()

    def render(self):
        """Render current state to dashboard"""
        if not self.enabled:
            return

        # Clear all axes
        self.ax_price.clear()
        self.ax_equity.clear()
        self.ax_duration.clear()
        self.ax_pnl.clear()
        self.ax_stats.clear()

        # Re-apply styling
        self._style_axes()

        # === PRICE CHART ===
        if self.price_data:
            steps = [p[0] for p in self.price_data]
            prices = [p[1] for p in self.price_data]

            # Plot price line
            self.ax_price.plot(steps, prices, color='cyan', linewidth=1.5, label='Price', alpha=0.8)

            # Plot buy signals (blue dots below price line)
            if self.buy_signals:
                buy_steps = [s[0] for s in self.buy_signals]
                buy_prices = [s[1] * 0.998 for s in self.buy_signals]  # Slightly below price
                self.ax_price.scatter(buy_steps, buy_prices, marker='o', color='dodgerblue',
                                    s=30, label='Buy', alpha=0.8, zorder=5)

            # Plot sell signals (red dots above price line)
            if self.sell_signals:
                sell_steps = [s[0] for s in self.sell_signals]
                sell_prices = [s[1] * 1.002 for s in self.sell_signals]  # Slightly above price
                self.ax_price.scatter(sell_steps, sell_prices, marker='o', color='red',
                                     s=30, label='Sell', alpha=0.8, zorder=5)

            # Plot close signals (yellow dots on price line)
            if self.close_signals:
                close_steps = [s[0] for s in self.close_signals]
                close_prices = [s[1] for s in self.close_signals]
                self.ax_price.scatter(close_steps, close_prices, marker='o', color='yellow',
                                     s=30, label='Close', alpha=0.8, zorder=5)

            self.ax_price.legend(loc='upper left', fontsize=9)

        # === EQUITY CURVE & DRAWDOWN (COMBINED) ===
        if self.equity_curve and self.drawdown_curve:
            steps = [e[0] for e in self.equity_curve]
            equity = [e[1] for e in self.equity_curve]
            drawdown = [d[1] for d in self.drawdown_curve]

            # Plot equity line
            self.ax_equity.plot(steps, equity, color='lime', linewidth=2, label='Equity')
            self.ax_equity.fill_between(steps, equity, 0, alpha=0.2, color='lime')

            # Plot drawdown (filled area below zero, on same axis)
            self.ax_equity.fill_between(steps, drawdown, 0, color='red', alpha=0.3, label='Drawdown')
            self.ax_equity.plot(steps, drawdown, color='darkred', linewidth=1.5)

            # Add horizontal line at zero
            self.ax_equity.axhline(y=0, color='white', linestyle='--', linewidth=1, alpha=0.5)

            self.ax_equity.legend(loc='upper left', fontsize=9)
        elif self.equity_curve:
            # Only equity curve available
            steps = [e[0] for e in self.equity_curve]
            equity = [e[1] for e in self.equity_curve]
            self.ax_equity.plot(steps, equity, color='lime', linewidth=2, label='Equity')
            self.ax_equity.fill_between(steps, equity, 0, alpha=0.3, color='lime')
            self.ax_equity.axhline(y=0, color='white', linestyle='--', linewidth=1, alpha=0.5)
            self.ax_equity.legend(loc='upper left', fontsize=9)

        # === TRADE DURATION HISTOGRAM ===
        if self.trade_durations:
            # Make histogram more compact by adjusting bins
            max_duration = max(self.trade_durations)
            min_duration = min(self.trade_durations)
            bins = min(15, max(5, int(max_duration - min_duration + 1)))

            self.ax_duration.hist(self.trade_durations, bins=bins, color='skyblue',
                                 edgecolor='white', alpha=0.7)
            # Add mean line
            mean_duration = np.mean(self.trade_durations)
            self.ax_duration.axvline(x=mean_duration, color='yellow', linestyle='--',
                                    linewidth=2, label=f'Mean: {mean_duration:.1f}')
            self.ax_duration.legend(loc='upper right', fontsize=8)

            # Set x-axis limits to be more compact
            self.ax_duration.set_xlim(min_duration - 0.5, max_duration + 0.5)
        else:
            self.ax_duration.text(0.5, 0.5, 'No trades yet',
                                 transform=self.ax_duration.transAxes,
                                 ha='center', va='center', fontsize=10, alpha=0.5)

        # === TRADE P&L HISTOGRAM ===
        if self.trade_pnls:
            # Separate winning and losing trades
            winning_pnls = [p for p in self.trade_pnls if p > 0]
            losing_pnls = [p for p in self.trade_pnls if p < 0]

            # Plot histogram with different colors for wins/losses
            bins = 20
            self.ax_pnl.hist(winning_pnls, bins=bins, color='lime',
                           edgecolor='white', alpha=0.7, label='Wins')
            self.ax_pnl.hist(losing_pnls, bins=bins, color='red',
                           edgecolor='white', alpha=0.7, label='Losses')

            # Add zero line
            self.ax_pnl.axvline(x=0, color='white', linestyle='--', linewidth=1, alpha=0.5)

            # Add mean line
            mean_pnl = np.mean(self.trade_pnls)
            self.ax_pnl.axvline(x=mean_pnl, color='yellow', linestyle='--',
                              linewidth=2, label=f'Mean: {mean_pnl:.2f}')
            self.ax_pnl.legend(loc='upper right', fontsize=8)
        else:
            self.ax_pnl.text(0.5, 0.5, 'No trades yet',
                           transform=self.ax_pnl.transAxes,
                           ha='center', va='center', fontsize=10, alpha=0.5)

        # === STATISTICS PANEL ===
        stats_text = f"""EPISODE: {self.stats['episode']}/{self.stats['total_episodes']}
STEP: {self.stats['current_step']}
━━━━━━━━━━━━━━━━
TRADING STATS
━━━━━━━━━━━━━━━━
Total:     {self.stats['total_trades']}
Long:      {self.stats['long_trades']}
Short:     {self.stats['short_trades']}
Win Rate:  {self.stats['win_rate']:.1f}%
━━━━━━━━━━━━━━━━
AGENTS
━━━━━━━━━━━━━━━━
Active:    {self.stats['active_agents']}
Terminated: {self.stats['terminated_agents']}
━━━━━━━━━━━━━━━━
PERFORMANCE
━━━━━━━━━━━━━━━━
Reward:    {self.stats['best_reward']:.2f}
━━━━━━━━━━━━━━━━
LEARNING
━━━━━━━━━━━━━━━━
Epsilon:   {self.stats['epsilon']:.4f}
Loss:      {self.stats['loss']:.4f}
"""

        self.ax_stats.text(0.08, 0.98, stats_text, transform=self.ax_stats.transAxes,
                          fontsize=9, verticalalignment='top', fontfamily='monospace',
                          color='white', weight='normal', linespacing=1.3)

        # Update canvas in non-blocking mode
        try:
            self.fig.canvas.draw_idle()  # Use draw_idle instead of draw for non-blocking
            self.fig.canvas.flush_events()  # Process GUI events
            plt.pause(0.001)  # Small pause to allow GUI to update
        except:
            pass  # Ignore errors if window is closed

    def keep_responsive(self):
        """Keep the dashboard responsive by processing GUI events"""
        if not self.enabled:
            return
        try:
            self.fig.canvas.flush_events()
            plt.pause(0.001)
        except:
            pass

    def save_image(self, filepath):
        """
        Save the current dashboard as an image file

        Args:
            filepath: Path to save the image (e.g., 'dashboard.png')
        """
        if not self.enabled:
            return

        try:
            # Save with high DPI for better quality
            self.fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='black')
            print(f"\nDashboard image saved to: {filepath}")
        except Exception as e:
            print(f"Error saving dashboard image: {e}")

    def close(self):
        """Close the dashboard"""
        if not self.enabled:
            return
        plt.close(self.fig)


# Utility functions for extracting data from training environment

def extract_best_agent_data(env):
    """
    Extract best agent's data from environment

    Returns:
        dict with 'trades', 'equity_curve', 'stats', 'trade_durations', 'trade_pnls'
    """
    all_agents = env.env.agents + env.env.terminated_agents

    if not all_agents:
        return {
            'trades': [],
            'equity_curve': [],
            'stats': {},
            'trade_durations': [],
            'trade_pnls': []
        }

    # Find best agent by cumulative reward
    best_agent = max(all_agents, key=lambda a: a.cumulative_reward)

    # Extract trades from positions
    trades = []
    trade_durations = []
    trade_pnls = []

    for position in best_agent.closed_positions:
        # Entry trade
        trades.append({
            'step': position.entry_bar,
            'action': position.action,  # 'buy' or 'sell'
            'price': position.entry_price
        })

        # Exit trade (marked as 'close')
        if position.is_closed:
            # Calculate exit bar based on position duration
            # If exit_bar is not available, estimate it
            exit_bar = getattr(position, 'exit_bar', position.entry_bar + 5)

            trades.append({
                'step': exit_bar,
                'action': 'close',
                'price': position.exit_price
            })

            # Calculate trade duration
            duration = exit_bar - position.entry_bar
            trade_durations.append(duration)

            # Store P&L
            trade_pnls.append(position.reward)

    # Build equity curve (step-by-step cumulative reward)
    equity_curve = [(0, 0)]  # Start at zero
    current_reward = 0
    for i, pos in enumerate(best_agent.closed_positions):
        current_reward += pos.reward
        equity_curve.append((pos.entry_bar, current_reward))

    # Add current cumulative reward at the end
    if best_agent.cumulative_reward != current_reward:
        equity_curve.append((env.env.current_bar, best_agent.cumulative_reward))

    # Calculate statistics
    total_trades = len(best_agent.closed_positions)
    long_trades = sum(1 for p in best_agent.closed_positions if p.action == 'buy')
    short_trades = sum(1 for p in best_agent.closed_positions if p.action == 'sell')
    winning_trades = sum(1 for p in best_agent.closed_positions if p.reward > 0)
    win_rate = (winning_trades / total_trades * 100) if total_trades > 0 else 0.0

    stats = {
        'total_trades': total_trades,
        'long_trades': long_trades,
        'short_trades': short_trades,
        'win_rate': win_rate,
        'best_reward': best_agent.cumulative_reward
    }

    return {
        'trades': trades,
        'equity_curve': equity_curve,
        'stats': stats,
        'trade_durations': trade_durations,
        'trade_pnls': trade_pnls
    }


def extract_price_data(env, window_size=200):
    """
    Extract price data from environment

    Returns:
        List of (step, price) tuples
    """
    current_bar = env.env.current_bar
    start_bar = max(0, current_bar - window_size)

    price_data = []
    for i in range(start_bar, min(current_bar + 1, env.env.max_bars)):
        price = env.env.data.iloc[i]['close']
        price_data.append((i, price))

    return price_data


def export_trade_history(env, output_path):
    """
    Export best agent's trade history to CSV

    Args:
        env: Trading environment
        output_path: Path to save CSV file

    Returns:
        DataFrame with trade history
    """
    all_agents = env.env.agents + env.env.terminated_agents

    if not all_agents:
        print("No agents found to export trade history")
        return None

    # Find best agent by cumulative reward
    best_agent = max(all_agents, key=lambda a: a.cumulative_reward)

    # Extract trade history
    trade_records = []
    for position in best_agent.closed_positions:
        exit_bar = getattr(position, 'exit_bar', position.entry_bar + 5)
        duration = exit_bar - position.entry_bar

        trade_records.append({
            'entry_bar': position.entry_bar,
            'exit_bar': exit_bar,
            'action': position.action,
            'entry_price': position.entry_price,
            'exit_price': position.exit_price,
            'duration_bars': duration,
            'reward': position.reward,
            'is_closed': position.is_closed
        })

    # Create DataFrame
    trade_df = pd.DataFrame(trade_records)

    # Save to CSV
    trade_df.to_csv(output_path, index=False)
    print(f"\nTrade history exported to: {output_path}")
    print(f"Total trades exported: {len(trade_records)}")

    # Print summary statistics
    if len(trade_records) > 0:
        winning_trades = len(trade_df[trade_df['reward'] > 0])
        losing_trades = len(trade_df[trade_df['reward'] <= 0])
        win_rate = (winning_trades / len(trade_records)) * 100
        avg_reward = trade_df['reward'].mean()
        total_reward = trade_df['reward'].sum()

        print(f"\nTrade Summary:")
        print(f"  Winning Trades: {winning_trades}")
        print(f"  Losing Trades: {losing_trades}")
        print(f"  Win Rate: {win_rate:.2f}%")
        print(f"  Average Reward: {avg_reward:.2f}")
        print(f"  Total Reward: {total_reward:.2f}")

    return trade_df


# Example usage
if __name__ == "__main__":
    print("Trading Live Dashboard - Visualization Module")
    print("=" * 60)
    print("This module provides a lightweight live dashboard using matplotlib")
    print()
    print("Features:")
    print("  - Price chart with buy/sell arrows")
    print("  - Equity curve (cumulative rewards)")
    print("  - Drawdown visualization")
    print("  - Live training statistics")
    print()
    print("To use in training, import this in c_TrainModel.py")
