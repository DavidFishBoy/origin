import pandas as pd
import numpy as np
from typing import List, Tuple, Optional
from a_SettingsAndFunctions import LOCAL_PATH, load_local_data


class Position:
    """Đại diện cho một vị thế giao dịch đơn"""
    def __init__(self, position_id: int, action: str, entry_time: pd.Timestamp, entry_price: float, entry_bar: int):
        self.position_id = position_id
        self.action = action  # 'buy' hoặc 'sell'
        self.entry_time = entry_time
        self.entry_price = entry_price
        self.entry_bar = entry_bar  # Theo dõi thanh nào đã mở vị thế
        self.exit_time = None
        self.exit_price = None
        self.reward = 0.0
        self.is_closed = False
        self.last_mark_price = entry_price  # Theo dõi giá cuối để đánh giá thị trường

    def bars_open(self, current_bar: int) -> int:
        """Tính số thanh mà vị thế này đã mở"""
        return current_bar - self.entry_bar

    def should_auto_close(self, current_bar: int, max_bars: int = 10) -> bool:
        """Kiểm tra xem vị thế có nên tự động đóng không (mở quá lâu)"""
        return self.bars_open(current_bar) >= max_bars

    def get_unrealized_pnl(self, current_price: float) -> float:
        """Tính toán P&L chưa thực hiện ở giá hiện tại"""
        if self.is_closed:
            return 0.0

        if self.action == 'sell':
            # Vị thế short: lời khi giá giảm
            return self.entry_price - current_price
        elif self.action == 'buy':
            # Vị thế long: lời khi giá tăng
            return current_price - self.entry_price
        return 0.0

    def get_mark_to_market_change(self, current_price: float) -> float:
        """
        Tính toán thay đổi P&L chưa thực hiện kể từ lần đánh dấu cuối
        Đây là phần thưởng tăng thêm cho việc giữ vị thế
        """
        if self.is_closed:
            return 0.0

        current_pnl = self.get_unrealized_pnl(current_price)
        last_pnl = self.get_unrealized_pnl(self.last_mark_price)
        change = current_pnl - last_pnl

        # Cập nhật giá đánh dấu cuối
        self.last_mark_price = current_price

        return change

    def close_position(self, exit_time: pd.Timestamp, exit_price: float):
        """
        Đóng vị thế và tính toán phần thưởng CUỐI CÙNG
        Vì sử dụng mark-to-market, chỉ trả về THAY ĐỔI từ lần đánh dấu cuối đến thoát
        """
        self.exit_time = exit_time
        self.exit_price = exit_price
        self.is_closed = True

        # Tính toán tổng phần thưởng dựa trên loại hành động
        if self.action == 'sell':
            # Lời khi giá giảm (vị thế short)
            self.reward = self.entry_price - self.exit_price
        elif self.action == 'buy':
            # Lời khi giá tăng (vị thế long)
            self.reward = self.exit_price - self.entry_price

        # Chỉ trả về THAY ĐỔI từ lần đánh dấu cuối (để tránh tính trùng lặp)
        # Đã đưa phần thưởng qua mark-to-market lên đến last_mark_price
        final_change = self.get_unrealized_pnl(exit_price) - self.get_unrealized_pnl(self.last_mark_price)

        return final_change


class Agent:
    """Tác nhân giao dịch có thể quản lý nhiều vị thế"""
    def __init__(self, agent_id: int, max_positions: int = 2, reward_scale: float = 1.0):
        self.agent_id = agent_id
        self.max_positions = max_positions
        self.positions: List[Position] = []
        self.closed_positions: List[Position] = []
        self.cumulative_reward = 0.0
        self.peak_reward = 0.0  # Theo dõi phần thưởng tích lũy cao nhất đạt được
        self.last_action_bar = 0
        self.is_active = True
        self.position_counter = 0
        self.reward_scale = reward_scale  # Hệ số tỷ lệ để chuẩn hóa phần thưởng (vd: 0.01 = chia cho 100)

    def can_open_position(self) -> bool:
        """Kiểm tra xem tác nhân có thể mở vị thế mới không"""
        open_positions = [p for p in self.positions if not p.is_closed]
        return len(open_positions) < self.max_positions

    def open_position(self, action: str, entry_time: pd.Timestamp, entry_price: float, entry_bar: int, current_close: float = None) -> Optional[Position]:
        """
        Mở vị thế mới (mua hoặc bán)
        current_close: Giá đóng của thanh hiện tại (để khởi tạo mark-to-market)
        """
        if not self.can_open_position():
            return None

        if action not in ['buy', 'sell']:
            return None

        position = Position(self.position_counter, action, entry_time, entry_price, entry_bar)

        # Khởi tạo last_mark_price với giá đóng hiện tại để tránh phạt slippage trong thanh
        if current_close is not None:
            position.last_mark_price = current_close

        self.positions.append(position)
        self.position_counter += 1
        return position

    def close_position(self, position_id: int, exit_time: pd.Timestamp, exit_price: float) -> float:
        """
        Đóng một vị thế cụ thể
        Trả về phần thưởng đã điều chỉnh tỷ lệ cho huấn luyện (thay đổi cuối từ lần đánh dấu cuối)
        Lưu ý: cumulative_reward đã được cập nhật qua mark-to-market, không cần thêm ở đây
        """
        for position in self.positions:
            if position.position_id == position_id and not position.is_closed:
                final_change = position.close_position(exit_time, exit_price)
                # DON'T add to cumulative_reward - already done in mark-to-market!
                # Just update peak in case this final change pushes it higher
                self.cumulative_reward += final_change  # Add the final change
                self.peak_reward = max(self.peak_reward, self.cumulative_reward)
                self.closed_positions.append(position)
                return final_change * self.reward_scale  # Return SCALED for training
        return 0.0

    def close_all_positions(self, exit_time: pd.Timestamp, exit_price: float) -> float:
        """
        Close all open positions
        Returns total scaled reward for training (sum of final changes)
        """
        total_reward = 0.0
        for position in self.positions:
            if not position.is_closed:
                final_change = position.close_position(exit_time, exit_price)
                self.cumulative_reward += final_change  # Add the final change
                self.peak_reward = max(self.peak_reward, self.cumulative_reward)
                self.closed_positions.append(position)
                total_reward += final_change * self.reward_scale  # Trả về đã điều chỉnh tỷ lệ cho huấn luyện
        return total_reward

    def get_open_positions(self) -> List[Position]:
        """Lấy tất cả vị thế hiện đang mở"""
        return [p for p in self.positions if not p.is_closed]

    def calculate_mark_to_market_reward(self, current_price: float) -> float:
        """
        Tính toán phần thưởng mark-to-market cho tất cả vị thế mở
        Cung cấp phản hồi về thay đổi P&L chưa thực hiện ở mỗi bước
        Trả về phần thưởng đã điều chỉnh tỷ lệ cho huấn luyện
        """
        total_mtm_change = 0.0

        for position in self.get_open_positions():
            mtm_change = position.get_mark_to_market_change(current_price)
            total_mtm_change += mtm_change
            # Cập nhật phần thưởng tích lũy với thay đổi chưa thực hiện
            self.cumulative_reward += mtm_change
            self.peak_reward = max(self.peak_reward, self.cumulative_reward)

        return total_mtm_change * self.reward_scale  # Trả về đã điều chỉnh tỷ lệ cho huấn luyện

    def auto_close_old_positions(self, current_bar: int, current_time: pd.Timestamp,
                                 close_price: float, max_bars: int = 10) -> float:
        """
        Tự động đóng các vị thế đã mở quá lâu
        Trả về tổng phần thưởng đã điều chỉnh tỷ lệ từ các vị thế tự động đóng (thay đổi cuối)
        """
        total_reward = 0.0

        for position in self.get_open_positions():
            if position.should_auto_close(current_bar, max_bars):
                final_change = position.close_position(current_time, close_price)
                self.cumulative_reward += final_change  # Thêm thay đổi cuối
                self.peak_reward = max(self.peak_reward, self.cumulative_reward)
                self.closed_positions.append(position)
                total_reward += final_change * self.reward_scale  # Trả về đã điều chỉnh tỷ lệ cho huấn luyện

        return total_reward

    def take_action(self, action: str, current_bar: int, current_time: pd.Timestamp,
                   open_price: float, close_price: float, position_id: Optional[int] = None) -> float:
        """
        Thực hiện hành động và trả về phần thưởng ngay lập tức
        Hành động: 'buy', 'sell', 'hold', 'take'
        - buy/sell: Mở vị thế mới ở giá mở
        - take: Đóng vị thế ở giá đóng
        - hold: Không làm gì
        """
        reward = 0.0

        if action == 'buy':
            position = self.open_position('buy', current_time, open_price, current_bar, close_price)
            if position:
                self.last_action_bar = current_bar

        elif action == 'sell':
            position = self.open_position('sell', current_time, open_price, current_bar, close_price)
            if position:
                self.last_action_bar = current_bar

        elif action == 'take':
            if position_id is not None:
                # Đóng vị thế cụ thể
                reward = self.close_position(position_id, current_time, close_price)
                self.last_action_bar = current_bar
            else:
                # Đóng tất cả vị thế nếu không có ID cụ thể
                reward = self.close_all_positions(current_time, close_price)
                if reward != 0:
                    self.last_action_bar = current_bar

        elif action == 'hold':
            # Nếu tác nhân có vị thế mở, giữ chúng là quyết định tích cực
            if len(self.get_open_positions()) > 0:
                self.last_action_bar = current_bar
            # Nếu không có vị thế, chỉ đang rảnh rỗi - không cập nhật last_action_bar

        return reward

    def check_termination(self, current_bar: int, inactivity_threshold: int = 500,
                         reward_threshold: float = -50) -> Tuple[bool, str]:
        """
        Kiểm tra xem tác nhân có nên bị chấm dứt không
        Trả về: (should_terminate, reason)

        Args:
            current_bar: Số thanh hiện tại
            inactivity_threshold: Số thanh không có hành động trước khi chấm dứt (mặc định: 500)
            reward_threshold: Drawdown từ đỉnh trước khi chấm dứt (mặc định: 100 điểm)

        Logic mới: Tác nhân chấm dứt nếu phần thưởng giảm >100 từ đỉnh
        Ví dụ: Đỉnh = 1200, Hiện tại = 1099 → Drawdown = 101 → CHẤM DỨT
        """
        # Kiểm tra không hoạt động
        if current_bar - self.last_action_bar > inactivity_threshold:
            self.is_active = False
            return True, f"Không hoạt động trong {current_bar - self.last_action_bar} thanh"

        # Kiểm tra drawdown từ đỉnh (LOGIC MỚI)
        # Nếu peak_reward > 0 và phần thưởng hiện tại giảm nhiều hơn ngưỡng từ đỉnh
        drawdown = self.peak_reward - self.cumulative_reward
        if drawdown > abs(reward_threshold):  # abs() để có thể truyền -100 làm ngưỡng
            self.is_active = False
            return True, f"Drawdown {drawdown:.2f} từ đỉnh {self.peak_reward:.2f} vượt quá {abs(reward_threshold)}"

        return False, ""

    def get_state(self) -> dict:
        """Lấy trạng thái hiện tại của tác nhân"""
        return {
            'agent_id': self.agent_id,
            'is_active': self.is_active,
            'cumulative_reward': self.cumulative_reward,
            'peak_reward': self.peak_reward,
            'drawdown': self.peak_reward - self.cumulative_reward,
            'open_positions': len(self.get_open_positions()),
            'total_positions': len(self.positions),
            'closed_positions': len(self.closed_positions),
            'last_action_bar': self.last_action_bar
        }


class TradingEnvironment:
    """Môi trường giao dịch cổ phiếu sử dụng datetime thực và dữ liệu OHLC"""
    def __init__(self, data_path: str = LOCAL_PATH, inactivity_threshold: int = 500,
                 reward_threshold: float = -50, reward_scale: float = 1.0, max_position_bars: int = 10):
        """Khởi tạo môi trường với dữ liệu từ CSV"""
        # Tải dữ liệu
        self.raw_data = load_local_data(data_path)

        # Chuyển đổi thời gian sang datetime
        self.raw_data['datetime'] = pd.to_datetime(self.raw_data['time'], unit='s') + pd.Timedelta(hours=7)

        # Chỉ giữ các cột cần thiết cho giao dịch
        self.data = self.raw_data[['datetime', 'open', 'close']].copy()
        self.data.reset_index(drop=True, inplace=True)

        # Trạng thái môi trường
        self.current_bar = 0
        self.max_bars = len(self.data)
        self.agents: List[Agent] = []
        self.terminated_agents: List[Agent] = []

        # Ngưỡng chấm dứt và tỷ lệ phần thưởng
        self.inactivity_threshold = inactivity_threshold
        self.reward_threshold = reward_threshold
        self.reward_scale = reward_scale  # Scale for normalizing rewards
        self.max_position_bars = max_position_bars  # Max bars a position can stay open

        print(f"TradingEnvironment initialized with {self.max_bars} bars")
        print(f"Time range: {self.data['datetime'].iloc[0]} to {self.data['datetime'].iloc[-1]}")
        print(f"Auto-close positions after {max_position_bars} bars")

    def reset(self):
        """Reset environment to initial state"""
        self.current_bar = 0
        self.agents = []
        self.terminated_agents = []
        return self.get_current_state()

    def add_agent(self, max_positions: int = 2, reward_scale: float = 1.0) -> Agent:
        """Add a new agent to the environment"""
        agent_id = len(self.agents) + len(self.terminated_agents)
        agent = Agent(agent_id, max_positions, reward_scale)
        self.agents.append(agent)
        return agent

    def add_multiple_agents(self, num_agents: int, max_positions: int = 2) -> List[Agent]:
        """Add multiple agents at once"""
        new_agents = []
        for _ in range(num_agents):
            agent = self.add_agent(max_positions)
            new_agents.append(agent)
        return new_agents

    def get_current_state(self) -> dict:
        """Get current environment state"""
        if self.current_bar >= self.max_bars:
            return None

        current_row = self.data.iloc[self.current_bar]
        return {
            'bar': self.current_bar,
            'time': current_row['datetime'],
            'open': current_row['open'],
            'close': current_row['close'],
            'active_agents': len(self.agents),
            'terminated_agents': len(self.terminated_agents)
        }

    def step(self, agent_actions: dict) -> Tuple[dict, dict, bool]:
        """
        Execute one step in the environment

        Args:
            agent_actions: dict mapping agent_id to (action, position_id)
                          e.g., {0: ('buy', None), 1: ('take', 0)}

        Returns:
            next_state: Current state after step
            rewards: dict mapping agent_id to reward received
            done: whether episode is finished
        """
        if self.current_bar >= self.max_bars:
            return None, {}, True

        # Get current bar data
        current_state = self.get_current_state()
        current_time = current_state['time']
        open_price = current_state['open']
        close_price = current_state['close']

        rewards = {}

        # FIRST: Calculate mark-to-market rewards for open positions (unrealized P&L changes)
        for agent in self.agents:
            mtm_reward = agent.calculate_mark_to_market_reward(close_price)
            rewards[agent.agent_id] = mtm_reward  # Start with mark-to-market changes

        # SECOND: Auto-close old positions before processing new actions
        for agent in self.agents:
            auto_close_reward = agent.auto_close_old_positions(
                self.current_bar, current_time, close_price, self.max_position_bars
            )
            rewards[agent.agent_id] += auto_close_reward  # Add auto-close rewards

        # THIRD: Execute agent actions
        for agent in self.agents:
            if agent.agent_id in agent_actions:
                action, position_id = agent_actions[agent.agent_id]
                reward = agent.take_action(action, self.current_bar, current_time,
                                          open_price, close_price, position_id)
                rewards[agent.agent_id] += reward  # Add action rewards

        # Check for agent termination
        agents_to_remove = []
        for agent in self.agents:
            should_terminate, reason = agent.check_termination(
                self.current_bar, self.inactivity_threshold, self.reward_threshold
            )
            if should_terminate:
                print(f"Agent {agent.agent_id} terminated: {reason}")
                agents_to_remove.append(agent)
                self.terminated_agents.append(agent)

        # Remove terminated agents
        for agent in agents_to_remove:
            self.agents.remove(agent)

        # Move to next bar
        self.current_bar += 1

        # Check if episode is done
        done = self.current_bar >= self.max_bars or len(self.agents) == 0

        next_state = self.get_current_state() if not done else None

        return next_state, rewards, done

    def get_agent_states(self) -> List[dict]:
        """Get states of all active agents"""
        return [agent.get_state() for agent in self.agents]

    def get_all_agent_states(self) -> dict:
        """Get states of both active and terminated agents"""
        return {
            'active': [agent.get_state() for agent in self.agents],
            'terminated': [agent.get_state() for agent in self.terminated_agents]
        }

    def close_all_agent_positions(self):
        """Close all positions for all agents (useful at end of episode)"""
        if self.current_bar >= self.max_bars:
            return

        current_state = self.get_current_state()
        current_time = current_state['time']
        close_price = current_state['close']

        for agent in self.agents:
            agent.close_all_positions(current_time, close_price)

    def get_summary(self) -> dict:
        """Get summary of environment and all agents"""
        all_agents = self.agents + self.terminated_agents

        return {
            'total_bars': self.max_bars,
            'current_bar': self.current_bar,
            'total_agents': len(all_agents),
            'active_agents': len(self.agents),
            'terminated_agents': len(self.terminated_agents),
            'agent_rewards': {agent.agent_id: agent.cumulative_reward for agent in all_agents},
            'best_agent': max(all_agents, key=lambda a: a.cumulative_reward).agent_id if all_agents else None,
            'best_reward': max([a.cumulative_reward for a in all_agents]) if all_agents else 0.0
        }


# Example usage and testing
if __name__ == "__main__":
    print("=== Testing TradingEnvironment and Agent System ===\n")

    # Create environment
    env = TradingEnvironment()
    env.reset()

    # Add multiple agents
    num_agents = 3
    agents = env.add_multiple_agents(num_agents, max_positions=2)
    print(f"\nAdded {num_agents} agents to the environment\n")

    # Run simple test with random actions
    print("Running simulation with random actions...\n")

    steps = 0
    max_steps = 200  # Limit steps for testing

    while steps < max_steps:
        current_state = env.get_current_state()
        if current_state is None:
            break

        # Generate random actions for each agent
        agent_actions = {}
        for agent in env.agents:
            # Random action selection
            action_choice = np.random.choice(['buy', 'sell', 'hold', 'take'], p=[0.1, 0.1, 0.7, 0.1])

            # If take action, select random open position
            position_id = None
            if action_choice == 'take':
                open_positions = agent.get_open_positions()
                if open_positions:
                    position_id = np.random.choice([p.position_id for p in open_positions])
                else:
                    action_choice = 'hold'

            agent_actions[agent.agent_id] = (action_choice, position_id)

        # Execute step
        next_state, rewards, done = env.step(agent_actions)
        steps += 1

        # Print progress every 50 steps
        if steps % 50 == 0:
            print(f"Step {steps}: Bar {current_state['bar']}, Time {current_state['time']}")
            print(f"  Active agents: {len(env.agents)}, Terminated: {len(env.terminated_agents)}")
            if rewards:
                print(f"  Rewards: {rewards}")

        if done:
            break

    # Close all remaining positions
    env.close_all_agent_positions()

    # Print summary
    print("\n=== Simulation Complete ===\n")
    summary = env.get_summary()
    print(f"Total steps: {steps}")
    print(f"Active agents: {summary['active_agents']}")
    print(f"Terminated agents: {summary['terminated_agents']}")
    print(f"\nAgent Cumulative Rewards:")
    for agent_id, reward in summary['agent_rewards'].items():
        print(f"  Agent {agent_id}: {reward:.2f}")
    print(f"\nBest Agent: {summary['best_agent']} with reward: {summary['best_reward']:.2f}")

    # Print detailed agent states
    print("\n=== Agent Details ===")
    all_states = env.get_all_agent_states()
    print("\nActive Agents:")
    for state in all_states['active']:
        print(f"  {state}")
    print("\nTerminated Agents:")
    for state in all_states['terminated']:
        print(f"  {state}")
