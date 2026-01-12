import numpy as np
import pandas as pd
from tensorflow import keras
from tensorflow.keras import layers
from collections import deque
import random
import json
import os
import time

from b_EnvAndAgenty import TradingEnvironment
from d_SimulatorGame import TradingLiveDashboard, extract_best_agent_data, extract_price_data, export_trade_history


# ==================== Configuration ====================
CONFIG = {
    'observation_window': 50,
    'num_agents_per_episode': 3,
    'num_episodes': 20,
    'train_split': 0.7,
    'learning_rate': 0.001,
    'gamma': 0.95,
    'epsilon_start': 1.0,
    'epsilon_min': 0.01,
    'epsilon_decay': 0.995,
    'replay_buffer_size': 10000,
    'batch_size': 64,
    'target_update_freq': 10,
    'validation_freq': 10,
    'max_positions': 2,
    'model_save_path': 'D:\\Python Projects\\saved_model',
    'inactivity_threshold': 200,  # Bars without action before termination
    'reward_threshold': -100,  # Max drawdown from peak reward (e.g., -100 = terminate if drop >100 from peak)
    'reward_scale': 0.01,  # Scale rewards for neural network training (0.01 = divide by 100)
    'max_position_bars': 10,  # Auto-close positions after this many bars
    'enable_dashboard': True  # Enable live dashboard visualization (updates after each episode with better performance)
}


# ==================== Replay Buffer ====================
class ReplayBuffer:
    """Store and sample experiences for training"""
    def __init__(self, max_size=10000):
        self.buffer = deque(maxlen=max_size)

    def add(self, state, action, reward, next_state, done):
        """Add experience to buffer"""
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        """Sample random batch from buffer"""
        batch = random.sample(self.buffer, min(batch_size, len(self.buffer)))
        states, actions, rewards, next_states, dones = zip(*batch)
        return (np.array(states), np.array(actions), np.array(rewards),
                np.array(next_states), np.array(dones))

    def size(self):
        """Return current buffer size"""
        return len(self.buffer)


# ==================== DQN Agent ====================
class DQNAgent:
    """Deep Q-Network agent with CNN architecture"""
    def __init__(self, state_shape, action_size, config):
        self.state_shape = state_shape  # (50, 35)
        self.action_size = action_size  # 4: hold, buy, sell, take
        self.config = config

        # Hyperparameters
        self.gamma = config['gamma']
        self.epsilon = config['epsilon_start']
        self.epsilon_min = config['epsilon_min']
        self.epsilon_decay = config['epsilon_decay']
        self.learning_rate = config['learning_rate']

        # Replay buffer
        self.replay_buffer = ReplayBuffer(config['replay_buffer_size'])

        # Q-Networks
        self.q_network = self._build_model()
        self.target_network = self._build_model()
        self.update_target_network()

        # Training metrics
        self.training_loss = []

    def _build_model(self):
        """Build CNN-based Q-network"""
        model = keras.Sequential([
            # Input layer - reshape to add channel dimension (50, 35) -> (50, 35, 1)
            layers.Input(shape=self.state_shape),
            layers.Reshape((*self.state_shape, 1)),

            # First CNN block - extract local patterns
            layers.Conv2D(64, kernel_size=(3, 3), activation='relu', padding='same', name='conv_1'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.2),

            # Second CNN block - extract higher-level features
            layers.Conv2D(128, kernel_size=(3, 3), activation='relu', padding='same', name='conv_2'),
            layers.BatchNormalization(),
            layers.MaxPooling2D(pool_size=(2, 2)),
            layers.Dropout(0.2),

            # Third CNN block - deeper feature extraction
            layers.Conv2D(256, kernel_size=(3, 3), activation='relu', padding='same', name='conv_3'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),

            # Flatten for dense layers
            layers.Flatten(),

            # Dense layers for decision making
            layers.Dense(256, activation='relu', name='dense_1'),
            layers.Dropout(0.3),
            layers.Dense(128, activation='relu', name='dense_2'),
            layers.Dropout(0.3),

            # Output layer: Q-values for each action
            layers.Dense(self.action_size, activation='linear', name='q_values')
        ])

        model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=self.learning_rate),
            loss='mse'
        )

        return model

    def update_target_network(self):
        """Copy weights from Q-network to target network"""
        self.target_network.set_weights(self.q_network.get_weights())

    def select_action(self, state, training=True):
        """Select action using epsilon-greedy policy"""
        if training and np.random.rand() < self.epsilon:
            # Random action (exploration)
            return np.random.randint(self.action_size)
        else:
            # Best action from Q-network (exploitation)
            try:
                state_batch = np.expand_dims(state, axis=0)
                q_values = self.q_network(state_batch, training=False).numpy()[0]
                return np.argmax(q_values)
            except Exception as e:
                print(f"Error in action selection: {e}")
                # Fall back to random action
                return np.random.randint(self.action_size)

    def store_experience(self, state, action, reward, next_state, done):
        """Store experience in replay buffer"""
        self.replay_buffer.add(state, action, reward, next_state, done)

    def train_on_batch(self):
        """Train Q-network on a batch from replay buffer"""
        if self.replay_buffer.size() < self.config['batch_size']:
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(
            self.config['batch_size']
        )

        # Compute target Q-values
        # Q(s,a) = r + gamma * max(Q'(s',a'))
        next_q_values = self.target_network.predict(next_states, verbose=0)
        max_next_q = np.max(next_q_values, axis=1)

        # Target Q-values
        target_q_values = self.q_network.predict(states, verbose=0)
        for i in range(len(actions)):
            if dones[i]:
                target_q_values[i][actions[i]] = rewards[i]
            else:
                target_q_values[i][actions[i]] = rewards[i] + self.gamma * max_next_q[i]

        # Train Q-network
        history = self.q_network.fit(states, target_q_values, epochs=1, verbose=0)
        loss = history.history['loss'][0]
        self.training_loss.append(loss)

        return loss

    def decay_epsilon(self):
        """Decay exploration rate"""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

    def save_model(self, filepath):
        """Save Q-network weights"""
        self.q_network.save(filepath)
        print(f"Model saved to {filepath}")

    def load_model(self, filepath):
        """Load Q-network weights"""
        self.q_network = keras.models.load_model(filepath)
        self.update_target_network()
        print(f"Model loaded from {filepath}")


# ==================== Trading Environment Wrapper ====================
class TradingEnvWrapper:
    """Wrapper for TradingEnvironment to provide observation windows"""
    def __init__(self, data, observation_window=50, max_positions=2,
                 inactivity_threshold=500, reward_threshold=-50, reward_scale=0.01,
                 max_position_bars=10):
        self.observation_window = observation_window
        self.max_positions = max_positions

        # Prepare data
        self.data = data.copy()
        self.feature_columns = [col for col in data.columns if col != 'datetime']
        self.features = self.data[self.feature_columns].values

        # Termination thresholds and reward scaling
        self.inactivity_threshold = inactivity_threshold
        self.reward_threshold = reward_threshold
        self.reward_scale = reward_scale
        self.max_position_bars = max_position_bars

        # Create custom environment that uses indices instead of CSV
        self.env = self._create_environment()

    def _create_environment(self):
        """Create trading environment with data"""
        # We'll modify the environment initialization to use our prepared data
        env = TradingEnvironment.__new__(TradingEnvironment)

        # Set up environment manually
        env.data = self.data[['datetime', 'open', 'close']].copy()
        env.data.reset_index(drop=True, inplace=True)
        env.raw_data = self.data

        env.current_bar = 0
        env.max_bars = len(env.data)
        env.agents = []
        env.terminated_agents = []

        # Set termination thresholds and reward scaling
        env.inactivity_threshold = self.inactivity_threshold
        env.reward_threshold = self.reward_threshold
        env.reward_scale = self.reward_scale
        env.max_position_bars = self.max_position_bars

        return env

    def reset(self, num_agents=1):
        """Reset environment and add agents"""
        self.env.current_bar = 0
        self.env.agents = []
        self.env.terminated_agents = []

        # Add agents with reward scaling
        for _ in range(num_agents):
            self.env.add_agent(self.max_positions, reward_scale=self.reward_scale)

        return self._get_observations()

    def _get_observations(self):
        """Get observation window for each agent"""
        observations = {}

        current_bar = self.env.current_bar

        # Need at least observation_window bars
        if current_bar < self.observation_window:
            # Pad with zeros if not enough history
            window_start = 0
            padding = self.observation_window - current_bar
        else:
            window_start = current_bar - self.observation_window
            padding = 0

        window_end = current_bar

        # Extract feature window
        feature_window = self.features[window_start:window_end]

        # Pad if necessary
        if padding > 0:
            pad_array = np.zeros((padding, len(self.feature_columns)))
            feature_window = np.vstack([pad_array, feature_window])

        # Same observation for all agents
        observation = feature_window

        for agent in self.env.agents:
            observations[agent.agent_id] = observation.copy()

        return observations

    def step(self, agent_actions):
        """Execute actions and return observations, rewards, done"""
        # Convert action indices to action strings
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
    """Main training coordinator"""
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


# ==================== Main ====================
if __name__ == "__main__":
    print("Loading processed data...")

    # Load processed data
    data_path = 'D:\\Python Projects\\processed_data_with_indicators.csv'
    data = pd.read_csv(data_path)

    print(f"Data loaded: {data.shape}")
    print(f"Columns: {list(data.columns)}")

    # Convert datetime column to proper datetime type
    data['datetime'] = pd.to_datetime(data['datetime'])

    # Split data: 70% train, 30% validation
    split_idx = int(len(data) * CONFIG['train_split'])
    train_data = data.iloc[:split_idx].reset_index(drop=True)
    val_data = data.iloc[split_idx:].reset_index(drop=True)

    print(f"Train data: {len(train_data)} rows, {len(train_data.columns)} columns")
    print(f"Validation data: {len(val_data)} rows, {len(val_data.columns)} columns")
    print(f"Columns: {list(train_data.columns[:5])}... (showing first 5)")

    # Check for NaN values
    nan_count = train_data.isna().sum().sum()
    if nan_count > 0:
        print(f"WARNING: Training data contains {nan_count} NaN values")
        print("Filling NaN values with 0...")
        train_data = train_data.fillna(0)
        val_data = val_data.fillna(0)

    # Create trainer
    trainer = Trainer(train_data, val_data, CONFIG)

    # Start training
    trainer.train()
