# Trading Simulator Game - Visualizer Guide

## Overview

The Trading Simulator Game visualizer turns your trading AI training into an interactive game-like experience, similar to watching AI agents racing cars or playing games!

## Features

🏁 **Price Chart = Race Track**
- The price chart becomes the race track where agents compete
- Agents start together and race through the market data

🔴 **Agents = Red Dots**
- Active agents shown as **red dots** on the chart
- Each dot represents an agent's current position in the market

💀 **Terminated Agents Fade Out**
- When agents hit termination conditions (drawdown, inactivity), they disappear
- Shown as gray X marks at their final position

🏆 **Best Agent Visualization**
- After each episode, the BEST performing agent's trades are displayed
- **Green arrows** = BUY signals
- **Red arrows** = SELL signals
- See exactly what the winner did!

📊 **Agent Population Graph**
- Real-time chart showing how many agents are still alive
- Watch the population decline as weak agents get eliminated

## How to Enable

### Option 1: Edit Config in c_TrainModel.py

```python
CONFIG = {
    # ... other settings ...
    'enable_visualizer': True,  # Set to True!
    'visualizer_update_interval': 100  # Update every 100 steps (adjust for performance)
}
```

### Option 2: Quick Test

```python
# At the bottom of c_TrainModel.py, before running:
CONFIG['enable_visualizer'] = True
```

## Performance Tips

The visualizer uses **Plotly** which is much faster than Matplotlib, but updates still take time.

**Visualizer Update Interval:**
- `50` = Very smooth, updates every 50 steps (slower training)
- `100` = Balanced (recommended)
- `200` = Fast training, less frequent updates
- `500` = Fastest, minimal visualization overhead

## Output Files

After training, you'll find HTML files in your `saved_model` folder:

```
saved_model/
├── episode_1.html
├── episode_2.html
├── episode_3.html
...
└── episode_50.html
```

**Open these files in your browser** to see the interactive visualizations!

## What You'll See

### During Training (if `enable_visualizer = True`)
- Console shows: `Game Visualizer: ENABLED`
- Each episode updates in real-time
- After each episode: `Episode visualization saved: saved_model/episode_X.html`

### The Visualization Shows:

1. **Top Chart: The Race Track**
   - Blue line = Price chart
   - Red dots = Active agents (racing)
   - Gray X's = Terminated agents (crashed)
   - Green/Red arrows = Best agent's trades

2. **Bottom Chart: Survival Rate**
   - Shows how many agents survived over time
   - Steep drop = many agents terminated quickly
   - Flat line = agents surviving longer

## Interactive Features

When you open the HTML files in a browser:
- **Hover** over agents to see their ID and reward
- **Zoom** in/out on the chart
- **Pan** to see different time periods
- **Toggle** traces on/off by clicking legend items

## Example Interpretation

### Good Training Episode:
```
Episode 10:
- Most agents survive 50-100 steps
- Best agent reward: +250 points
- Buy/sell arrows show clear strategy
- Win rate: 55%
```

### Bad Training Episode:
```
Episode 2:
- All agents terminated within 20 steps
- Best agent reward: -150 points
- Random buy/sell signals
- Win rate: 48%
```

## Comparison to Car Racing AI

| Car Racing AI | Trading Simulator |
|--------------|-------------------|
| Track | Price Chart |
| Cars | Agents (red dots) |
| Crashes | Terminations (gray X) |
| Finish Line | End of data |
| Lap Time | Cumulative Reward |
| Best Car | Best Agent (with arrows) |

## Disabling for Faster Training

If you want fastest training speed:

```python
CONFIG = {
    'enable_visualizer': False,  # No visualization overhead
}
```

You can always enable it later for just a few episodes to see how your agents perform!

## Troubleshooting

**Issue: "Could not initialize visualizer"**
- Solution: Install Plotly: `pip install plotly`

**Issue: Training is too slow**
- Solution: Increase `visualizer_update_interval` to 200 or 500
- Or disable: `enable_visualizer': False`

**Issue: HTML files won't open**
- Solution: They're just normal HTML files - double-click or drag to browser

**Issue: Chart looks empty**
- Solution: Check if agents are terminating too early (all dead at step 0)
- Increase `reward_threshold` or `inactivity_threshold`

## Advanced: Custom Visualization

You can customize the visualizer in `d_SimulatorGame.py`:
- Change colors
- Adjust chart size
- Add more indicators
- Modify update frequency

See the `TradingGameVisualizer` class for all options!

## Have Fun!

This visualizer makes training more engaging and helps you **understand what your agents are doing** in real-time. Watch them race through the markets! 🏁🤖📈
