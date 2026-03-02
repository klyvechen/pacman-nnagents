"""
Dashboard - Matplotlib Visualization Module
Server-side (Python 3.12)

功能:
- 即時訓練儀表板
- IPython/Jupyter 輸出清除支援
- 25 維特徵熱圖可視化
"""

import matplotlib.pyplot as plt
import matplotlib.animation as animation
import numpy as np
from typing import List, Optional
import threading
import time
import io


class TrainingDashboard:
    """
    Real-time training visualization dashboard.
    """
    
    def __init__(
        self,
        update_interval: float = 1.0,
        window_size: int = 100,
        feature_names: Optional[List[str]] = None,
        ipython_mode: bool = False
    ):
        self.update_interval = update_interval
        self.window_size = window_size
        self.feature_names = feature_names or [f"F_{i}" for i in range(25)]
        self.ipython_mode = ipython_mode
        
        # Data storage
        self.episode_rewards = []
        self.episode_losses = []
        self.epsilon_values = []
        self.steps_per_episode = []
        self.feature_importance = []  # 25D 特徵重要性
        
        # Plotting state
        self.fig = None
        self.axes = None
        self.running = False
        
        # Check if in IPython
        try:
            get_ipython()
            self.ipython_mode = True
        except NameError:
            pass
        
    def start(self):
        """Start the dashboard in a separate thread."""
        self.running = True
        self.thread = threading.Thread(target=self._run_dashboard)
        self.thread.daemon = True
        self.thread.start()
        
    def _run_dashboard(self):
        """Run the matplotlib animation."""
        plt.style.use('dark_background')
        self.fig, self.axes = plt.subplots(2, 3, figsize=(15, 8))
        self.fig.suptitle('Pacman RL Training Dashboard - Pro 25D', fontsize=14, fontweight='bold')
        
        # Configure subplots
        self._setup_subplots()
        
        # Animation
        ani = animation.FuncAnimation(
            self.fig,
            self._update_plots,
            interval=int(self.update_interval * 1000),
            blit=False
        )
        
        try:
            plt.show()
        except Exception as e:
            print(f"[Dashboard] Display error: {e}")
            
    def _setup_subplots(self):
        """Configure subplot axes."""
        # Episode Rewards
        self.axes[0, 0].set_title('Episode Rewards', fontsize=10)
        self.axes[0, 0].set_xlabel('Episode')
        self.axes[0, 0].set_ylabel('Total Reward')
        self.axes[0, 0].grid(True, alpha=0.3)
        
        # Moving Average
        self.axes[0, 1].set_title('Reward Moving Average', fontsize=10)
        self.axes[0, 1].set_xlabel('Episode')
        self.axes[0, 1].set_ylabel('Avg Reward')
        self.axes[0, 1].grid(True, alpha=0.3)
        
        # 25D Feature Heatmap (新!)
        self.axes[0, 2].set_title('Feature Activation (25D)', fontsize=10)
        self.axes[0, 2].set_xlabel('Feature Index')
        self.axes[0, 2].set_ylabel('Recent Episodes')
        
        # Loss
        self.axes[1, 0].set_title('Training Loss', fontsize=10)
        self.axes[1, 0].set_xlabel('Training Step')
        self.axes[1, 0].set_ylabel('Loss')
        self.axes[1, 0].grid(True, alpha=0.3)
        
        # Epsilon Decay
        self.axes[1, 1].set_title('Epsilon (Exploration)', fontsize=10)
        self.axes[1, 1].set_xlabel('Episode')
        self.axes[1, 1].set_ylabel('Epsilon')
        self.axes[1, 1].grid(True, alpha=0.3)
        
        # Steps per Episode
        self.axes[1, 2].set_title('Steps per Episode', fontsize=10)
        self.axes[1, 2].set_xlabel('Episode')
        self.axes[1, 2].set_ylabel('Steps')
        self.axes[1, 2].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
    def _update_plots(self, frame):
        """Update all subplots with current data."""
        # Clear all axes
        for ax in self.axes.flat:
            ax.clear()
            
        # Re-setup titles (cleared by ax.clear())
        self._setup_subplots()
        
        # Plot Episode Rewards
        if self.episode_rewards:
            episodes = range(len(self.episode_rewards))
            self.axes[0, 0].plot(episodes, self.episode_rewards, 'b-', alpha=0.5, linewidth=0.8)
            
        # Plot Moving Average
        if len(self.episode_rewards) >= 10:
            window = min(self.window_size, len(self.episode_rewards))
            moving_avg = self._moving_average(self.episode_rewards, window)
            episodes = range(len(moving_avg))
            self.axes[0, 1].plot(episodes, moving_avg, 'g-', linewidth=2)
            self.axes[0, 1].axhline(y=np.mean(self.episode_rewards[-window:]), 
                                    color='r', linestyle='--', alpha=0.5, 
                                    label=f'Last {window} avg')
            self.axes[0, 1].legend(fontsize=8)
            
        # Plot 25D Feature Heatmap (新!)
        if self.feature_importance and len(self.feature_importance) > 0:
            recent_features = self.feature_importance[-min(20, len(self.feature_importance)):]
            if recent_features:
                data = np.array(recent_features)
                if data.ndim == 1:
                    data = data.reshape(-1, 1)
                im = self.axes[0, 2].imshow(data.T, aspect='auto', cmap='viridis', interpolation='nearest')
                self.axes[0, 2].set_yticks(range(len(self.feature_names)))
                self.axes[0, 2].set_yticklabels(self.feature_names, fontsize=6)
                self.fig.colorbar(im, ax=self.axes[0, 2], shrink=0.6)
            
        # Plot Loss
        if self.episode_losses:
            steps = range(len(self.episode_losses))
            self.axes[1, 0].plot(steps, self.episode_losses, 'r-', alpha=0.7, linewidth=0.8)
            
        # Plot Epsilon
        if self.epsilon_values:
            episodes = range(len(self.epsilon_values))
            self.axes[1, 1].plot(episodes, self.epsilon_values, 'm-', linewidth=2)
            
        # Plot Steps per Episode
        if self.steps_per_episode:
            episodes = range(len(self.steps_per_episode))
            self.axes[1, 2].plot(episodes, self.steps_per_episode, 'c-', alpha=0.7, linewidth=0.8)
            
        self.fig.canvas.draw_idle()
        
    def _moving_average(self, data: List[float], window: int) -> List[float]:
        """Calculate moving average."""
        result = []
        for i in range(len(data)):
            start = max(0, i - window + 1)
            result.append(np.mean(data[start:i+1]))
        return result
        
    def update_reward(self, reward: float):
        """Add new episode reward."""
        self.episode_rewards.append(reward)
        
    def update_loss(self, loss: float):
        """Add new training loss."""
        self.episode_losses.append(loss)
        
    def update_epsilon(self, epsilon: float):
        """Add new epsilon value."""
        self.epsilon_values.append(epsilon)
        
    def update_steps(self, steps: int):
        """Add steps for current episode."""
        self.steps_per_episode.append(steps)
        
    def update_features(self, features: np.ndarray):
        """Update feature activation for heatmap (25D)."""
        self.feature_importance.append(features.tolist())
        
    def clear_ipython_output(self):
        """清除 IPython/Jupyter 輸出 (新!)"""
        if self.ipython_mode:
            try:
                from IPython.display import clear_output
                clear_output(wait=True)
            except ImportError:
                pass
                
    def stop(self):
        """Stop the dashboard."""
        self.running = False
        if self.fig:
            plt.close(self.fig)
            
    def save_plot(self, path: str):
        """Save current plot to file."""
        if self.fig:
            self.fig.savefig(path, dpi=150, bbox_inches='tight')
            print(f"[Dashboard] Plot saved to {path}")
            
    def get_stats(self) -> dict:
        """Get current training statistics."""
        if not self.episode_rewards:
            return {}
            
        recent = self.episode_rewards[-self.window_size:]
        return {
            'total_episodes': len(self.episode_rewards),
            'mean_reward': np.mean(self.episode_rewards),
            'std_reward': np.std(self.episode_rewards),
            'max_reward': np.max(self.episode_rewards),
            'min_reward': np.min(self.episode_rewards),
            'recent_mean_reward': np.mean(recent) if recent else 0,
            'current_epsilon': self.epsilon_values[-1] if self.epsilon_values else 0,
            'total_steps': sum(self.steps_per_episode),
            'avg_steps': np.mean(self.steps_per_episode) if self.steps_per_episode else 0
        }


class MetricsLogger:
    """Simple metrics logger for tensorboard-style logging."""
    
    def __init__(self, log_file: str = 'training_metrics.csv'):
        self.log_file = log_file
        self.metrics = []
        
    def log(self, episode: int, reward: float, loss: float, epsilon: float, steps: int):
        """Log a training episode."""
        self.metrics.append({
            'episode': episode,
            'reward': reward,
            'loss': loss,
            'epsilon': epsilon,
            'steps': steps
        })
        
    def save(self):
        """Save metrics to CSV."""
        import csv
        if not self.metrics:
            return
            
        with open(self.log_file, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=self.metrics[0].keys())
            writer.writeheader()
            writer.writerows(self.metrics)
            
        print(f"[Metrics] Saved to {self.log_file}")
