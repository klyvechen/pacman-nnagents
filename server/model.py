"""
Model - Neural Network Architectures
Server-side (Python 3.12)

包含:
- PacmanBrain (MLP): 強化學習代理人
- MarketTransformer (預留): 未來比特幣價格預測接口
"""

import torch
import torch.nn as nn
import torch.optim as optim
from typing import Tuple, List, Optional
import numpy as np


class PacmanBrain(nn.Module):
    """
    Neural network for Pacman RL agent (MLP).
    Input: Game state encoding (position, food, ghosts, capsules, score, etc.)
    Output: Q-values for each action (North, South, East, West)
    """
    
    # Action space: 4 actions (No Stop)
    NUM_ACTIONS = 4  # North, South, East, West
    
    def __init__(self, state_dim: int = 25, hidden_dim: int = 256):
        super(PacmanBrain, self).__init__()
        
        self.network = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, self.NUM_ACTIONS)
        )
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)
    
    def get_action(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        """
        Epsilon-greedy action selection.
        """
        if np.random.rand() < epsilon:
            return np.random.randint(self.NUM_ACTIONS)
        
        with torch.no_grad():
            state_tensor = torch.FloatTensor(state).unsqueeze(0)
            q_values = self.forward(state_tensor)
            return q_values.argmax(dim=1).item()
    
    def save(self, path: str):
        """Save model weights."""
        torch.save(self.state_dict(), path)
        
    def load(self, path: str):
        """Load model weights."""
        self.load_state_dict(torch.load(path, map_location='cpu'))


class MarketTransformer(nn.Module):
    """
    🌟 預留接口：比特幣價格預測 Transformer
    未來可擴展用於加密貨幣市場預測
    
    明:
    -架構說 Input: [batch, seq_len, features] - 時間序列價格數據
    - Output: [batch, prediction_len] - 未來價格預測
    
    使用範例:
        model = MarketTransformer(
            d_model=128,
            nhead=8,
            num_layers=4,
            dim_feedforward=512
        )
    """
    
    def __init__(
        self,
        input_dim: int = 10,       # 特徵維度 (OHLCV + 技術指標)
        d_model: int = 128,        # 嵌入維度
        nhead: int = 8,           # 注意力頭數
        num_layers: int = 4,      # Transformer 層數
        dim_feedforward: int = 512, # 前饋網路維度
        dropout: float = 0.1,
        prediction_len: int = 24  # 預測未來 24 個時間步
    ):
        super(MarketTransformer, self).__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.prediction_len = prediction_len
        
        # 輸入嵌入層
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional Encoding
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        
        # Transformer Encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # 輸出層
        self.output_layer = nn.Linear(d_model, prediction_len)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x shape: [batch, seq_len, input_dim]
        output shape: [batch, prediction_len]
        """
        # 嵌入 + 位置編碼
        x = self.input_projection(x)
        x = self.pos_encoder(x)
        
        # Transformer 編碼
        x = self.transformer_encoder(x)
        
        # 取最後一個時間步的輸出進行預測
        x = x[:, -1, :]
        
        # 輸出預測
        output = self.output_layer(x)
        
        return output


class PositionalEncoding(nn.Module):
    """Transformer 位置編碼"""
    
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # [1, max_len, d_model]
        self.register_buffer('pe', pe)
        
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class ReplayBuffer:
    """Experience replay buffer for DQN training."""
    
    def __init__(self, capacity: int = 100000):
        self.buffer = []
        self.capacity = capacity
        self.position = 0
        
    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity
        
    def sample(self, batch_size: int) -> Tuple:
        indices = np.random.choice(len(self.buffer), batch_size, replace=False)
        states, actions, rewards, next_states, dones = zip(*[self.buffer[i] for i in indices])
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones)
        )
    
    def __len__(self):
        return len(self.buffer)


def state_to_vector(game_state: dict) -> np.ndarray:
    """
    Convert game state to neural network input vector.
    Customize based on your state representation.
    """
    # Placeholder: implement your state encoding
    # Features: pacman position, food positions, ghost positions, etc.
    features = []
    
    # Example features (modify as needed)
    if 'pacman_pos' in game_state:
        features.extend(game_state['pacman_pos'])  # x, y
    else:
        features.extend([0, 0])
        
    if 'food' in game_state:
        features.append(len(game_state['food']))  # food count
    else:
        features.append(0)
        
    if 'ghosts' in game_state:
        # Ghost positions and states
        for ghost in game_state['ghosts']:
            features.extend(ghost[:3])  # x, y, scared_timer
    else:
        features.extend([0] * 12)  # 4 ghosts * 3 features
    
    # Pad to fixed size
    while len(features) < 100:
        features.append(0)
        
    return np.array(features[:100], dtype=np.float32)
