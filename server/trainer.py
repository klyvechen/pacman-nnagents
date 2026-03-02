"""
Trainer - Core Training Logic & Socket Server
Server-side (Python 3.12 / RTX 4080)

使用方式:
    from config import CURRENT_CONFIG, PACMAN_BASIC_CONFIG, PACMAN_PRO_CONFIG
    trainer = Trainer(config=CURRENT_CONFIG)
"""

import socket
import threading
import pickle
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from typing import Dict, Any, Optional
import time
import os

from model import PacmanBrain, ReplayBuffer
from config import CURRENT_CONFIG, PACMAN_BASIC_CONFIG, PACMAN_PRO_CONFIG


class Trainer:
    """DQN Trainer with Socket communication to client."""
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        host: str = '0.0.0.0',
        port: int = None,
        state_dim: int = None,
        hidden_dim: int = 256,
        lr: float = None,
        gamma: float = None,
        epsilon_start: float = None,
        epsilon_end: float = None,
        epsilon_decay: float = None,
        target_update_freq: int = 1000,
        batch_size: int = None,
        replay_capacity: int = 100000,
        save_dir: str = '../weights'
    ):
        # 使用配置檔或預設參數
        if config is None:
            config = CURRENT_CONFIG
            
        self.config = config
        self.task_name = config.get('task_name', 'Pacman_RL')
        
        # 網路參數
        self.host = host
        self.port = port if port is not None else config.get('port', 9998)
        state_dim = state_dim if state_dim is not None else config.get('input_dim', 25)
        
        # Neural networks
        self.policy_net = PacmanBrain(state_dim, hidden_dim)
        self.target_net = PacmanBrain(state_dim, hidden_dim)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # 訓練參數
        self.optimizer = optim.Adam(self.policy_net.parameters(), lr=lr or config.get('lr', 0.0005))
        self.gamma = gamma if gamma is not None else config.get('gamma', 0.95)
        self.epsilon = epsilon_start if epsilon_start is not None else config.get('epsilon_start', 1.0)
        self.epsilon_end = epsilon_end if epsilon_end is not None else config.get('epsilon_end', 0.1)
        self.epsilon_decay = epsilon_decay if epsilon_decay is not None else config.get('epsilon_decay', 0.999)
        self.target_update_freq = target_update_freq
        self.batch_size = batch_size if batch_size is not None else config.get('batch_size', 128)
        
        # Replay buffer
        self.replay_buffer = ReplayBuffer(replay_capacity)
        
        # 訓練狀態
        self.steps = 0
        self.episodes = 0
        self.episode_rewards = []
        self.episode_losses = []
        
        # Socket server
        self.server_socket = None
        self.client_socket = None
        self.running = False
        
        # 儲存目錄
        self.save_dir = save_dir
        self.model_path = config.get('model_path', 'pacman_brain.pth')
        os.makedirs(save_dir, exist_ok=True)
        
        print(f"[Trainer] Initialized: {self.task_name}")
        print(f"[Trainer] Input: {state_dim}D -> Hidden: {hidden_dim} -> Output: 4")
        print(f"[Trainer] Batch: {self.batch_size}, LR: {self.optimizer.param_groups[0]['lr']}")
        
    def start_server(self):
        """啟動 Socket Server 接受客戶端連接"""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(1)
        self.running = True
        
        print(f"[Trainer] 🟢 Server listening on {self.host}:{self.port}")
        
        while self.running:
            try:
                self.server_socket.settimeout(1.0)
                try:
                    self.client_socket, addr = self.server_socket.accept()
                    print(f"[Trainer] Client connected: {addr}")
                except socket.timeout:
                    continue
                    
                self.handle_client()
                
            except Exception as e:
                if self.running:
                    print(f"[Trainer] Server error: {e}")
                    
    def handle_client(self):
        """處理與客戶端的通訊"""
        try:
            while self.running:
                # 接收客戶端遊戲狀態
                data = self.receive_data()
                if data is None:
                    break
                    
                message = data.get('type')
                
                if message == 'get_action':
                    # 客戶端請求動作
                    game_state = data.get('state')
                    state_vec = self._encode_state(game_state)
                    
                    action = self.policy_net.get_action(state_vec, self.epsilon)
                    
                    self.send_data({'action': action})
                    
                elif message == 'experience':
                    # 客戶端傳送經驗 tuple
                    exp = data.get('experience')
                    self.replay_buffer.push(*exp)
                    
                    # 訓練步驟
                    if len(self.replay_buffer) >= self.batch_size:
                        loss = self.train_step()
                        self.episode_losses.append(loss)
                        
                elif message == 'episode_end':
                    # 回合結束
                    reward = data.get('reward')
                    self.episode_rewards.append(reward)
                    self.episodes += 1
                    
                    # Epsilon 衰減
                    self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
                    
                    if self.episodes % 10 == 0:
                        avg_reward = np.mean(self.episode_rewards[-10:])
                        print(f"[Trainer] Episode {self.episodes} | "
                              f"Reward: {reward:.1f} | "
                              f"Avg: {avg_reward:.1f} | "
                              f"Epsilon: {self.epsilon:.3f}")
                    
                elif message == 'save_request':
                    # 客戶端請求儲存模型
                    path = data.get('path', f'{self.save_dir}/{self.model_path}')
                    self.save_model(path)
                    self.send_data({'status': 'saved'})
                    
                elif message == 'load_request':
                    # 客戶端請求載入模型
                    path = data.get('path')
                    self.load_model(path)
                    self.send_data({'status': 'loaded'})
                    
        except Exception as e:
            print(f"[Trainer] Client handling error: {e}")
        finally:
            if self.client_socket:
                self.client_socket.close()
                self.client_socket = None
                print("[Trainer] Client disconnected")
                
    def _encode_state(self, game_state: dict) -> np.ndarray:
        """
        將遊戲狀態編碼為特徵向量 (25維)
        根據 config 中的 feature_names 動態調整
        """
        features = []
        input_dim = self.config.get('input_dim', 25)
        
        # Pacman 位置
        if 'pacman_pos' in game_state:
            features.extend(game_state['pacman_pos'])
        else:
            features.extend([0, 0])
            
        # 鬼魂狀態 (最多 2 隻)
        for i in range(2):
            if 'ghosts' in game_state and i < len(game_state['ghosts']):
                g = game_state['ghosts'][i]
                features.extend([g.get('dx', 0), g.get('dy', 0), g.get('scared', 0)])
            else:
                features.extend([0, 0, 0])
                
        # 豆子數量
        if 'food' in game_state:
            features.append(len(game_state['food']))
        else:
            features.append(0)
            
        # 可走方向
        if 'walls' in game_state:
            walls = game_state['walls']
            features.extend([
                1 if 'up' not in walls else 0,
                1 if 'down' not in walls else 0,
                1 if 'right' not in walls else 0,
                1 if 'left' not in walls else 0
            ])
        else:
            features.extend([0, 0, 0, 0])
            
        # 25維 Pro 特徵 (如果需要的話)
        if input_dim >= 25:
            # 四象限豆子密度
            if 'food_quadrants' in game_state:
                features.extend(game_state['food_quadrants'])
            else:
                features.extend([0, 0, 0, 0])
                
            # 鬼魂動能向量
            if 'ghost_velocity' in game_state:
                features.extend(game_state['ghost_velocity'])
            else:
                features.extend([0, 0, 0, 0])
                
            # 出口數量
            if 'exits' in game_state:
                features.append(game_state['exits'])
            else:
                features.append(0)
                
            # 大力丸距離
            if 'power_distance' in game_state:
                features.append(game_state['power_distance'])
            else:
                features.append(0)
                
            # 歷史軌跡
            if 'path_history' in game_state:
                features.extend(game_state['path_history'][:2])
            else:
                features.extend([0, 0])
        
        # Pad to target dimension
        while len(features) < input_dim:
            features.append(0)
            
        return np.array(features[:input_dim], dtype=np.float32)
        
    def train_step(self) -> float:
        """執行一次訓練步驟"""
        states, actions, rewards, next_states, dones = \
            self.replay_buffer.sample(self.batch_size)
            
        states = torch.FloatTensor(states)
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(next_states)
        dones = torch.FloatTensor(dones)
        
        # 當前 Q 值
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze()
        
        # 目標 Q 值
        with torch.no_grad():
            target_q = rewards + (1 - dones) * self.gamma * self.target_net(next_states).max(1)[0]
            
        # Loss 與優化
        loss = nn.MSELoss()(current_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        self.steps += 1
        
        # 更新目標網路
        if self.steps % self.target_update_freq == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())
            print(f"[Trainer] Target network updated at step {self.steps}")
            
        return loss.item()
        
    def send_data(self, data: Dict[str, Any]):
        """傳送資料給客戶端"""
        if self.client_socket:
            serialized = pickle.dumps(data)
            self.client_socket.sendall(len(serialized).to_bytes(4, 'big'))
            self.client_socket.sendall(serialized)
            
    def receive_data(self) -> Optional[Dict[str, Any]]:
        """從客戶端接收資料"""
        if not self.client_socket:
            return None
            
        try:
            length_bytes = self.client_socket.recv(4)
            if not length_bytes:
                return None
            length = int.from_bytes(length_bytes, 'big')
            
            data = b''
            while len(data) < length:
                chunk = self.client_socket.recv(4096)
                if not chunk:
                    return None
                data += chunk
                
            return pickle.loads(data)
        except Exception as e:
            print(f"[Trainer] Receive error: {e}")
            return None
            
    def save_model(self, path: str):
        """儲存模型與訓練狀態"""
        checkpoint = {
            'policy_net': self.policy_net.state_dict(),
            'target_net': self.target_net.state_dict(),
            'optimizer': self.optimizer.state_dict(),
            'steps': self.steps,
            'episodes': self.episodes,
            'epsilon': self.epsilon,
            'episode_rewards': self.episode_rewards,
            'config': self.config
        }
        torch.save(checkpoint, path)
        print(f"[Trainer] Model saved to {path}")
        
    def load_model(self, path: str):
        """載入模型與訓練狀態"""
        checkpoint = torch.load(path, map_location='cpu')
        self.policy_net.load_state_dict(checkpoint['policy_net'])
        self.target_net.load_state_dict(checkpoint['target_net'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        self.steps = checkpoint.get('steps', 0)
        self.episodes = checkpoint.get('episodes', 0)
        self.epsilon = checkpoint.get('epsilon', self.epsilon_end)
        self.episode_rewards = checkpoint.get('episode_rewards', [])
        print(f"[Trainer] Model loaded from {path}")
        
    def stop(self):
        """停止伺服器"""
        self.running = False
        if self.server_socket:
            self.server_socket.close()


if __name__ == '__main__':
    # 使用配置啟動
    trainer = Trainer(config=CURRENT_CONFIG)
    
    try:
        trainer.start_server()
    except KeyboardInterrupt:
        print("\n[Trainer] Shutting down...")
        trainer.save_model(f'{trainer.save_dir}/{trainer.model_path}')
        trainer.stop()
