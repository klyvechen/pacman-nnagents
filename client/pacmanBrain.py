import socket
import json
import torch
import torch.nn as nn
import torch.optim as optim
import random
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
from IPython.display import clear_output, display

# --- 1. 宏觀參數與硬體初始化 ---
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 128
GAMMA = 0.95
EPSILON_START = 1.0
EPSILON_DECAY = 0.996
EPSILON_END = 0.1
memory = deque(maxlen=20000)
history = {'loss': [], 'grad_norm': [], 'epsilon': [], 'avg_reward': []}
recent_rewards = deque(maxlen=50)

# --- [關鍵補齊] 神經網路架構與實例化 ---
class PacmanBrain(nn.Module):
    def __init__(self, input_dim=13, output_dim=4):
        super(PacmanBrain, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 256),
            nn.ReLU(),
            nn.Linear(256, output_dim)
        )
    def forward(self, x): return self.fc(x)

# 初始化模型、優化器與損失函數 (這部分不執行會報 NameError)
model = PacmanBrain(13, 4).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.0005)
criterion = nn.MSELoss()

# --- 2. 繪圖模塊 ---
def plot_dashboard(history):
    if len(history['loss']) < 5: return
    clear_output(wait=True)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(history['loss'], color='orange', label='Loss')
    axes[0].set_yscale('log')
    axes[0].set_title("Training Loss")
    axes[1].plot(history['grad_norm'], color='blue', label='Grad Norm')
    axes[1].set_title("Weight Change Norm")
    axes[2].plot([e * 10 for e in history['epsilon']], color='green', linestyle='--', label='Epsilon x10')
    axes[2].plot(history['avg_reward'], color='red', label='Avg Reward')
    axes[2].set_title("Performance Trend")
    
    plt.tight_layout()
    plt.show()
    plt.pause(0.1)

# --- 3. 訓練核心 ---
def optimize_model():
    if len(memory) < BATCH_SIZE: return None
    batch = random.sample(memory, BATCH_SIZE)
    state_b, action_b, reward_b, next_state_b, done_b = zip(*batch)
    
    state_b = torch.FloatTensor(state_b).to(device)
    action_b = torch.LongTensor(action_b).unsqueeze(1).to(device)
    reward_b = torch.FloatTensor(reward_b).to(device)
    next_state_b = torch.FloatTensor(next_state_b).to(device)
    done_b = torch.FloatTensor(done_b).to(device)

    current_q = model(state_b).gather(1, action_b)
    max_next_q = model(next_state_b).detach().max(1)[0]
    expected_q = reward_b + (GAMMA * max_next_q * (1 - done_b))

    loss = criterion(current_q, expected_q.unsqueeze(1))
    optimizer.zero_grad()
    loss.backward()
    grad_norm = sum(p.grad.data.norm(2).item() ** 2 for p in model.parameters() if p.grad is not None) ** 0.5
    optimizer.step()
    return loss.item(), grad_norm

# --- 4. 伺服器主迴圈 (防亂碼優化版) ---
def start_train_server():
    global EPSILON_START
    server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server_socket.bind(('0.0.0.0', 9999))
    server_socket.listen(1)
    
    actions_map = ["North", "South", "East", "West"]
    print(f"🖥️  RTX 4080 伺服器已啟動 | 設備: {device}")

    try:
        while True:
            conn, addr = server_socket.accept()
            print(f"🤝 [已連線] 來源: {addr}")
            try:
                update_step = 0
                while True:
                    # 使用 'ignore' 模式解碼，並過濾可能導致 JSON 失敗的字符
                    raw_bytes = conn.recv(4096)
                    if not raw_bytes: break
                    
                    try:
                        data = raw_bytes.decode('utf-8', 'ignore')
                        msg = json.loads(data)
                    except Exception:
                        continue # 忽略損壞的數據包
                    
                    if 'next_state' in msg:
                        memory.append((msg['state'], msg['action_idx'], msg['reward'], msg['next_state'], msg['done']))
                        recent_rewards.append(msg['reward'])
                        
                        if len(memory) >= BATCH_SIZE:
                            result = optimize_model()
                            if result:
                                l, n = result
                                history['loss'].append(l)
                                history['grad_norm'].append(n)
                                history['epsilon'].append(EPSILON_START)
                                history['avg_reward'].append(np.mean(recent_rewards))
                                if EPSILON_START > EPSILON_END: EPSILON_START *= EPSILON_DECAY
                                
                                update_step += 1
                                if update_step % 10 == 0:
                                    plot_dashboard(history)
                                    # 使用 f-string 並確保沒有非法字符
                                    log_msg = f"📊 [更新] Step: {update_step} | Loss: {l:.4f} | Eps: {EPSILON_START:.2f}"
                                    print(log_msg)
                        else:
                            print(f"📦 [採集中] {len(memory)}/{BATCH_SIZE}", end='\r')
                    else:
                        state = msg['state']
                        if random.random() < EPSILON_START:
                            action_idx = random.randint(0, 3)
                        else:
                            with torch.no_grad():
                                action_idx = model(torch.FloatTensor(state).to(device)).argmax().item()
                        conn.send(actions_map[action_idx].encode('utf-8'))
            except Exception as e:
                print(f"⚠️ 通訊中斷")
            finally:
                conn.close()
    finally:
        server_socket.close()

start_train_server()