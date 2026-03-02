"""
Configuration - Pacman RL Training Configs
Server-side (Python 3.12)
"""

import torch

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- 基礎版：小精靈迷宮避險策略 (13 維) ---
PACMAN_BASIC_CONFIG = {
    "task_name": "Pacman_Basic_13D",
    "model_type": "MLP",
    "input_dim": 13,
    "output_dim": 4, 
    "batch_size": 32,
    "lr": 0.0005,
    "gamma": 0.95,
    "epsilon_start": 1.0,
    "epsilon_decay": 0.998,
    "epsilon_end": 0.1,
    "model_path": "pacman_basic_brain.pth",
    "port": 9999,
    "actions": ["North", "South", "East", "West"],
    "feature_names": ["Pac-X", "Pac-Y", "G1-dX", "G1-dY", "G1-Sc", "G2-dX", "G2-dY", "G2-Sc", "Food", "Up", "Dn", "Rt", "Lt"]
}

# --- 旗艦版：小精靈高頻動態風控策略 (25 維) ---
PACMAN_PRO_CONFIG = {
    "task_name": "Pacman_Pro_25D",
    "model_type": "MLP",
    "input_dim": 25, 
    "output_dim": 4, 
    "batch_size": 128,   # 運用 4080 的算力餘裕，拉高 Batch 穩定梯度
    "lr": 0.0005,
    "gamma": 0.95,
    "epsilon_start": 1.0, 
    "epsilon_decay": 0.999, # 放慢衰減，讓 25 維大腦有充分時間探索新位階
    "epsilon_end": 0.1,
    "model_path": "pacman_pro_brain.pth", 
    "port": 9998,        # 使用不同 Port，避免衝突
    "actions": ["North", "South", "East", "West"],
    "feature_names": [
        "Pac-X", "Pac-Y",                              # 2維: 精靈位置
        "G1-dX", "G1-dY", "G1-Sc", "G2-dX", "G2-dY", "G2-Sc",  # 6維: 鬼魂狀態
        "Food",                                        # 1維: 豆子總數
        "W-Up", "W-Dn", "W-Rt", "W-Lt",              # 4維: 可走方向
        "Fd-NW", "Fd-NE", "Fd-SW", "Fd-SE",         # 4維: 四象限豆子密度 (宏觀 Alpha)
        "G1-Vx", "G1-Vy", "G2-Vx", "G2-Vy",         # 4維: 鬼魂動能向量 (動態風險)
        "Exits",                                      # 1維: 出口數量 (死胡同預警)
        "Power",                                      # 1維: 大力丸距離 (轉折點)
        "Path-1", "Path-2"                            # 2維: 歷史軌跡 (慣性意識)
    ]
}

# ==========================================
# 🚀 啟動開關：在這裡切換你要訓練的任務
# ==========================================
CURRENT_CONFIG = PACMAN_PRO_CONFIG  # 修改這裡切換任務
