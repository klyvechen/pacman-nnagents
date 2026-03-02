# 🤖 Pacman-RL-Distributed

[![Python 2.7](https://img.shields.io/badge/Python-2.7-Mac%20mini-yellow)](https://www.python.org/)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-RTX%204080-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red)](https://pytorch.org/)

**分散式強化學習 Pacman 訓練系統** — Mac mini 物理引擎 + Linux RTX 4080 運算中心

---

## 🏗️ 系統架構

```
┌─────────────────────────┐           ┌─────────────────────────┐
│     Mac mini (Client)   │           │   Linux Server (Trainer)│
│     Python 2.7          │    TCP    │   Python 3.12           │
│                         │◄─────────►│   RTX 4080              │
│  ┌─────────────────┐    │  Socket   │  ┌─────────────────┐    │
│  │  Pacman 遊戲引擎 │    │           │  │  DQN 訓練器      │    │
│  │  UC Berkeley    │    │           │  │  - 梯度更新      │    │
│  │   CS188 原生     │    │           │  │  - 經驗回放      │    │
│  └────────┬────────┘    │           │  └────────┬────────┘    │
│           │             │           │           │             │
│  ┌────────▼────────┐    │           │  ┌────────▼────────┐    │
│  │  NNAgent        │────┼──────────►│  │  PacmanBrain    │    │
│  │  - 環境互動      │    │   特徵傳輸  │  │  (MLP 25維)     │    │
│  │  - 經驗收集      │    │           │   └────────────────┘    │
│  └─────────────────┘    │           └────────────────────────┘
└─────────────────────────┘
```

### 通訊流程

1. **Client** 執行遊戲回合，收集狀態 → 傳送至 Server
2. **Server** 接收 25 維特徵向量 → DQN 推理 → 回傳動作
3. **Server** 接收經驗 tuple → 執行梯度更新
4. 循環直到訓練完成

---

## 📊 25 維旗艦版特徵 (Pacman Pro)

| 維度 | 特徵名稱 | 說明 | 風險對沖意義 |
|:---:|---------|------|-------------|
| 1-2 | Pac-X, Pac-Y | Pacman 座標 | 基礎位置感知 |
| 3-5 | G1-dX, G1-dY, G1-Sc | 鬼 1 相對位置 + 膽怯計時 | 追擊/逃脫決策 |
| 6-8 | G2-dX, G2-dY, G2-Sc | 鬼 2 相對位置 + 膽怯計時 | 雙重威脅評估 |
| 9 | Food | 剩餘豆子數量 | 進度指標 |
| 10-13 | W-Up/Dn/Rt/Lt | 可走方向 | 行動可行性 |
| 14-17 | **Fd-NW/NE/SW/SE** | 四象限豆子密度 | 🔥 **宏觀 Alpha** — 全域資源分佈 |
| 18-21 | **G1-Vx, G1-Vy, G2-Vx, G2-Vy** | 鬼魂動能向量 | 🔥 **動態風險** — 預測鬼魂移動趨勢 |
| 22 | **Exits** | 出口數量 (死胡同預警) | 🔥 **結構風險** — 避免被困 |
| 23 | **Power** | 大力丸距離 | 🔥 **轉折點** — 攻擊時機 |
| 24-25 | **Path-1, Path-2** | 歷史軌跡特徵 | 🔥 **慣性意識** — 趨勢延續 |

### 🎯 風險對沖意識

25 維 Pro 版透過以下機制提升模型的**風險對沖意識**：

1. **鬼魂動能向量** — 傳統方法只看到鬼的當前位置，Pro 版計算速度向量，預判鬼的追擊方向
2. **死胡同預警** — 出口數量為 1 時提高警覺，避免進入死角
3. **四象限密度** — 宏觀視野，避免只顧眼前豆子而忽略全局
4. **歷史軌跡** — 學習 Pacman 的移動慣性，避免頻繁轉向

---

## 🚀 快速開始

### Server 端 (Linux Server / RTX 4080)

```bash
# 1. 建立虛擬環境
cd server
python -m venv venv
source venv/bin/activate

# 2. 安裝依賴
pip install -r requirements.txt

# 3. 啟動訓練伺服器 (25維旗艦版)
python trainer.py

# 或使用 13維基礎版
# 修改 config.py: CURRENT_CONFIG = PACMAN_BASIC_CONFIG
```

### Client 端 (Mac mini / Python 2.7)

```bash
cd client

# 測試連接
nc -zv <SERVER_IP> 9998

# 執行遊戲
python pacman.py
```

### 啟動視覺化儀表板

```python
from dashboard import TrainingDashboard

dashboard = TrainingDashboard(
    update_interval=1.0,
    feature_names=config["feature_names"],
    window_size=100
)
dashboard.start()
```

---

## 📁 目錄結構

```
Pacman-RL-Distributed/
├── client/                      # Mac mini 端 (Python 2.7)
│   ├── pacman.py               # 遊戲主程式
│   ├── NNAgents.py             # 核心代理人 (含 Socket 邏輯)
│   ├── pacmanBrain.py          # 遊戲 Brain
│   ├── game.py                 # 遊戲引擎
│   ├── graphicsDisplay.py      # 圖形顯示
│   ├── layout.py               # 地圖載入
│   ├── layouts/                # 地圖檔案 (36 個)
│   ├── docs/                   # UC Berkeley 文件
│   └── run_batch.sh            # 自動化測試腳本
│
├── server/                      # Linux Server 端 (Python 3.12)
│   ├── config.py               # 訓練配置 (13D/25D)
│   ├── model.py                # PacmanBrain (MLP) + MarketTransformer 接口
│   ├── trainer.py              # Socket Server + DQN 訓練
│   ├── dashboard.py            # 即時視覺化 (含 25D 熱圖)
│   └── requirements.txt        # 依賴套件
│
├── notebooks/                   # 實驗記錄
│   └── Pacman_Training.ipynb
│
├── weights/                     # 模型權重
│   └── .gitkeep
│
├── .gitignore
└── README.md
```

---

## ⚙️ 配置參數

### 基礎版 (13維)

| 參數 | 值 |
|-----|---|
| input_dim | 13 |
| batch_size | 32 |
| lr | 0.0005 |
| gamma | 0.95 |
| epsilon_decay | 0.998 |
| port | 9999 |

### 旗艦版 (25維)

| 參數 | 值 |
|-----|---|
| input_dim | 25 |
| batch_size | 128 |
| lr | 0.0005 |
| gamma | 0.95 |
| epsilon_decay | 0.999 |
| port | 9998 |

---

## 🔧 通訊協定

| 訊息類型 | 方向 | 內容 |
|---------|------|------|
| `get_action` | C→S | 傳送遊戲狀態，回傳動作 |
| `experience` | C→S | 傳送經驗 tuple (s,a,r,s',done) |
| `episode_end` | C→S | 回合結束，回傳獎勵 |
| `save_request` | C→S | 請求儲存模型 |
| `load_request` | C→S | 請求載入模型 |

---

## 🌟 未來擴展

### MarketTransformer 接口

```python
from model import MarketTransformer

# 預留比特幣價格預測接口
transformer = MarketTransformer(
    input_dim=10,      # OHLCV + 技術指標
    d_model=128,
    nhead=8,
    num_layers=4,
    prediction_len=24   # 預測未來 24 小時
)
```

---

## 📜 版權聲明

本專案使用的底層遊戲引擎來自 **UC Berkeley CS188** 專案：

- [UC Berkeley CS188 Pacman Projects](http://ai.berkeley.edu/project_overview.html)

```
Copyright (c) 2017, UC Berkeley
All rights reserved.
```

本專案使用gemini以及openclaw協作完成，作為分散式強化學習研究用途。

---

## 📄 授權

MIT License

---

## 🛠️ 技術堆疊

| 元件 | 技術 |
|-----|------|
| Client | Python 2.7, Tkinter |
| Server | Python 3.12, PyTorch 2.0+ |
| GPU | NVIDIA RTX 4080 |
| 通訊 | TCP Socket + Pickle |
| 視覺化 | Matplotlib, Seaborn |
