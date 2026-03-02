# coding: utf-8
import sys
# === 解決 Python 2.7 中文編碼當機的神器 ===
reload(sys)
sys.setdefaultencoding('utf-8')
# ==========================================

from game import Agent, Directions
import socket
import json
import random

def get_feature_vector(state):
    """
    將遊戲狀態轉換為神經網路可讀取的座標向量 (Normalized Tensor)
    """
    # 1. 取得地圖基本資訊 (宏觀位階)
    walls = state.getWalls()
    width = walls.width
    height = walls.height
    
    # 2. 小精靈座標 (正規化至 0-1 區間)
    pac_x, pac_y = state.getPacmanPosition()
    features = [float(pac_x) / width, float(pac_y) / height]
    
    # 3. 鬼魂資訊 (動態對沖與風險控管)
    ghost_states = state.getGhostStates()
    for ghost in ghost_states:
        gx, gy = ghost.getPosition()
        # 相對距離與方向
        features.append((gx - pac_x) / float(width))
        features.append((gy - pac_y) / float(height))
        # 驚嚇時間 (時效性修正：類比結算前最大痛點參考價值)
        features.append(ghost.scaredTimer / 40.0) 
        
    # 4. 最近豆子資訊 (獲利潛力)
    food_grid = state.getFood()
    food_list = food_grid.asList()
    if food_list:
        # 尋找最近的豆子
        min_dist = min([abs(fx - pac_x) + abs(fy - pac_y) for fx, fy in food_list])
        features.append(float(min_dist) / (width + height))
    else:
        features.append(0.0)

    # 5. 牆壁感測 (阻力轉動力意識：檢測上下左右是否為牆)
    for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
        next_x, next_y = int(pac_x + dx), int(pac_y + dy)
        if walls[next_x][next_y]:
            features.append(1.0) # 有牆
        else:
            features.append(0.0) # 通路

    return features

class NNAgent(Agent):
    def __init__(self):
        self.host = '192.168.2.100' # <--- 確保這與 Linux PC 的 hostname -I 一致
        self.port = 9999
        self.client_socket = None
        self.connected = False
        
        # 初始化損益追蹤
        self.last_score = 0
        self.last_state = None
        self.last_action_idx = 0
        self.actions_map = ["North", "South", "East", "West"]
        self.rev_actions = {"North": 0, "South": 1, "East": 2, "West": 3}

        print "\n[DEBUG] --- 啟動連線程序 ---"
        print "[DEBUG] 目標 IP: %s | Port: %d" % (self.host, self.port)
        
        try:
            # 1. 建立 Socket
            self.client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.client_socket.settimeout(3.0) # 設置 3 秒超時，避免無限掛單
            
            # 2. 嘗試連線
            print "[DEBUG] 正在嘗試與 RTX 4080 握手..."
            self.client_socket.connect((self.host, self.port))
            self.connected = True
            print "✅ [SUCCESS] 連線成功！大腦已接管操作。"
        except socket.timeout:
            print "❌ [ERROR] 連線超時：Linux PC 可能沒開 Server 或防火牆擋住了。"
        except socket.error as e:
            print "❌ [ERROR] Socket 錯誤: %s" % e
            print "[DEBUG] 請檢查 Linux 端是否執行了 start_train_server()"
        except Exception as e:
            print "❌ [ERROR] 未知錯誤: %s" % e

    def getAction(self, state):
        current_score = state.getScore()
        reward = current_score - self.last_score
        done = state.isWin() or state.isLose()
        if state.isLose(): reward = -500 
        
        # 取得 13 維特徵 (使用你之前定義的 get_feature_vector)
        current_features = get_feature_vector(state)

        if not self.connected:
            # 如果斷連，執行備援隨機策略 (風控)
            return self.get_backup_action(state)

        try:
            # 打包數據
            payload = {
                "state": self.last_state if self.last_state else current_features,
                "action_idx": self.last_action_idx,
                "reward": float(reward),
                "next_state": current_features,
                "done": done
            }
            
            # 傳送數據並打印 log
            json_data = json.dumps(payload)
            print "[TX] 傳送數據 (長度: %d)" % len(json_data)
            self.client_socket.sendall(json_data)
            
            # 接收指令
            if not done:
                res = self.client_socket.recv(1024).decode('utf-8')
                if not res:
                    print "⚠️ [WARN] 收到空回傳，Server 可能已中斷。"
                    self.connected = False
                    return self.get_backup_action(state)
                
                action_name = res
                print "[RX] 接收指令: %s | 當前得分: %d" % (action_name, current_score)
            else:
                action_name = "Stop"

            # 更新歷史
            self.last_score = current_score
            self.last_state = current_features
            self.last_action_idx = self.rev_actions.get(action_name, 0)
            
            return self.validate_action(action_name, state)

        except Exception as e:
            print "❌ [RUNTIME ERROR] 通訊中斷: %s" % e
            self.connected = False
            return self.get_backup_action(state)

    def validate_action(self, action, state):
        legal = state.getLegalPacmanActions()
        if action in legal: return action
        return random.choice(legal) if legal else Directions.STOP

    def get_backup_action(self, state):
        return random.choice(state.getLegalPacmanActions())