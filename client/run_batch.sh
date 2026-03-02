#!/bin/bash

# 設定訓練場次 (類比於總交易筆數)
TOTAL_GAMES=5120

echo "--------------------------------------------------"
echo "🔥 RTX 4080 聯網訓練模式：準備執行 $TOTAL_GAMES 場"
echo "--------------------------------------------------"

for ((i=1; i<=TOTAL_GAMES; i++))
do
    START_TIME=$(date +%s)
    
    # 執行小精靈 (-q 為靜態模式，提升 10 倍數據吞吐量)
    python pacman.py -p NNAgent -q
    
    END_TIME=$(date +%s)
    DURATION=$((END_TIME - START_TIME))
    
    echo "✅ 第 $i 場結束 | 耗時: ${DURATION}s | 進度: $i/$TOTAL_GAMES"
done

echo "--------------------------------------------------"
echo "🏁 5120 場訓練任務完成！請到 Linux Server 查看權重優化結果。"
echo "--------------------------------------------------"