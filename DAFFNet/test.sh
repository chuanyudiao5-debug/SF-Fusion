#!/bin/bash

# 运行训练脚本
echo "Starting training..."
python testOASIS1_semi_DICE-ASSD-NJD.py

# 检查训练脚本是否成功运行
if [ $? -eq 0 ]; then
    echo "Training completed successfully. Starting testing..."
    # 运行测试脚本
    python testOASIS3_semi_DICE-ASSD-NJD.py
else
    echo "Training script failed. Testing will not proceed."
fi
