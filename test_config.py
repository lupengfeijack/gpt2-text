#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
测试配置文件，验证模型参数配置是否正确
"""
import sys
import os

# 添加当前目录到路径
sys.path.append('/workspace')

# 导入配置
from improved_gpt2_finetuning import ImprovedConfig

def test_config():
    print("测试改进版GPT-2配置...")
    config = ImprovedConfig()
    
    print(f"模型初始化方式: {config.init_from}")
    print(f"Transformer层数: {config.n_layer}")
    print(f"注意力头数: {config.n_head}")
    print(f"嵌入维度: {config.n_embd}")
    print(f"偏置设置: {config.bias}")
    print(f"批次大小: {config.batch_size}")
    print(f"梯度累积步数: {config.gradient_accumulation_steps}")
    print(f"有效批次大小: {config.batch_size * config.gradient_accumulation_steps}")
    print(f"是否适配P100显存: {config.batch_size == 1}")  # 应该是1以适配P100
    
    # 验证模型大小限制
    if config.init_from == 'gpt2':
        expected_params = 124.44  # GPT-2大约124M参数
        print(f"使用GPT-2模型，参数约{expected_params}M，小于400M要求: ✓")
    else:
        print(f"警告: 使用了非GPT-2模型: {config.init_from}")
    
    # 验证P100适配
    if config.batch_size == 1 and config.gradient_accumulation_steps == 128:
        print("P100显存适配配置: ✓ (batch_size=1, gradient_accumulation_steps=128)")
    else:
        print(f"警告: P100显存适配配置可能不正确: batch_size={config.batch_size}, grad_acc_steps={config.gradient_accumulation_steps}")
    
    print("\n配置测试完成！")

if __name__ == "__main__":
    test_config()