#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
运行所有模型V1-V8
"""

import subprocess
import sys
import os

PYTHON = '/Users/sunny/miniconda3/bin/python3'
BASE_DIR = '/Users/sunny/SourceCode/fund_inout_predict'

models = [
    ('V1', 'src/fundamt_predict_model_v1.py'),
    ('V2', 'src/fundamt_predict_model_v2.py'),
    ('V3', 'src/fundamt_predict_model_v3.py'),
    ('V4_ARIMA', 'src/fundamt_predict_model_v4_arima.py'),
    ('V4_Ensemble', 'src/fundamt_predict_model_v4_ensemble.py'),
    ('V5', 'src/fundamt_predict_model_v5_enhanced.py'),
    ('V6', 'src/fundamt_predict_model_v6_cnn_lstm.py'),
    ('V7', 'src/fundamt_predict_model_v7_prophet.py'),
    ('V8', 'src/fundamt_predict_model_v8_prophet_optimized.py'),
]

def run_model(name, script):
    """运行单个模型"""
    print("=" * 80)
    print(f">>> 运行 {name} 模型...")
    print("=" * 80)
    
    script_path = os.path.join(BASE_DIR, script)
    
    try:
        result = subprocess.run(
            [PYTHON, script_path],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            timeout=300  # 5分钟超时
        )
        
        # 输出最后50行
        lines = result.stdout.split('\n')
        error_lines = result.stderr.split('\n')
        
        if lines:
            print('\n'.join(lines[-50:]))
        if error_lines and any(error_lines):
            print('\n'.join(error_lines[-30:]))
        
        if result.returncode != 0:
            print(f"\n⚠️ {name} 模型运行出错 (返回码: {result.returncode})")
        else:
            print(f"\n✅ {name} 模型运行完成")
        
    except subprocess.TimeoutExpired:
        print(f"\n⏱️ {name} 模型运行超时")
    except Exception as e:
        print(f"\n❌ {name} 模型运行异常: {e}")
    
    print()

def main():
    print("=" * 80)
    print("运行所有模型 V1-V8")
    print("=" * 80)
    print()
    
    for name, script in models:
        run_model(name, script)
    
    print("=" * 80)
    print("所有模型运行完成！")
    print("=" * 80)

if __name__ == "__main__":
    main()

