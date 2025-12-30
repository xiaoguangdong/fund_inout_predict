#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
平稳性检验专项分析
分析申购序列是否平稳，以及ARIMA(1,1,1)如何处理
"""

import pandas as pd
import numpy as np
import os

try:
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.arima.model import ARIMA
    HAS_STATSMODELS = True
    print("✅ Statsmodels库可用")
except ImportError:
    HAS_STATSMODELS = False
    print("❌ Statsmodels库不可用")

def load_data():
    """加载数据"""
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'user_balance_table.csv')
    
    try:
        df = pd.read_csv(data_path)
        print(f"✅ 数据加载成功，数据形状: {df.shape}")
        
        # 转换日期格式
        df['report_date'] = pd.to_datetime(df['report_date'].astype(str), format='%Y%m%d')
        
        # 按日期汇总
        daily_totals = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
        
        return daily_totals
    except Exception as e:
        print(f"❌ 数据加载失败: {e}")
        return None

def check_stationarity(series, name):
    """ADF平稳性检验"""
    if not HAS_STATSMODELS:
        print(f"跳过{name}的ADF检验 - statsmodels不可用")
        return None
    
    print(f"\n{'='*50}")
    print(f"{name} ADF平稳性检验")
    print('='*50)
    
    # ADF检验
    adf_result = adfuller(series)
    
    print(f"ADF统计量: {adf_result[0]:.6f}")
    print(f"p值: {adf_result[1]:.6f}")
    print(f"临界值:")
    for key, value in adf_result[4].items():
        print(f"  {key}: {value:.6f}")
    
    # 平稳性判断
    if adf_result[1] <= 0.05:
        print(f"结论: {name}序列是平稳序列 ✅")
        print("  原因: p值 ≤ 0.05，拒绝原假设（存在单位根）")
        is_stationary = True
    else:
        print(f"结论: {name}序列是非平稳序列 ❌")
        print("  原因: p值 > 0.05，不能拒绝原假设（存在单位根）")
        is_stationary = False
    
    return is_stationary

def analyze_arima_order():
    """分析ARIMA(1,1,1)参数的含义"""
    print(f"\n{'='*60}")
    print("ARIMA(1,1,1)参数解释")
    print('='*60)
    
    print("ARIMA(p,d,q)参数含义:")
    print("  • p (AR): 自回归阶数 = 1")
    print("    - 使用滞后1期的观测值")
    print("    - 捕捉序列的自相关关系")
    print()
    print("  • d (差分): 差分阶数 = 1")
    print("    - 对原序列进行一阶差分")
    print("    - 差分操作: Δy_t = y_t - y_{t-1}")
    print("    - 目的是消除非平稳性")
    print()
    print("  • q (MA): 移动平均阶数 = 1")
    print("    - 使用滞后1期的误差项")
    print("    - 捕捉模型的随机扰动")
    
    print(f"\n差分操作的重要性:")
    print("  • 如果原序列是平稳的：")
    print("    - ARIMA(1,1,1)仍能工作，但可能过度差分")
    print("    - 模型会自动适应")
    print()
    print("  • 如果原序列是非平稳的：")
    print("    - 一阶差分会将非平稳序列转换为平稳序列")
    print("    - 这是ARIMA模型的核心优势")
    print()
    print("  • 差分效果：")
    print("    - 消除趋势性")
    print("    - 减少序列方差")
    print("    - 使序列更接近白噪声")

def main():
    """主函数"""
    print("基金申购赎回序列平稳性分析")
    print("="*60)
    
    # 加载数据
    daily_data = load_data()
    if daily_data is None:
        return
    
    # 提取序列
    purchase_series = daily_data['total_purchase_amt'].values
    redeem_series = daily_data['total_redeem_amt'].values
    
    print(f"数据基本信息:")
    print(f"  • 申购序列长度: {len(purchase_series)}")
    print(f"  • 赎回序列长度: {len(redeem_series)}")
    print(f"  • 申购序列统计:")
    print(f"    - 均值: {np.mean(purchase_series):,.0f}")
    print(f"    - 标准差: {np.std(purchase_series):,.0f}")
    print(f"  • 赎回序列统计:")
    print(f"    - 均值: {np.mean(redeem_series):,.0f}")
    print(f"    - 标准差: {np.std(redeem_series):,.0f}")
    
    # 平稳性检验
    purchase_stationary = check_stationarity(purchase_series, "申购金额")
    redeem_stationary = check_stationarity(redeem_series, "赎回金额")
    
    # ARIMA参数解释
    analyze_arima_order()
    
    # 总结
    print(f"\n{'='*60}")
    print("平稳性分析总结")
    print('='*60)
    
    print("关于申购序列是否平稳的问题:")
    
    if purchase_stationary is not None:
        if purchase_stationary:
            print("  ✅ 申购序列是平稳的")
            print("     ARIMA(1,1,1)仍然适用，即使可能会过度差分")
        else:
            print("  ❌ 申购序列是非平稳的")
            print("     ARIMA(1,1,1)通过一阶差分将其转换为平稳序列")
    else:
        print("  ⚠️  无法进行平稳性检验（缺少statsmodels）")
    
    print(f"\n关键结论:")
    print("  • ARIMA(1,1,1)能处理平稳和非平稳序列")
    print("  • d=1的差分项是处理非平稳性的关键")
    print("  • 不管原序列是否平稳，ARIMA(1,1,1)都能建模")
    print("  • 这是ARIMA模型相比AR/MA模型的优势")

if __name__ == "__main__":
    main()