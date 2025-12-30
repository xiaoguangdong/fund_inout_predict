#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
检查数据连续性和断层问题
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def check_data_continuity():
    """检查历史数据和预测数据的连续性"""
    print("=" * 60)
    print("🔍 数据连续性检查")
    print("=" * 60)
    
    # 1. 读取历史数据
    df = pd.read_csv('../data/user_balance_table.csv')
    df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
    
    # 筛选8月数据
    aug_data = df[df['report_date'].dt.strftime('%Y-%m') == '2014-08'].copy()
    aug_daily = aug_data.groupby('report_date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    # 2. 读取预测数据
    pred = pd.read_csv('../data/arima_prediction_september.csv')
    pred['report_date'] = pd.to_datetime(pred['report_date'], format='%Y%m%d')
    
    # 3. 边界值检查
    print("\n1. 边界值连续性检查:")
    print("-" * 40)
    
    last_aug = aug_daily.iloc[-1]
    first_sep = pred.iloc[0]
    
    print(f"8月31日 (2014-08-31):")
    print(f"  申购: {last_aug['total_purchase_amt']:,.0f}")
    print(f"  赎回: {last_aug['total_redeem_amt']:,.0f}")
    
    print(f"\n9月1日 (2014-09-01):")
    print(f"  申购预测: {first_sep['purchase']:,.0f}")
    print(f"  赎回预测: {first_sep['redeem']:,.0f}")
    
    # 计算变化幅度
    purchase_change = (first_sep['purchase'] - last_aug['total_purchase_amt']) / last_aug['total_purchase_amt'] * 100
    redeem_change = (first_sep['redeem'] - last_aug['total_redeem_amt']) / last_aug['total_redeem_amt'] * 100
    
    print(f"\n变化幅度:")
    print(f"  申购: {purchase_change:+.1f}%")
    print(f"  赎回: {redeem_change:+.1f}%")
    
    # 4. 数据范围对比
    print(f"\n2. 数据范围对比:")
    print("-" * 40)
    
    print(f"8月申购范围: {aug_daily['total_purchase_amt'].min():,.0f} - {aug_daily['total_purchase_amt'].max():,.0f}")
    print(f"9月申购预测范围: {pred['purchase'].min():,.0f} - {pred['purchase'].max():,.0f}")
    print(f"8月赎回范围: {aug_daily['total_redeem_amt'].min():,.0f} - {aug_daily['total_redeem_amt'].max():,.0f}")
    print(f"9月赎回预测范围: {pred['redeem'].min():,.0f} - {pred['redeem'].max():,.0f}")
    
    # 5. 平均值对比
    print(f"\n3. 平均值对比:")
    print("-" * 40)
    
    aug_purchase_avg = aug_daily['total_purchase_amt'].mean()
    aug_redeem_avg = aug_daily['total_redeem_amt'].mean()
    sep_purchase_avg = pred['purchase'].mean()
    sep_redeem_avg = pred['redeem'].mean()
    
    print(f"8月申购平均值: {aug_purchase_avg:,.0f}")
    print(f"9月申购预测平均值: {sep_purchase_avg:,.0f}")
    print(f"申购平均值变化: {(sep_purchase_avg - aug_purchase_avg) / aug_purchase_avg * 100:+.1f}%")
    
    print(f"\n8月赎回平均值: {aug_redeem_avg:,.0f}")
    print(f"9月赎回预测平均值: {sep_redeem_avg:,.0f}")
    print(f"赎回平均值变化: {(sep_redeem_avg - aug_redeem_avg) / aug_redeem_avg * 100:+.1f}%")
    
    # 6. 检查异常值
    print(f"\n4. 数据质量检查:")
    print("-" * 40)
    
    print(f"申购预测负值数量: {(pred['purchase'] < 0).sum()}")
    print(f"赎回预测负值数量: {(pred['redeem'] < 0).sum()}")
    
    # 7. 生成连续性可视化
    print(f"\n5. 生成连续性检查图表...")
    
    # 合并数据用于绘图
    aug_daily['type'] = '历史数据'
    pred['type'] = '预测数据'
    pred.rename(columns={'purchase': 'total_purchase_amt', 'redeem': 'total_redeem_amt'}, inplace=True)
    
    # 选择最后10天历史数据和前10天预测数据
    recent_aug = aug_daily.tail(10)
    early_sep = pred.head(10)
    
    # 绘图
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
    
    # 申购数据
    ax1.plot(recent_aug['report_date'], recent_aug['total_purchase_amt'], 'bo-', label='8月历史申购', linewidth=2)
    ax1.plot(early_sep['report_date'], early_sep['total_purchase_amt'], 'ro--', label='9月预测申购', linewidth=2)
    ax1.axvline(x=pd.Timestamp('2014-08-31'), color='gray', linestyle=':', alpha=0.7, label='分界线')
    ax1.set_title('申购数据连续性检查', fontsize=14)
    ax1.set_ylabel('申购金额')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 赎回数据
    ax2.plot(recent_aug['report_date'], recent_aug['total_redeem_amt'], 'bo-', label='8月历史赎回', linewidth=2)
    ax2.plot(early_sep['report_date'], early_sep['total_redeem_amt'], 'ro--', label='9月预测赎回', linewidth=2)
    ax2.axvline(x=pd.Timestamp('2014-08-31'), color='gray', linestyle=':', alpha=0.7, label='分界线')
    ax2.set_title('赎回数据连续性检查', fontsize=14)
    ax2.set_xlabel('日期')
    ax2.set_ylabel('赎回金额')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('../img/data_continuity_check.png', dpi=300, bbox_inches='tight')
    print("连续性检查图表已保存到: ../img/data_continuity_check.png")
    
    # 8. 结论和建议
    print(f"\n6. 结论和建议:")
    print("-" * 40)
    
    if abs(purchase_change) > 30 or abs(redeem_change) > 30:
        print("⚠️  发现数据断层问题:")
        if abs(purchase_change) > 30:
            print(f"   - 申购数据在8/31到9/1间变化过大 ({purchase_change:+.1f}%)")
        if abs(redeem_change) > 30:
            print(f"   - 赎回数据在8/31到9/1间变化过大 ({redeem_change:+.1f}%)")
        print("\n💡 建议:")
        print("   1. 检查ARIMA模型参数设置")
        print("   2. 考虑使用更长的历史数据")
        print("   3. 添加季节性调整")
        print("   4. 检查模型收敛性")
    else:
        print("✅ 数据连续性良好")
        if abs(purchase_change) > 15:
            print(f"   - 申购有适度变化 ({purchase_change:+.1f}%)")
        if abs(redeem_change) > 15:
            print(f"   - 赎回有适度变化 ({redeem_change:+.1f}%)")

if __name__ == "__main__":
    check_data_continuity()