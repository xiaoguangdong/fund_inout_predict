#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
深度分析分数差距问题
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

def deep_analysis_score_gap():
    """深度分析分数差距问题"""
    
    print("=== 深度分析分数差距问题 ===")
    
    # 1. 读取所有数据
    df = pd.read_csv('data/user_balance_table.csv')
    daily_totals = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    
    # 2. 检查数据范围和分布
    print("\n1. 原始数据完整分析:")
    print(f"数据时间范围: {daily_totals.index.min()} - {daily_totals.index.max()}")
    print(f"申购数据统计:")
    print(f"  平均值: {daily_totals['total_purchase_amt'].mean()/100:,.0f} 元")
    print(f"  中位数: {daily_totals['total_purchase_amt'].median()/100:,.0f} 元")
    print(f"  标准差: {daily_totals['total_purchase_amt'].std()/100:,.0f} 元")
    print(f"  最小值: {daily_totals['total_purchase_amt'].min()/100:,.0f} 元")
    print(f"  最大值: {daily_totals['total_purchase_amt'].max()/100:,.0f} 元")
    
    print(f"\n赎回数据统计:")
    print(f"  平均值: {daily_totals['total_redeem_amt'].mean()/100:,.0f} 元")
    print(f"  中位数: {daily_totals['total_redeem_amt'].median()/100:,.0f} 元")
    print(f"  标准差: {daily_totals['total_redeem_amt'].std()/100:,.0f} 元")
    print(f"  最小值: {daily_totals['total_redeem_amt'].min()/100:,.0f} 元")
    print(f"  最大值: {daily_totals['total_redeem_amt'].max()/100:,.0f} 元")
    
    # 3. 按月分析
    print("\n2. 按月数据分析:")
    daily_totals['month'] = daily_totals.index // 100
    monthly_stats = daily_totals.groupby('month')[['total_purchase_amt', 'total_redeem_amt']].agg(['mean', 'std', 'min', 'max'])
    
    for month in sorted(daily_totals['month'].unique()):
        month_data = daily_totals[daily_totals['month'] == month]
        print(f"\n{month}月 ({len(month_data)}天):")
        print(f"  申购平均: {month_data['total_purchase_amt'].mean()/100:,.0f} 元")
        print(f"  赎回平均: {month_data['total_redeem_amt'].mean()/100:,.0f} 元")
    
    # 4. 检查我们的预测
    print("\n3. 当前预测结果分析:")
    try:
        # 读取我们的预测结果
        predict_df = pd.read_csv('data/comp_predict_table.csv', header=None, names=['date', 'purchase', 'redeem'])
        print(f"预测申购平均: {predict_df['purchase'].mean()/100:,.0f} 元")
        print(f"预测赎回平均: {predict_df['redeem'].mean()/100:,.0f} 元")
        print(f"预测申购范围: {predict_df['purchase'].min()/100:,.0f} - {predict_df['purchase'].max()/100:,.0f} 元")
        print(f"预测赎回范围: {predict_df['redeem'].min()/100:,.0f} - {predict_df['redeem'].max()/100:,.0f} 元")
        
        # 计算与8月的误差
        august_data = daily_totals[(daily_totals.index >= 20140801) & (daily_totals.index <= 20140831)]
        aug_purchase_mean = august_data['total_purchase_amt'].mean()
        aug_redeem_mean = august_data['total_redeem_amt'].mean()
        
        pred_purchase_mean = predict_df['purchase'].mean()
        pred_redeem_mean = predict_df['redeem'].mean()
        
        purchase_error = abs(pred_purchase_mean - aug_purchase_mean) / aug_purchase_mean
        redeem_error = abs(pred_redeem_mean - aug_redeem_mean) / aug_redeem_mean
        
        print(f"\n4. 误差分析:")
        print(f"申购误差: {purchase_error:.4f} ({purchase_error*100:.2f}%)")
        print(f"赎回误差: {redeem_error:.4f} ({redeem_error*100:.2f}%)")
        
        # 5. 评分函数分析
        print(f"\n5. 评分分析:")
        if purchase_error > 0.3:
            purchase_score = 0
            print(f"申购误差超过30%，得分为0")
        else:
            # 线性递减到0
            purchase_score = 10 * (1 - purchase_error / 0.3)
            print(f"申购得分: {purchase_score:.2f}/10")
        
        if redeem_error > 0.3:
            redeem_score = 0
            print(f"赎回误差超过30%，得分为0")
        else:
            redeem_score = 10 * (1 - redeem_error / 0.3)
            print(f"赎回得分: {redeem_score:.2f}/10")
        
        total_score = purchase_score * 0.45 + redeem_score * 0.55
        print(f"总得分: {total_score:.2f}/10")
        
        # 6. 分析为什么得分这么低
        print(f"\n6. 得分低的原因分析:")
        if purchase_error > 0.3:
            print(f"❌ 申购误差{purchase_error*100:.1f}% 超过30%红线")
        if redeem_error > 0.3:
            print(f"❌ 赎回误差{redeem_error*100:.1f}% 超过30%红线")
        
        # 7. 重新审视基准月份
        print(f"\n7. 基准月份重新选择:")
        for month in [201406, 201407, 201408]:
            month_data = daily_totals[daily_totals['month'] == month]
            if len(month_data) > 0:
                purchase_mean = month_data['total_purchase_amt'].mean()
                redeem_mean = month_data['total_redeem_amt'].mean()
                print(f"{month}月: 申购{purchase_mean/100:,.0f}元, 赎回{redeem_mean/100:,.0f}元")
        
        return {
            'august_error': (purchase_error, redeem_error),
            'scores': (purchase_score, redeem_score, total_score),
            'monthly_stats': monthly_stats
        }
        
    except Exception as e:
        print(f"读取预测结果时出错: {e}")
        return None

def analyze_september_trends():
    """分析9月的真实趋势"""
    
    print("\n=== 9月真实趋势分析 ===")
    
    # 读取原始数据
    df = pd.read_csv('data/user_balance_table.csv')
    daily_totals = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    
    # 检查是否有9月数据
    september_data = daily_totals[(daily_totals.index >= 20140901) & (daily_totals.index <= 20140930)]
    
    if len(september_data) > 0:
        print(f"找到9月实际数据 {len(september_data)} 天:")
        print(f"9月申购平均: {september_data['total_purchase_amt'].mean()/100:,.0f} 元")
        print(f"9月赎回平均: {september_data['total_redeem_amt'].mean()/100:,.0f} 元")
        
        # 比较8月和9月
        august_data = daily_totals[(daily_totals.index >= 20140801) & (daily_totals.index <= 20140831)]
        print(f"\n8月vs9月比较:")
        aug_purchase = august_data['total_purchase_amt'].mean()/100
        sep_purchase = september_data['total_purchase_amt'].mean()/100
        aug_redeem = august_data['total_redeem_amt'].mean()/100
        sep_redeem = september_data['total_redeem_amt'].mean()/100
        
        print(f"申购变化: {aug_purchase:,.0f} → {sep_purchase:,.0f} ({((sep_purchase-aug_purchase)/aug_purchase*100):+.1f}%)")
        print(f"赎回变化: {aug_redeem:,.0f} → {sep_redeem:,.0f} ({((sep_redeem-aug_redeem)/aug_redeem*100):+.1f}%)")
        
        return september_data
    else:
        print("没有找到9月实际数据，这是测试集")
        return None

if __name__ == "__main__":
    result = deep_analysis_score_gap()
    september_data = analyze_september_trends()
