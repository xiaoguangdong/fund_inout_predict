#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
快速分析预测结果和分数问题
"""

import pandas as pd

def analyze_prediction_accuracy():
    """分析预测精度问题"""
    
    print("=== 预测结果分析 ===")
    
    # 读取预测结果（指定列名）
    predict_df = pd.read_csv('data/tc_comp_predict_table.csv', header=None, names=['date', 'purchase', 'redeem'])
    print("预测结果样本:")
    print(predict_df.head())
    print(f"预测申购平均值（元）: {predict_df['purchase'].mean()/100:,.0f}")
    print(f"预测赎回平均值（元）: {predict_df['redeem'].mean()/100:,.0f}")
    
    # 读取原始数据
    df = pd.read_csv('data/user_balance_table.csv')
    daily_totals = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    
    # 筛选8月数据
    august_data = daily_totals[daily_totals.index.str.contains('201408')]
    print("\n=== 8月实际数据 ===")
    print(f"实际申购平均值（元）: {august_data['total_purchase_amt'].mean()/100:,.0f}")
    print(f"实际赎回平均值（元）: {august_data['total_redeem_amt'].mean()/100:,.0f}")
    
    # 计算相对误差
    purchase_error = abs(predict_df['purchase'].mean() - august_data['total_purchase_amt'].mean()) / august_data['total_purchase_amt'].mean()
    redeem_error = abs(predict_df['redeem'].mean() - august_data['total_redeem_amt'].mean()) / august_data['total_redeem_amt'].mean()
    
    print(f"\n=== 相对误差分析 ===")
    print(f"申购误差: {purchase_error:.4f} ({purchase_error*100:.2f}%)")
    print(f"赎回误差: {redeem_error:.4f} ({redeem_error*100:.2f}%)")
    
    if purchase_error > 0.3:
        print("❌ 申购误差超过30%，得分为0！")
    if redeem_error > 0.3:
        print("❌ 赎回误差超过30%，得分为0！")
    
    # 评分函数估算（基于文档说明）
    def score_function(error):
        """简化的评分函数"""
        if error == 0:
            return 10
        elif error > 0.3:
            return 0
        else:
            # 线性递减（实际函数未知，但确保单调递减）
            return 10 * (1 - error / 0.3)
    
    purchase_score = score_function(purchase_error)
    redeem_score = score_function(redeem_error)
    total_score = purchase_score * 0.45 + redeem_score * 0.55
    
    print(f"\n=== 估算得分 ===")
    print(f"申购得分: {purchase_score:.2f}/10")
    print(f"赎回得分: {redeem_score:.2f}/10")
    print(f"总得分: {total_score:.2f}/10")
    print(f"总分（满分10分）: {total_score:.2f}")
    
    return {
        'purchase_error': purchase_error,
        'redeem_error': redeem_error,
        'total_score': total_score,
        'purchase_score': purchase_score,
        'redeem_score': redeem_score
    }

if __name__ == "__main__":
    result = analyze_prediction_accuracy()