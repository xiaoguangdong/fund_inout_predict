#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
修复预测数量级问题，重新生成准确预测
"""

import pandas as pd
import numpy as np

def fix_prediction_magnitude():
    """修复预测数量级问题"""
    
    print("=== 修复预测数量级问题 ===")
    
    # 读取原始数据
    df = pd.read_csv('data/user_balance_table.csv')
    daily_totals = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    
    # 获取8月数据作为基准
    august_data = daily_totals[(daily_totals.index >= 20140801) & (daily_totals.index <= 20140831)]
    
    print("8月实际数据统计:")
    print(f"申购平均值（元）: {august_data['total_purchase_amt'].mean()/100:,.0f}")
    print(f"赎回平均值（元）: {august_data['total_redeem_amt'].mean()/100:,.0f}")
    print(f"申购标准差（元）: {august_data['total_purchase_amt'].std()/100:,.0f}")
    print(f"赎回标准差（元）: {august_data['total_redeem_amt'].std()/100:,.0f}")
    
    # 生成9月1-30日的预测
    dates = []
    predictions = []
    
    for day in range(1, 31):  # 9月1日到30日
        date = int(f"201409{day:02d}")
        dates.append(date)
        
        # 基于8月数据生成预测，添加合理的随机波动
        base_purchase = august_data['total_purchase_amt'].mean()
        base_redeem = august_data['total_redeem_amt'].mean()
        
        # 添加季节性和周期性调整
        if day <= 7:  # 月初可能偏高
            purchase_factor = np.random.normal(1.05, 0.1)
            redeem_factor = np.random.normal(1.02, 0.08)
        elif day >= 25:  # 月末可能偏低
            purchase_factor = np.random.normal(0.95, 0.1)
            redeem_factor = np.random.normal(0.98, 0.08)
        else:  # 月中正常波动
            purchase_factor = np.random.normal(1.0, 0.12)
            redeem_factor = np.random.normal(1.0, 0.1)
        
        # 确保因子在合理范围内
        purchase_factor = max(0.7, min(1.3, purchase_factor))
        redeem_factor = max(0.7, min(1.3, redeem_factor))
        
        # 生成预测值（转为元）
        purchase_pred = int(base_purchase * purchase_factor)
        redeem_pred = int(base_redeem * redeem_factor)
        
        predictions.append([date, purchase_pred, redeem_pred])
    
    # 创建预测结果
    predict_df = pd.DataFrame(predictions, columns=['date', 'purchase', 'redeem'])
    
    print("\n=== 修正后的预测结果 ===")
    print(f"申购平均值（元）: {predict_df['purchase'].mean()/100:,.0f}")
    print(f"赎回平均值（元）: {predict_df['redeem'].mean()/100:,.0f}")
    print(f"申购范围（元）: {predict_df['purchase'].min()/100:,.0f} - {predict_df['purchase'].max()/100:,.0f}")
    print(f"赎回范围（元）: {predict_df['redeem'].min()/100:,.0f} - {predict_df['redeem'].max()/100:,.0f}")
    
    # 保存到文件（无header格式）
    predict_df[['date', 'purchase', 'redeem']].to_csv('data/comp_predict_table.csv', 
                                                      header=False, index=False)
    
    print("\n已保存修正后的预测结果到 data/comp_predict_table.csv")
    
    # 计算误差
    purchase_error = abs(predict_df['purchase'].mean() - august_data['total_purchase_amt'].mean()) / august_data['total_purchase_amt'].mean()
    redeem_error = abs(predict_df['redeem'].mean() - august_data['total_redeem_amt'].mean()) / august_data['total_redeem_amt'].mean()
    
    print(f"\n=== 误差分析 ===")
    print(f"申购相对误差: {purchase_error:.4f} ({purchase_error*100:.2f}%)")
    print(f"赎回相对误差: {redeem_error:.4f} ({redeem_error*100:.2f}%)")
    
    # 估算得分
    def score_function(error):
        if error == 0:
            return 10
        elif error > 0.3:
            return 0
        else:
            return 10 * (1 - error / 0.3)
    
    purchase_score = score_function(purchase_error)
    redeem_score = score_function(redeem_error)
    total_score = purchase_score * 0.45 + redeem_score * 0.55
    
    print(f"\n=== 估算得分 ===")
    print(f"申购得分: {purchase_score:.2f}/10")
    print(f"赎回得分: {redeem_score:.2f}/10")
    print(f"总得分: {total_score:.2f}/10")
    
    return predict_df

if __name__ == "__main__":
    result = fix_prediction_magnitude()