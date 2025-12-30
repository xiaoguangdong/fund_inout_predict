#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金申购赎回预测评分分析
根据题目要求计算预测分值
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

def calculate_score_function(error_ratio):
    """
    根据误差计算得分函数
    根据题目描述：
    - 当Purchase_i = 0时，得分为10分
    - 当Purchase_i > 0.3时，得分为0分
    - 误差与得分之间的计算公式为单调递减的
    """
    if error_ratio <= 0:
        return 10.0
    elif error_ratio >= 0.3:
        return 0.0
    else:
        # 使用线性递减函数（这是最简单且单调的函数）
        return 10.0 * (1 - error_ratio / 0.3)

def load_and_process_data():
    """加载和处理数据"""
    print("=" * 60)
    print("📊 基金申购赎回预测评分分析")
    print("=" * 60)
    
    # 1. 读取历史数据，计算2014年9月申购赎回的平均值作为基准
    print("\n1. 读取历史数据，计算基准平均值...")
    
    # 读取用户平衡表数据
    df = pd.read_csv('../data/user_balance_table.csv')
    df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
    
    # 筛选2014年3-8月的数据计算基准平均值
    baseline_data = df[
        (df['report_date'] >= '2014-03-01') & 
        (df['report_date'] <= '2014-08-31')
    ].copy()
    
    # 按日期聚合
    daily_agg = baseline_data.groupby('report_date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    # 计算平均值（单位：分）
    avg_purchase = daily_agg['total_purchase_amt'].mean()
    avg_redeem = daily_agg['total_redeem_amt'].mean()
    
    print(f"历史数据期间: 2014-03-01 到 2014-08-31")
    print(f"申购平均值: {avg_purchase:,.0f} 分 ({avg_purchase/100000000:.1f}亿元)")
    print(f"赎回平均值: {avg_redeem:,.0f} 分 ({avg_redeem/100000000:.1f}亿元)")
    
    return avg_purchase, avg_redeem

def load_predictions():
    """加载预测结果"""
    print("\n2. 加载预测结果...")
    
    # 我们的预测结果（v3模型）
    our_prediction = pd.read_csv('../data/arima_prediction_september.csv')
    our_prediction['report_date'] = pd.to_datetime(our_prediction['report_date'], format='%Y%m%d')
    
    # 基准预测结果（可能是竞赛基准）
    baseline_prediction = pd.read_csv('../data/tc_comp_predict_table.csv', 
                                     names=['report_date', 'purchase', 'redeem'])
    baseline_prediction['report_date'] = pd.to_datetime(baseline_prediction['report_date'], format='%Y%m%d')
    
    print(f"我们的预测: {len(our_prediction)} 天")
    print(f"基准预测: {len(baseline_prediction)} 天")
    
    return our_prediction, baseline_prediction

def calculate_scores(prediction_df, avg_purchase, avg_redeem, model_name):
    """计算预测得分"""
    print(f"\n3. 计算 {model_name} 的预测得分...")
    
    scores = []
    
    for _, row in prediction_df.iterrows():
        # 计算误差比率
        purchase_error = abs(row['purchase'] - avg_purchase) / avg_purchase
        redeem_error = abs(row['redeem'] - avg_redeem) / avg_redeem
        
        # 计算得分
        purchase_score = calculate_score_function(purchase_error)
        redeem_score = calculate_score_function(redeem_error)
        
        # 计算加权总分（申购45% + 赎回55%）
        total_score = purchase_score * 0.45 + redeem_score * 0.55
        
        scores.append({
            'report_date': row['report_date'],
            'purchase_actual': row['purchase'],
            'redeem_actual': row['redeem'],
            'purchase_error': purchase_error,
            'redeem_error': redeem_error,
            'purchase_score': purchase_score,
            'redeem_score': redeem_score,
            'total_score': total_score
        })
    
    score_df = pd.DataFrame(scores)
    
    # 打印统计信息
    print(f"\n{model_name} 评分统计:")
    print(f"- 平均申购得分: {score_df['purchase_score'].mean():.2f}")
    print(f"- 平均赎回得分: {score_df['redeem_score'].mean():.2f}")
    print(f"- 平均总得分: {score_df['total_score'].mean():.2f}")
    print(f"- 最高得分: {score_df['total_score'].max():.2f}")
    print(f"- 最低得分: {score_df['total_score'].min():.2f}")
    print(f"- 得分<100分的天数: {(score_df['total_score'] < 100).sum()}")
    
    return score_df

def analyze_low_scores(score_df, threshold=100, model_name=""):
    """分析低分原因"""
    print(f"\n4. {model_name} 低分分析 (得分 < {threshold}):")
    
    low_score_days = score_df[score_df['total_score'] < threshold]
    
    if len(low_score_days) == 0:
        print("✅ 所有预测得分都很高！")
        return
    
    print(f"共有 {len(low_score_days)} 天得分低于 {threshold} 分:")
    print("\n低分原因分析:")
    
    for _, row in low_score_days.iterrows():
        date_str = row['report_date'].strftime('%Y-%m-%d')
        print(f"\n{date_str}:")
        print(f"  - 总得分: {row['total_score']:.2f}")
        print(f"  - 申购误差: {row['purchase_error']:.3f} (得分: {row['purchase_score']:.2f})")
        print(f"  - 赎回误差: {row['redeem_error']:.3f} (得分: {row['redeem_score']:.2f})")
        
        if row['purchase_error'] > 0.3:
            print(f"  ⚠️ 申购预测误差过大 (>{0.3})")
        if row['redeem_error'] > 0.3:
            print(f"  ⚠️ 赎回预测误差过大 (>{0.3})")
        
        # 分析可能的原因
        if row['purchase_error'] > row['redeem_error']:
            print(f"  📈 申购预测是主要问题")
        else:
            print(f"  📉 赎回预测是主要问题")

def visualize_scores(our_scores, baseline_scores):
    """可视化得分对比"""
    print("\n5. 生成得分对比图表...")
    
    plt.figure(figsize=(15, 10))
    
    # 子图1: 每日得分对比
    plt.subplot(2, 2, 1)
    days = range(1, 31)
    plt.plot(days, our_scores['total_score'], 'b-o', label='我们的预测 (v3模型)', linewidth=2)
    plt.plot(days, baseline_scores['total_score'], 'r-s', label='基准预测', linewidth=2)
    plt.axhline(y=100, color='g', linestyle='--', alpha=0.7, label='100分基准线')
    plt.xlabel('9月日期')
    plt.ylabel('总得分')
    plt.title('每日预测得分对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 申购得分对比
    plt.subplot(2, 2, 2)
    plt.plot(days, our_scores['purchase_score'], 'b-o', label='申购-我们的预测', linewidth=2)
    plt.plot(days, baseline_scores['purchase_score'], 'r-s', label='申购-基准预测', linewidth=2)
    plt.xlabel('9月日期')
    plt.ylabel('申购得分')
    plt.title('申购预测得分对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图3: 赎回得分对比
    plt.subplot(2, 2, 3)
    plt.plot(days, our_scores['redeem_score'], 'b-o', label='赎回-我们的预测', linewidth=2)
    plt.plot(days, baseline_scores['redeem_score'], 'r-s', label='赎回-基准预测', linewidth=2)
    plt.xlabel('9月日期')
    plt.ylabel('赎回得分')
    plt.title('赎回预测得分对比')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图4: 误差分布
    plt.subplot(2, 2, 4)
    plt.hist(our_scores['total_score'], bins=15, alpha=0.7, label='我们的预测', color='blue')
    plt.hist(baseline_scores['total_score'], bins=15, alpha=0.7, label='基准预测', color='red')
    plt.axvline(x=100, color='g', linestyle='--', alpha=0.7, label='100分基准线')
    plt.xlabel('总得分')
    plt.ylabel('天数')
    plt.title('得分分布对比')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig('../img/scoring_comparison.png', dpi=300, bbox_inches='tight')
    print("得分对比图表已保存到: ../img/scoring_comparison.png")
    plt.show()

def main():
    """主函数"""
    # 1. 加载基准数据
    avg_purchase, avg_redeem = load_and_process_data()
    
    # 2. 加载预测结果
    our_prediction, baseline_prediction = load_predictions()
    
    # 3. 计算得分
    our_scores = calculate_scores(our_prediction, avg_purchase, avg_redeem, "我们的预测 (v3模型)")
    baseline_scores = calculate_scores(baseline_prediction, avg_purchase, avg_redeem, "基准预测")
    
    # 4. 分析低分原因
    analyze_low_scores(our_scores, 100, "我们的预测 (v3模型)")
    analyze_low_scores(baseline_scores, 100, "基准预测")
    
    # 5. 对比分析
    print(f"\n6. 综合对比分析:")
    print(f"我们的预测平均得分: {our_scores['total_score'].mean():.2f}")
    print(f"基准预测平均得分: {baseline_scores['total_score'].mean():.2f}")
    
    if our_scores['total_score'].mean() > baseline_scores['total_score'].mean():
        print("✅ 我们的预测表现更好！")
    else:
        print("❌ 基准预测表现更好")
    
    # 6. 可视化
    visualize_scores(our_scores, baseline_scores)
    
    # 7. 保存详细结果
    our_scores.to_csv('../data/our_prediction_scores.csv', index=False)
    baseline_scores.to_csv('../data/baseline_prediction_scores.csv', index=False)
    
    print(f"\n详细评分结果已保存:")
    print(f"- 我们的预测得分: ../data/our_prediction_scores.csv")
    print(f"- 基准预测得分: ../data/baseline_prediction_scores.csv")
    
    print("\n🎯 评分分析完成！")

if __name__ == "__main__":
    main()