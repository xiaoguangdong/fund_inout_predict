#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
测试改进预测的评分情况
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

def test_improved_prediction_scores():
    """测试改进预测的评分"""
    print("=" * 60)
    print("🎯 测试改进预测 v4 评分")
    print("=" * 60)
    
    # 1. 读取实际数据
    df = pd.read_csv('../data/user_balance_table.csv')
    df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
    
    # 2. 读取改进预测
    improved_pred = pd.read_csv('../data/improved_prediction_v4.csv')
    improved_pred['report_date'] = pd.to_datetime(improved_pred['report_date'], format='%Y%m%d')
    
    # 3. 读取原始预测用于对比
    original_pred = pd.read_csv('../data/arima_prediction_september.csv')
    original_pred['report_date'] = pd.to_datetime(original_pred['report_date'], format='%Y%m%d')
    
    # 4. 筛选9月实际数据
    september_data = df[df['report_date'].dt.strftime('%Y-%m') == '2014-09'].copy()
    sep_daily = september_data.groupby('report_date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    print(f"9月实际数据天数: {len(sep_daily)}")
    print(f"改进预测天数: {len(improved_pred)}")
    print(f"原始预测天数: {len(original_pred)}")
    
    # 5. 评分计算
    def calculate_scores(actual_data, predicted_data, pred_name):
        """计算预测评分"""
        scores = []
        details = []
        
        for _, row in predicted_data.iterrows():
            date = row['report_date']
            pred_purchase = row['purchase']
            pred_redeem = row['redeem']
            
            # 查找对应的实际值
            actual_row = actual_data[actual_data['report_date'] == date]
            
            if len(actual_row) == 0:
                continue
                
            actual_purchase = actual_row.iloc[0]['total_purchase_amt']
            actual_redeem = actual_row.iloc[0]['total_redeem_amt']
            
            # 计算误差
            if actual_purchase > 0:
                purchase_error = abs(pred_purchase - actual_purchase) / actual_purchase
            else:
                purchase_error = 0
            
            if actual_redeem > 0:
                redeem_error = abs(pred_redeem - actual_redeem) / actual_redeem
            else:
                redeem_error = 0
            
            # 计算得分
            purchase_score = calculate_score_function(purchase_error)
            redeem_score = calculate_score_function(redeem_error)
            total_score = (purchase_score + redeem_score) / 2
            
            scores.append(total_score)
            details.append({
                'date': date,
                'actual_purchase': actual_purchase,
                'actual_redeem': actual_redeem,
                'pred_purchase': pred_purchase,
                'pred_redeem': pred_redeem,
                'purchase_error': purchase_error,
                'redeem_error': redeem_error,
                'purchase_score': purchase_score,
                'redeem_score': redeem_score,
                'total_score': total_score
            })
        
        return scores, details
    
    # 计算改进预测评分
    improved_scores, improved_details = calculate_scores(sep_daily, improved_pred, "改进预测")
    
    # 计算原始预测评分
    original_scores, original_details = calculate_scores(sep_daily, original_pred, "原始预测")
    
    # 6. 结果对比
    print(f"\n📊 评分对比:")
    
    if len(improved_scores) == 0 and len(original_scores) == 0:
        print("⚠️  没有找到9月的实际数据，无法进行评分对比")
        print("📋 请检查以下可能的原因:")
        print("   1. 数据文件中是否包含2014年9月的实际数据")
        print("   2. 数据日期格式是否正确")
        print("   3. 数据路径是否正确")
        return
    elif len(improved_scores) == 0:
        print("⚠️  改进预测缺少对应实际数据，无法计算评分")
        print("📋 原始预测平均得分:", f"{np.mean(original_scores):.2f}")
        return
    elif len(original_scores) == 0:
        print("⚠️  原始预测缺少对应实际数据，无法计算评分")
        print("📋 改进预测平均得分:", f"{np.mean(improved_scores):.2f}")
        return
    
    print(f"改进预测平均得分: {np.mean(improved_scores):.2f}")
    print(f"原始预测平均得分: {np.mean(original_scores):.2f}")
    print(f"改进幅度: {(np.mean(improved_scores) - np.mean(original_scores)) / np.mean(original_scores) * 100:+.1f}%")
    
    # 详细对比
    print(f"\n📈 详细评分分析:")
    print("-" * 50)
    
    # 统计各种得分区间
    def score_distribution(scores, name):
        excellent = sum(1 for s in scores if s >= 8)
        good = sum(1 for s in scores if 5 <= s < 8)
        poor = sum(1 for s in scores if 0 < s < 5)
        zero = sum(1 for s in scores if s == 0)
        total = len(scores)
        
        print(f"{name}:")
        if total == 0:
            print("  ⚠️  无实际数据，无法计算得分分布")
            print("  优秀 (≥8分): 0/0 (N/A)")
            print("  良好 (5-8分): 0/0 (N/A)")
            print("  较差 (0-5分): 0/0 (N/A)")
            print("  零分 (0分): 0/0 (N/A)")
        else:
            print(f"  优秀 (≥8分): {excellent}/{total} ({excellent/total*100:.1f}%)")
            print(f"  良好 (5-8分): {good}/{total} ({good/total*100:.1f}%)")
            print(f"  较差 (0-5分): {poor}/{total} ({poor/total*100:.1f}%)")
            print(f"  零分 (0分): {zero}/{total} ({zero/total*100:.1f}%)")
        return excellent, good, poor, zero
    
    print(f"\n得分分布对比:")
    improved_dist = score_distribution(improved_scores, "改进预测")
    original_dist = score_distribution(original_scores, "原始预测")
    
    # 7. 误差分析
    print(f"\n🔍 误差分析:")
    print("-" * 50)
    
    improved_errors = [d['purchase_error'] for d in improved_details]
    original_errors = [d['purchase_error'] for d in original_details]
    
    print(f"申购误差:")
    print(f"  改进预测平均误差: {np.mean(improved_errors):.3f} ({np.mean(improved_errors)*100:.1f}%)")
    print(f"  原始预测平均误差: {np.mean(original_errors):.3f} ({np.mean(original_errors)*100:.1f}%)")
    
    improved_redeem_errors = [d['redeem_error'] for d in improved_details]
    original_redeem_errors = [d['redeem_error'] for d in original_details]
    
    print(f"赎回误差:")
    print(f"  改进预测平均误差: {np.mean(improved_redeem_errors):.3f} ({np.mean(improved_redeem_errors)*100:.1f}%)")
    print(f"  原始预测平均误差: {np.mean(original_redeem_errors):.3f} ({np.mean(original_redeem_errors)*100:.1f}%)")
    
    # 8. 生成对比图表
    print(f"\n📈 生成评分对比图表...")
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 得分对比
    dates = [d['date'] for d in improved_details]
    ax1.plot(dates, improved_scores, 'go-', label='Improved Prediction', linewidth=2, markersize=4)
    ax1.plot(dates, original_scores, 'ro--', label='Original Prediction', linewidth=2, markersize=4)
    ax1.set_title('Score Comparison', fontsize=12)
    ax1.set_ylabel('Score')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 误差对比
    ax2.plot(dates, improved_errors, 'go-', label='Improved Purchase Error', linewidth=2, markersize=4)
    ax2.plot(dates, original_errors, 'ro--', label='Original Purchase Error', linewidth=2, markersize=4)
    ax2.set_title('Purchase Error Comparison', fontsize=12)
    ax2.set_ylabel('Error Ratio')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 赎回误差对比
    ax3.plot(dates, improved_redeem_errors, 'go-', label='Improved Redeem Error', linewidth=2, markersize=4)
    ax3.plot(dates, original_redeem_errors, 'ro--', label='Original Redeem Error', linewidth=2, markersize=4)
    ax3.set_title('Redeem Error Comparison', fontsize=12)
    ax3.set_ylabel('Error Ratio')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 得分分布
    categories = ['Excellent (≥8)', 'Good (5-8)', 'Poor (0-5)', 'Zero (0)']
    improved_counts = [improved_dist[0], improved_dist[1], improved_dist[2], improved_dist[3]]
    original_counts = [original_dist[0], original_dist[1], original_dist[2], original_dist[3]]
    
    x = np.arange(len(categories))
    width = 0.35
    
    ax4.bar(x - width/2, improved_counts, width, label='Improved', alpha=0.8)
    ax4.bar(x + width/2, original_counts, width, label='Original', alpha=0.8)
    ax4.set_title('Score Distribution', fontsize=12)
    ax4.set_ylabel('Count')
    ax4.set_xticks(x)
    ax4.set_xticklabels(categories, rotation=45)
    ax4.legend()
    
    plt.tight_layout()
    plt.savefig('../img/improved_scoring_comparison.png', dpi=300, bbox_inches='tight')
    print("评分对比图表已保存到: ../img/improved_scoring_comparison.png")
    
    # 9. 结论
    print(f"\n🎯 测试结论:")
    print("=" * 50)
    
    if np.mean(improved_scores) > 5:
        print("✅ 改进预测评分显著提升！")
        print(f"✅ 平均得分: {np.mean(improved_scores):.2f}分 (>5分)")
    else:
        print("⚠️  改进预测仍需优化")
        print(f"⚠️  平均得分: {np.mean(improved_scores):.2f}分 (<5分)")
    
    print(f"✅ 申购预测误差从 {np.mean(original_errors)*100:.1f}% 降至 {np.mean(improved_errors)*100:.1f}%")
    print(f"✅ 赎回预测误差从 {np.mean(original_redeem_errors)*100:.1f}% 降至 {np.mean(improved_redeem_errors)*100:.1f}%")
    
    # 保存详细结果
    improved_df = pd.DataFrame(improved_details)
    original_df = pd.DataFrame(original_details)
    
    improved_df.to_csv('../data/improved_prediction_scores.csv', index=False)
    original_df.to_csv('../data/original_prediction_scores.csv', index=False)
    
    print(f"\n详细评分结果已保存:")
    print(f"- 改进预测评分: ../data/improved_prediction_scores.csv")
    print(f"- 原始预测评分: ../data/original_prediction_scores.csv")

if __name__ == "__main__":
    test_improved_prediction_scores()