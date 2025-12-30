#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
完整时间序列可视化：从2014-03到2014-09
包含历史数据（2014-03到2014-08）和预测数据（2014-09）
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_and_process_data():
    """加载和处理数据"""
    print("📊 加载历史数据...")
    
    # 1. 读取历史数据
    df = pd.read_csv('../data/user_balance_table.csv')
    df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
    
    # 2. 筛选2014年3月到8月的数据
    start_date = datetime(2014, 3, 1)
    end_date = datetime(2014, 8, 31)
    
    historical_data = df[(df['report_date'] >= start_date) & (df['report_date'] <= end_date)].copy()
    
    # 3. 按日期聚合
    daily_historical = historical_data.groupby('report_date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    print(f"历史数据范围: {daily_historical['report_date'].min()} 到 {daily_historical['report_date'].max()}")
    print(f"历史数据天数: {len(daily_historical)}")
    
    return daily_historical

def load_prediction_data():
    """加载预测数据"""
    print("🔮 加载预测数据...")
    
    # 读取改进的预测数据（无header文件）
    pred_df = pd.read_csv('../data/fundamt_predict_model_v2.csv', header=None, 
                         names=['report_date', 'purchase', 'redeem'])
    pred_df['report_date'] = pd.to_datetime(pred_df['report_date'], format='%Y%m%d')
    
    print(f"预测数据范围: {pred_df['report_date'].min()} 到 {pred_df['report_date'].max()}")
    print(f"预测数据天数: {len(pred_df)}")
    
    return pred_df

def create_complete_visualization():
    """创建完整的时间序列可视化"""
    print("🎨 创建完整时间序列可视化...")
    
    # 1. 加载数据
    historical_data = load_and_process_data()
    prediction_data = load_prediction_data()
    
    # 2. 合并数据
    # 历史数据重命名列以保持一致
    historical_data = historical_data.rename(columns={
        'total_purchase_amt': 'purchase',
        'total_redeem_amt': 'redeem'
    })
    
    # 预测数据使用现有列名
    prediction_data = prediction_data[['report_date', 'purchase', 'redeem']].copy()
    
    # 合并数据
    combined_data = pd.concat([historical_data, prediction_data], ignore_index=True)
    combined_data = combined_data.sort_values('report_date').reset_index(drop=True)
    
    print(f"合并后数据范围: {combined_data['report_date'].min()} 到 {combined_data['report_date'].max()}")
    print(f"合并后数据天数: {len(combined_data)}")
    
    # 3. 创建可视化
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    
    # 分离历史数据和预测数据用于不同的样式
    historical_end_date = datetime(2014, 8, 31)
    prediction_start_date = datetime(2014, 9, 1)
    
    hist_data = combined_data[combined_data['report_date'] <= historical_end_date]
    pred_data = combined_data[combined_data['report_date'] >= prediction_start_date]
    
    # 图1: 申购金额趋势
    ax1.plot(hist_data['report_date'], hist_data['purchase'], 
             'b-', linewidth=2, label='历史数据 (2014-03 到 2014-08)', alpha=0.8)
    ax1.plot(pred_data['report_date'], pred_data['purchase'], 
             'r--', linewidth=2, label='预测数据 (2014-09)', alpha=0.8)
    ax1.axvline(x=historical_end_date, color='gray', linestyle=':', alpha=0.7, label='历史/预测分界线')
    ax1.set_title('申购金额时间序列趋势 (2014-03 到 2014-09)', fontsize=14, fontweight='bold')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('申购金额')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 图2: 赎回金额趋势
    ax2.plot(hist_data['report_date'], hist_data['redeem'], 
             'g-', linewidth=2, label='历史数据 (2014-03 到 2014-08)', alpha=0.8)
    ax2.plot(pred_data['report_date'], pred_data['redeem'], 
             'orange', linestyle='--', linewidth=2, label='预测数据 (2014-09)', alpha=0.8)
    ax2.axvline(x=historical_end_date, color='gray', linestyle=':', alpha=0.7, label='历史/预测分界线')
    ax2.set_title('赎回金额时间序列趋势 (2014-03 到 2014-09)', fontsize=14, fontweight='bold')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('赎回金额')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 图3: 净流入趋势
    hist_net_flow = hist_data['purchase'] - hist_data['redeem']
    pred_net_flow = pred_data['purchase'] - pred_data['redeem']
    
    ax3.plot(hist_data['report_date'], hist_net_flow, 
             'purple', linewidth=2, label='历史数据 (2014-03 到 2014-08)', alpha=0.8)
    ax3.plot(pred_data['report_date'], pred_net_flow, 
             'brown', linestyle='--', linewidth=2, label='预测数据 (2014-09)', alpha=0.8)
    ax3.axvline(x=historical_end_date, color='gray', linestyle=':', alpha=0.7, label='历史/预测分界线')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax3.set_title('净流入时间序列趋势 (2014-03 到 2014-09)', fontsize=14, fontweight='bold')
    ax3.set_xlabel('日期')
    ax3.set_ylabel('净流入 (申购 - 赎回)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 图4: 综合对比
    ax4.plot(hist_data['report_date'], hist_data['purchase'], 
             'b-', linewidth=2, label='申购 (历史)', alpha=0.7)
    ax4.plot(hist_data['report_date'], hist_data['redeem'], 
             'g-', linewidth=2, label='赎回 (历史)', alpha=0.7)
    ax4.plot(pred_data['report_date'], pred_data['purchase'], 
             'b--', linewidth=2, label='申购 (预测)', alpha=0.7)
    ax4.plot(pred_data['report_date'], pred_data['redeem'], 
             'g--', linewidth=2, label='赎回 (预测)', alpha=0.7)
    ax4.axvline(x=historical_end_date, color='gray', linestyle=':', alpha=0.7, label='分界线')
    ax4.set_title('申购赎回金额综合对比 (2014-03 到 2014-09)', fontsize=14, fontweight='bold')
    ax4.set_xlabel('日期')
    ax4.set_ylabel('金额')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('../img/complete_time_series_2014_03_09.png', dpi=300, bbox_inches='tight')
    print("✅ 完整时间序列可视化已保存到: ../img/complete_time_series_2014_03_09.png")
    
    return combined_data, hist_data, pred_data

def create_monthly_summary():
    """创建月度汇总分析"""
    print("📈 创建月度汇总分析...")
    
    # 加载数据
    historical_data = load_and_process_data()
    prediction_data = load_prediction_data()
    
    # 合并数据
    historical_data = historical_data.rename(columns={
        'total_purchase_amt': 'purchase',
        'total_redeem_amt': 'redeem'
    })
    prediction_data = prediction_data[['report_date', 'purchase', 'redeem']].copy()
    
    combined_data = pd.concat([historical_data, prediction_data], ignore_index=True)
    combined_data = combined_data.sort_values('report_date').reset_index(drop=True)
    
    # 按月汇总
    combined_data['year_month'] = combined_data['report_date'].dt.to_period('M')
    monthly_summary = combined_data.groupby('year_month').agg({
        'purchase': 'sum',
        'redeem': 'sum'
    }).reset_index()
    
    monthly_summary['net_flow'] = monthly_summary['purchase'] - monthly_summary['redeem']
    monthly_summary['net_flow_rate'] = monthly_summary['net_flow'] / monthly_summary['purchase'] * 100
    
    # 创建月度汇总图表
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(16, 10))
    
    # 月度申购赎回对比
    months = [str(m) for m in monthly_summary['year_month']]
    x = np.arange(len(months))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, monthly_summary['purchase'], width, label='申购', alpha=0.8, color='blue')
    bars2 = ax1.bar(x + width/2, monthly_summary['redeem'], width, label='赎回', alpha=0.8, color='red')
    
    ax1.set_title('月度申购赎回金额对比', fontsize=14, fontweight='bold')
    ax1.set_xlabel('月份')
    ax1.set_ylabel('金额')
    ax1.set_xticks(x)
    ax1.set_xticklabels(months, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', va='bottom', fontsize=8)
    for bar in bars2:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', va='bottom', fontsize=8)
    
    # 月度净流入
    colors = ['green' if x > 0 else 'red' for x in monthly_summary['net_flow']]
    bars = ax2.bar(months, monthly_summary['net_flow'], alpha=0.8, color=colors)
    ax2.set_title('月度净流入趋势', fontsize=14, fontweight='bold')
    ax2.set_xlabel('月份')
    ax2.set_ylabel('净流入')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:,.0f}', ha='center', 
                va='bottom' if height > 0 else 'top', fontsize=8)
    
    # 净流入率
    ax3.plot(months, monthly_summary['net_flow_rate'], 'o-', linewidth=2, markersize=8, color='purple')
    ax3.set_title('月度净流入率趋势', fontsize=14, fontweight='bold')
    ax3.set_xlabel('月份')
    ax3.set_ylabel('净流入率 (%)')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # 添加数值标签
    for i, v in enumerate(monthly_summary['net_flow_rate']):
        ax3.text(i, v, f'{v:.1f}%', ha='center', va='bottom' if v > 0 else 'top', fontsize=8)
    
    # 申购赎回比例
    ax4.plot(months, monthly_summary['purchase'], 'b-o', linewidth=2, markersize=6, label='申购')
    ax4.plot(months, monthly_summary['redeem'], 'r-s', linewidth=2, markersize=6, label='赎回')
    ax4.set_title('月度申购赎回趋势对比', fontsize=14, fontweight='bold')
    ax4.set_xlabel('月份')
    ax4.set_ylabel('金额')
    ax4.legend()
    ax4.tick_params(axis='x', rotation=45)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('../img/monthly_summary_2014_03_09.png', dpi=300, bbox_inches='tight')
    print("✅ 月度汇总分析已保存到: ../img/monthly_summary_2014_03_09.png")
    
    # 打印月度汇总表
    print("\n📊 月度汇总表:")
    print("=" * 80)
    for _, row in monthly_summary.iterrows():
        month = row['year_month']
        purchase = row['purchase']
        redeem = row['redeem']
        net_flow = row['net_flow']
        net_rate = row['net_flow_rate']
        
        print(f"{month}: 申购 {purchase:,.0f}, 赎回 {redeem:,.0f}, 净流入 {net_flow:,.0f} ({net_rate:+.1f}%)")
    
    return monthly_summary

def main():
    """主函数"""
    print("🎯 基金流入流出完整时间序列可视化")
    print("=" * 60)
    print("时间范围: 2014年3月 到 2014年9月")
    print("- 历史数据: 2014年3月-8月")
    print("- 预测数据: 2014年9月")
    print("=" * 60)
    
    # 1. 创建完整时间序列可视化
    combined_data, hist_data, pred_data = create_complete_visualization()
    
    # 2. 创建月度汇总分析
    monthly_summary = create_monthly_summary()
    
    # 3. 数据统计摘要
    print(f"\n📋 数据统计摘要:")
    print("-" * 50)
    print(f"历史数据期间: {hist_data['report_date'].min().strftime('%Y-%m-%d')} 到 {hist_data['report_date'].max().strftime('%Y-%m-%d')}")
    print(f"历史数据天数: {len(hist_data)} 天")
    print(f"预测数据期间: {pred_data['report_date'].min().strftime('%Y-%m-%d')} 到 {pred_data['report_date'].max().strftime('%Y-%m-%d')}")
    print(f"预测数据天数: {len(pred_data)} 天")
    
    print(f"\n历史数据统计:")
    print(f"  平均每日申购: {hist_data['purchase'].mean():,.0f}")
    print(f"  平均每日赎回: {hist_data['redeem'].mean():,.0f}")
    print(f"  平均每日净流入: {(hist_data['purchase'] - hist_data['redeem']).mean():,.0f}")
    
    print(f"\n预测数据统计:")
    print(f"  预测平均每日申购: {pred_data['purchase'].mean():,.0f}")
    print(f"  预测平均每日赎回: {pred_data['redeem'].mean():,.0f}")
    print(f"  预测平均每日净流入: {(pred_data['purchase'] - pred_data['redeem']).mean():,.0f}")
    
    # 4. 保存完整数据
    combined_data.to_csv('../data/complete_time_series_2014_03_09.csv', index=False)
    monthly_summary.to_csv('../data/monthly_summary_2014_03_09.csv', index=False)
    
    print(f"\n💾 数据文件已保存:")
    print(f"  完整时间序列: ../data/complete_time_series_2014_03_09.csv")
    print(f"  月度汇总: ../data/monthly_summary_2014_03_09.csv")
    
    print(f"\n🎨 图表文件已保存:")
    print(f"  完整时间序列: ../img/complete_time_series_2014_03_09.png")
    print(f"  月度汇总分析: ../img/monthly_summary_2014_03_09.png")

if __name__ == "__main__":
    main()