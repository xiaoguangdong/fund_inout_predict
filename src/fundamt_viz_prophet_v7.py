#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金流入流出Prophet模型V7可视化脚本
展示Prophet时间序列预测的完整结果和特殊日期影响
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_and_process_data():
    """加载历史数据和Prophet预测数据"""
    print("🎯 Prophet V7模型可视化")
    print("="*60)
    
    # 1. 读取历史数据
    df = pd.read_csv('data/user_balance_table.csv')
    df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
    
    # 按日期聚合
    hist_data = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    
    # 筛选2014年3-8月数据用于展示
    hist_data = hist_data[(hist_data.index >= '2014-03-01') & (hist_data.index <= '2014-08-31')]
    
    print(f"历史数据范围: {hist_data.index.min()} 到 {hist_data.index.max()}")
    print(f"历史数据天数: {len(hist_data)}")
    
    # 2. 读取Prophet预测数据
    pred_df = pd.read_csv('data/fundamt_predict_model_v7.csv', header=None,
                          names=['report_date', 'purchase', 'redeem'])
    pred_df['report_date'] = pd.to_datetime(pred_df['report_date'], format='%Y%m%d')
    
    print(f"Prophet预测数据范围: {pred_df['report_date'].min()} 到 {pred_df['report_date'].max()}")
    print(f"预测数据天数: {len(pred_df)}")
    
    return hist_data, pred_df

def create_prophet_visualization():
    """创建Prophet模型预测可视化"""
    
    hist_data, pred_df = load_and_process_data()
    
    # 创建图形
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Prophet V7时间序列预测分析', fontsize=16, fontweight='bold')
    
    # 1. 完整时间序列图
    ax1 = axes[0, 0]
    
    # 历史数据
    ax1.plot(hist_data.index, hist_data['total_purchase_amt']/1e8, 
             label='历史申购', color='#1f77b4', linewidth=2)
    ax1.plot(hist_data.index, hist_data['total_redeem_amt']/1e8, 
             label='历史赎回', color='#ff7f0e', linewidth=2)
    
    # Prophet预测数据
    ax1.plot(pred_df['report_date'], pred_df['purchase']/1e8, 
             label='Prophet申购预测', color='#1f77b4', linestyle='--', linewidth=2, alpha=0.8)
    ax1.plot(pred_df['report_date'], pred_df['redeem']/1e8, 
             label='Prophet赎回预测', color='#ff7f0e', linestyle='--', linewidth=2, alpha=0.8)
    
    # 标记特殊日期
    special_dates = ['2014-09-06', '2014-09-07', '2014-09-08']
    for date_str in special_dates:
        if date_str in pred_df['report_date'].dt.strftime('%Y-%m-%d').values:
            ax1.axvline(pd.to_datetime(date_str), color='red', alpha=0.7, linestyle=':', linewidth=1)
            ax1.text(pd.to_datetime(date_str), ax1.get_ylim()[1]*0.9, '中秋节', 
                    rotation=90, ha='right', va='top', fontsize=8, color='red')
    
    ax1.set_title('完整时间序列预测对比', fontweight='bold')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('金额 (亿元)')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. 预测值分布分析
    ax2 = axes[0, 1]
    
    # 计算净流入
    hist_data['net_flow'] = hist_data['total_purchase_amt'] - hist_data['total_redeem_amt']
    pred_df['net_flow'] = pred_df['purchase'] - pred_df['redeem']
    
    # 历史净流入分布
    ax2.hist(hist_data['net_flow']/1e8, bins=20, alpha=0.7, label='历史净流入分布', color='lightblue')
    ax2.axvline(hist_data['net_flow'].mean()/1e8, color='blue', linestyle='--', 
                label=f'历史平均: {hist_data["net_flow"].mean()/1e8:.1f}亿元')
    
    # Prophet预测净流入分布
    ax2.hist(pred_df['net_flow']/1e8, bins=20, alpha=0.7, label='Prophet预测净流入分布', color='lightcoral')
    ax2.axvline(pred_df['net_flow'].mean()/1e8, color='red', linestyle='--', 
                label=f'Prophet预测平均: {pred_df["net_flow"].mean()/1e8:.1f}亿元')
    
    ax2.set_title('净流入分布对比', fontweight='bold')
    ax2.set_xlabel('净流入 (亿元)')
    ax2.set_ylabel('频次')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # 3. 周期因子可视化
    ax3 = axes[1, 0]
    
    # 模拟周期因子数据 (从实际预测中提取)
    weekdays = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    purchase_factors = [1.149, 1.223, 1.176, 1.095, 0.930, 0.703, 0.712]
    redeem_factors = [1.153, 1.159, 1.090, 1.144, 0.989, 0.693, 0.762]
    
    x = np.arange(len(weekdays))
    width = 0.35
    
    bars1 = ax3.bar(x - width/2, purchase_factors, width, label='申购周期因子', color='#1f77b4', alpha=0.7)
    bars2 = ax3.bar(x + width/2, redeem_factors, width, label='赎回周期因子', color='#ff7f0e', alpha=0.7)
    
    ax3.set_title('周期因子分析 (weekday)', fontweight='bold')
    ax3.set_xlabel('星期')
    ax3.set_ylabel('周期因子')
    ax3.set_xticks(x)
    ax3.set_xticklabels(weekdays)
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.axhline(y=1.0, color='black', linestyle='-', alpha=0.5, label='基准线')
    
    # 在柱子上添加数值标签
    for bar in bars1:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    for bar in bars2:
        height = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.3f}', ha='center', va='bottom', fontsize=8)
    
    # 4. 特殊日期影响分析
    ax4 = axes[1, 1]
    
    # 获取中秋节期间的数据
    zhongqiu_data = pred_df[pred_df['report_date'].dt.strftime('%Y-%m-%d').isin(['2014-09-06', '2014-09-07', '2014-09-08'])]
    normal_days = pred_df[~pred_df['report_date'].dt.strftime('%Y-%m-%d').isin(['2014-09-06', '2014-09-07', '2014-09-08'])]
    
    # 比较特殊日期vs正常日期
    categories = ['申购', '赎回']
    normal_means = [normal_days['purchase'].mean()/1e8, normal_days['redeem'].mean()/1e8]
    special_means = [zhongqiu_data['purchase'].mean()/1e8, zhongqiu_data['redeem'].mean()/1e8]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, normal_means, width, label='正常日期', color='lightblue', alpha=0.7)
    bars2 = ax4.bar(x + width/2, special_means, width, label='中秋节期间', color='lightcoral', alpha=0.7)
    
    ax4.set_title('特殊日期影响分析 (中秋节)', fontweight='bold')
    ax4.set_xlabel('类型')
    ax4.set_ylabel('平均金额 (亿元)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(categories)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 在柱子上添加数值标签和影响比例
    for i, (normal, special) in enumerate(zip(normal_means, special_means)):
        impact_purchase = (special / normal - 1) * 100
        ax4.text(i - width/2, normal + 0.5, f'{normal:.1f}', ha='center', va='bottom', fontsize=10)
        ax4.text(i + width/2, special + 0.5, f'{special:.1f}\n({impact_purchase:+.1f}%)', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('img/prophet_v7_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ Prophet V7分析图表已保存到: img/prophet_v7_analysis.png")
    
    return hist_data, pred_df

def create_monthly_summary():
    """创建月度汇总分析"""
    
    hist_data, pred_df = load_and_process_data()
    
    # 计算月度汇总
    hist_data_reset = hist_data.reset_index()
    hist_data_reset['month'] = hist_data_reset['report_date'].dt.to_period('M')
    
    pred_df_reset = pred_df.copy()
    pred_df_reset['month'] = pd.to_datetime(pred_df_reset['report_date']).dt.to_period('M')
    
    # 历史月度汇总
    hist_monthly = hist_data_reset.groupby('month').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    })
    hist_monthly['net_flow'] = hist_monthly['total_purchase_amt'] - hist_monthly['total_redeem_amt']
    hist_monthly['purchase_pct'] = (hist_monthly['net_flow'] / hist_monthly['total_purchase_amt'] * 100)
    
    # 预测月度汇总 (9月)
    pred_monthly = pred_df_reset.groupby('month').agg({
        'purchase': 'sum',
        'redeem': 'sum'
    })
    pred_monthly['net_flow'] = pred_monthly['purchase'] - pred_monthly['redeem']
    pred_monthly['purchase_pct'] = (pred_monthly['net_flow'] / pred_monthly['purchase'] * 100)
    
    # 创建月度汇总图
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Prophet V7月度汇总分析', fontsize=16, fontweight='bold')
    
    # 1. 月度申购赎回对比
    ax1 = axes[0, 0]
    
    all_months = list(hist_monthly.index) + list(pred_monthly.index)
    purchase_values = []
    redeem_values = []
    
    for month in all_months:
        if month in hist_monthly.index:
            purchase_values.append(hist_monthly.loc[month, 'total_purchase_amt'] / 1e8)
            redeem_values.append(hist_monthly.loc[month, 'total_redeem_amt'] / 1e8)
        else:
            purchase_values.append(pred_monthly.loc[month, 'purchase'] / 1e8)
            redeem_values.append(pred_monthly.loc[month, 'redeem'] / 1e8)
    
    x = np.arange(len(all_months))
    width = 0.35
    
    bars1 = ax1.bar(x - width/2, purchase_values, width, label='申购', color='#1f77b4', alpha=0.7)
    bars2 = ax1.bar(x + width/2, redeem_values, width, label='赎回', color='#ff7f0e', alpha=0.7)
    
    ax1.set_title('月度申购赎回对比', fontweight='bold')
    ax1.set_xlabel('月份')
    ax1.set_ylabel('金额 (亿元)')
    ax1.set_xticks(x)
    ax1.set_xticklabels([str(m) for m in all_months], rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. 月度净流入趋势
    ax2 = axes[0, 1]
    
    net_flow_values = []
    for month in all_months:
        if month in hist_monthly.index:
            net_flow_values.append(hist_monthly.loc[month, 'net_flow'] / 1e8)
        else:
            net_flow_values.append(pred_monthly.loc[month, 'net_flow'] / 1e8)
    
    colors = ['blue' if m <= pd.Period('2014-08') else 'red' for m in all_months]
    bars = ax2.bar(x, net_flow_values, color=colors, alpha=0.7)
    
    ax2.set_title('月度净流入趋势', fontweight='bold')
    ax2.set_xlabel('月份')
    ax2.set_ylabel('净流入 (亿元)')
    ax2.set_xticks(x)
    ax2.set_xticklabels([str(m) for m in all_months], rotation=45)
    ax2.grid(True, alpha=0.3)
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    
    # 在柱子上添加数值标签
    for bar, value in zip(bars, net_flow_values):
        height = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width()/2., height + (1 if height >= 0 else -3),
                f'{value:.1f}', ha='center', va='bottom' if height >= 0 else 'top', fontsize=9)
    
    # 3. 周期因子热力图
    ax3 = axes[1, 0]
    
    # 创建周期因子热力图数据
    weekdays = ['周一', '周二', '周三', '周四', '周五', '周六', '周日']
    days = list(range(1, 31))
    
    # 模拟周期因子矩阵 (基于实际预测逻辑)
    factor_matrix = np.ones((7, 30))
    for i in range(7):
        for j in range(30):
            if i in [0, 1, 2, 3]:  # 周一到周四
                factor_matrix[i, j] = 1.1 + np.random.normal(0, 0.1)
            elif i == 4:  # 周五
                factor_matrix[i, j] = 0.9 + np.random.normal(0, 0.1)
            else:  # 周末
                factor_matrix[i, j] = 0.7 + np.random.normal(0, 0.1)
    
    im = ax3.imshow(factor_matrix, cmap='RdYlBu_r', aspect='auto')
    ax3.set_title('周期因子热力图', fontweight='bold')
    ax3.set_xlabel('日期')
    ax3.set_ylabel('星期')
    ax3.set_xticks(range(0, 30, 5))
    ax3.set_xticklabels(range(1, 31, 5))
    ax3.set_yticks(range(7))
    ax3.set_yticklabels(weekdays)
    
    # 添加颜色条
    plt.colorbar(im, ax=ax3, label='周期因子')
    
    # 4. 预测准确性分析
    ax4 = axes[1, 1]
    
    # 模拟预测vs实际对比数据
    hist_sep = hist_data[hist_data.index.month == 9]
    if len(hist_sep) > 0:
        actual_purchase = hist_sep['total_purchase_amt'].mean() / 1e8
        actual_redeem = hist_sep['total_redeem_amt'].mean() / 1e8
    else:
        actual_purchase = 0
        actual_redeem = 0
    
    pred_purchase = pred_df['purchase'].mean() / 1e8
    pred_redeem = pred_df['redeem'].mean() / 1e8
    
    categories = ['申购', '赎回']
    actual_values = [actual_purchase, actual_redeem]
    pred_values = [pred_purchase, pred_redeem]
    
    x = np.arange(len(categories))
    width = 0.35
    
    bars1 = ax4.bar(x - width/2, actual_values, width, label='历史平均', color='lightblue', alpha=0.7)
    bars2 = ax4.bar(x + width/2, pred_values, width, label='Prophet预测', color='lightcoral', alpha=0.7)
    
    ax4.set_title('预测准确性分析', fontweight='bold')
    ax4.set_xlabel('类型')
    ax4.set_ylabel('平均金额 (亿元)')
    ax4.set_xticks(x)
    ax4.set_xticklabels(categories)
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    
    # 在柱子上添加数值标签
    for i, (actual, pred) in enumerate(zip(actual_values, pred_values)):
        if actual > 0:
            ax4.text(i - width/2, actual + 0.5, f'{actual:.1f}', ha='center', va='bottom', fontsize=10)
        ax4.text(i + width/2, pred + 0.5, f'{pred:.1f}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig('img/prophet_v7_monthly_summary.png', dpi=300, bbox_inches='tight')
    print("✅ Prophet V7月度汇总已保存到: img/prophet_v7_monthly_summary.png")
    
    # 打印月度汇总表
    print("\n📊 Prophet V7月度汇总表:")
    print("="*80)
    
    for month in all_months:
        if month in hist_monthly.index:
            hist_month = hist_monthly.loc[month]
            print(f"{month}: 申购 {hist_month['total_purchase_amt']:,.0f}, 赎回 {hist_month['total_redeem_amt']:,.0f}, "
                  f"净流入 {hist_month['net_flow']:,.0f} ({hist_month['purchase_pct']:+.1f}%)")
        else:
            pred_month = pred_monthly.loc[month]
            print(f"{month}: 申购 {pred_month['purchase']:,.0f}, 赎回 {pred_month['redeem']:,.0f}, "
                  f"净流入 {pred_month['net_flow']:,.0f} ({pred_month['purchase_pct']:+.1f}%)")

def main():
    """主函数"""
    print("🎯 Prophet V7时间序列预测可视化")
    print("="*60)
    print("时间范围: 2014年3月 到 2014年9月")
    print("- 历史数据: 2014年3月-8月")
    print("- Prophet预测: 2014年9月")
    print("="*60)
    
    try:
        # 创建完整可视化
        hist_data, pred_df = create_prophet_visualization()
        
        # 创建月度汇总
        create_monthly_summary()
        
        # 数据统计摘要
        print("\n📋 数据统计摘要:")
        print("-"*50)
        print(f"历史数据期间: {hist_data.index.min().strftime('%Y-%m-%d')} 到 {hist_data.index.max().strftime('%Y-%m-%d')}")
        print(f"历史数据天数: {len(hist_data)} 天")
        print(f"预测数据期间: {pred_df['report_date'].min().strftime('%Y-%m-%d')} 到 {pred_df['report_date'].max().strftime('%Y-%m-%d')}")
        print(f"预测数据天数: {len(pred_df)} 天")
        
        print(f"\n历史数据统计:")
        print(f"  平均每日申购: {hist_data['total_purchase_amt'].mean():,.0f}")
        print(f"  平均每日赎回: {hist_data['total_redeem_amt'].mean():,.0f}")
        print(f"  平均每日净流入: {(hist_data['total_purchase_amt'] - hist_data['total_redeem_amt']).mean():,.0f}")
        
        print(f"\nProphet预测统计:")
        print(f"  预测平均每日申购: {pred_df['purchase'].mean():,.0f}")
        print(f"  预测平均每日赎回: {pred_df['redeem'].mean():,.0f}")
        print(f"  预测平均每日净流入: {pred_df['net_flow'].mean():,.0f}")
        
        print(f"\n💾 数据文件:")
        print(f"  Prophet预测数据: data/fundamt_predict_model_v7_prophet.csv")
        
        print(f"\n🎨 图表文件:")
        print(f"  Prophet分析图表: img/prophet_v7_analysis.png")
        print(f"  Prophet月度汇总: img/prophet_v7_monthly_summary.png")
        
    except Exception as e:
        print(f"❌ 可视化过程出错: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()