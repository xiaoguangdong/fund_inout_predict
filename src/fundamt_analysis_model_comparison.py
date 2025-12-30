#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
模型预测对比分析：v2 vs v4
分析两个模型的预测差异及其原因
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

def load_predictions():
    """加载两个模型的预测结果"""
    print("📊 加载模型预测结果...")
    
    # 加载v2模型结果
    v2_df = pd.read_csv('../data/fundamt_predict_model_v2.csv', header=None, 
                       names=['date', 'purchase', 'redeem'])
    v2_df['report_date'] = pd.to_datetime(v2_df['date'], format='%Y%m%d')
    
    # 加载v4模型结果
    v4_df = pd.read_csv('../data/improved_prediction_v4.csv')
    v4_df['report_date'] = pd.to_datetime(v4_df['report_date'], format='%Y%m%d')
    
    # 加载历史数据作为参考
    hist_df = pd.read_csv('../data/user_balance_table.csv')
    hist_df['report_date'] = pd.to_datetime(hist_df['report_date'], format='%Y%m%d')
    
    # 筛选2014年8月作为基准
    august_data = hist_df[(hist_df['report_date'] >= '2014-08-01') & 
                          (hist_df['report_date'] <= '2014-08-31')].copy()
    august_daily = august_data.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    
    print(f"V2模型预测期间: {v2_df['report_date'].min()} 到 {v2_df['report_date'].max()}")
    print(f"V4模型预测期间: {v4_df['report_date'].min()} 到 {v4_df['report_date'].max()}")
    print(f"8月基准数据: {august_daily.index.min()} 到 {august_daily.index.max()}")
    
    return v2_df, v4_df, august_daily

def analyze_differences():
    """分析两个模型的差异"""
    print("\n🔍 模型差异分析...")
    
    v2_df, v4_df, august_data = load_predictions()
    
    # 确保日期对齐
    v2_df = v2_df.sort_values('report_date').reset_index(drop=True)
    v4_df = v4_df.sort_values('report_date').reset_index(drop=True)
    
    # 对齐数据（取前30天）
    min_days = min(len(v2_df), len(v4_df))
    v2_aligned = v2_df.head(min_days)
    v4_aligned = v4_df.head(min_days)
    
    # 计算差异
    v2_aligned['purchase_v4'] = v4_aligned['purchase'].values
    v2_aligned['redeem_v4'] = v4_aligned['redeem'].values
    
    v2_aligned['purchase_diff'] = v2_aligned['purchase'] - v2_aligned['purchase_v4']
    v2_aligned['redeem_diff'] = v2_aligned['redeem'] - v2_aligned['redeem_v4']
    v2_aligned['purchase_diff_pct'] = v2_aligned['purchase_diff'] / v2_aligned['purchase_v4'] * 100
    v2_aligned['redeem_diff_pct'] = v2_aligned['redeem_diff'] / v2_aligned['redeem_v4'] * 100
    
    # 计算基准统计（8月）
    august_purchase_mean = august_data['total_purchase_amt'].mean()
    august_redeem_mean = august_data['total_redeem_amt'].mean()
    
    print(f"\n📈 基准数据统计（2014年8月）:")
    print(f"日均申购: {august_purchase_mean:,.0f}")
    print(f"日均赎回: {august_redeem_mean:,.0f}")
    print(f"赎回/申购比: {august_redeem_mean/august_purchase_mean:.3f}")
    
    print(f"\n📊 V2模型预测统计:")
    print(f"日均申购: {v2_aligned['purchase'].mean():,.0f}")
    print(f"日均赎回: {v2_aligned['redeem'].mean():,.0f}")
    print(f"总申购: {v2_aligned['purchase'].sum():,.0f}")
    print(f"总赎回: {v2_aligned['redeem'].sum():,.0f}")
    print(f"净流入: {(v2_aligned['purchase'].sum() - v2_aligned['redeem'].sum()):,.0f}")
    
    print(f"\n📊 V4模型预测统计:")
    print(f"日均申购: {v4_aligned['purchase'].mean():,.0f}")
    print(f"日均赎回: {v4_aligned['redeem'].mean():,.0f}")
    print(f"总申购: {v4_aligned['purchase'].sum():,.0f}")
    print(f"总赎回: {v4_aligned['redeem'].sum():,.0f}")
    print(f"净流入: {(v4_aligned['purchase'].sum() - v4_aligned['redeem'].sum()):,.0f}")
    
    print(f"\n🔢 预测差异分析:")
    print(f"申购平均差异: {v2_aligned['purchase_diff'].mean():,.0f} ({v2_aligned['purchase_diff_pct'].mean():+.1f}%)")
    print(f"赎回平均差异: {v2_aligned['redeem_diff'].mean():,.0f} ({v2_aligned['redeem_diff_pct'].mean():+.1f}%)")
    print(f"申购最大差异: {v2_aligned['purchase_diff'].max():,.0f} ({v2_aligned['purchase_diff_pct'].max():+.1f}%)")
    print(f"赎回最大差异: {v2_aligned['redeem_diff'].max():,.0f} ({v2_aligned['redeem_diff_pct'].max():+.1f}%)")
    
    # 计算与基准的偏差
    v2_purchase_bias = (v2_aligned['purchase'].mean() - august_purchase_mean) / august_purchase_mean * 100
    v4_purchase_bias = (v4_aligned['purchase'].mean() - august_purchase_mean) / august_purchase_mean * 100
    
    v2_redeem_bias = (v2_aligned['redeem'].mean() - august_redeem_mean) / august_redeem_mean * 100
    v4_redeem_bias = (v4_aligned['redeem'].mean() - august_redeem_mean) / august_redeem_mean * 100
    
    print(f"\n📐 与8月基准的偏差:")
    print(f"V2模型申购偏差: {v2_purchase_bias:+.1f}%")
    print(f"V4模型申购偏差: {v4_purchase_bias:+.1f}%")
    print(f"V2模型赎回偏差: {v2_redeem_bias:+.1f}%")
    print(f"V4模型赎回偏差: {v4_redeem_bias:+.1f}%")
    
    return v2_aligned, v4_aligned, august_data

def create_comparison_visualization():
    """创建对比可视化"""
    print("\n🎨 创建模型对比可视化...")
    
    v2_data, v4_data, august_data = analyze_differences()
    
    # 创建图表
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    
    # 图1: 申购预测对比
    ax1.plot(v2_data['report_date'], v2_data['purchase'], 'b-o', 
             label='V2模型申购', linewidth=2, markersize=6)
    ax1.plot(v4_data['report_date'], v4_data['purchase'], 'r-s', 
             label='V4模型申购', linewidth=2, markersize=6)
    ax1.axhline(y=august_data['total_purchase_amt'].mean(), color='gray', 
                linestyle='--', alpha=0.7, label='8月基准')
    ax1.set_title('申购预测对比', fontsize=14, fontweight='bold')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('申购金额')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 图2: 赎回预测对比
    ax2.plot(v2_data['report_date'], v2_data['redeem'], 'b-o', 
             label='V2模型赎回', linewidth=2, markersize=6)
    ax2.plot(v4_data['report_date'], v4_data['redeem'], 'r-s', 
             label='V4模型赎回', linewidth=2, markersize=6)
    ax2.axhline(y=august_data['total_redeem_amt'].mean(), color='gray', 
                linestyle='--', alpha=0.7, label='8月基准')
    ax2.set_title('赎回预测对比', fontsize=14, fontweight='bold')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('赎回金额')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 图3: 预测差异
    ax3.plot(v2_data['report_date'], v2_data['purchase_diff'], 'g-o', 
             label='申购差异', linewidth=2, markersize=6)
    ax3.plot(v2_data['report_date'], v2_data['redeem_diff'], 'orange', 
             linestyle='-', marker='s', label='赎回差异', linewidth=2, markersize=6)
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax3.set_title('V2 - V4 预测差异', fontsize=14, fontweight='bold')
    ax3.set_xlabel('日期')
    ax3.set_ylabel('预测差异 (V2 - V4)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 图4: 净流入对比
    v2_net_flow = v2_data['purchase'] - v2_data['redeem']
    v4_net_flow = v4_data['purchase'] - v4_data['redeem']
    august_net_flow = august_data['total_purchase_amt'] - august_data['total_redeem_amt']
    
    ax4.plot(v2_data['report_date'], v2_net_flow, 'b-o', 
             label='V2净流入', linewidth=2, markersize=6)
    ax4.plot(v4_data['report_date'], v4_net_flow, 'r-s', 
             label='V4净流入', linewidth=2, markersize=6)
    ax4.axhline(y=august_net_flow.mean(), color='gray', 
                linestyle='--', alpha=0.7, label='8月基准')
    ax4.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax4.set_title('净流入预测对比', fontsize=14, fontweight='bold')
    ax4.set_xlabel('日期')
    ax4.set_ylabel('净流入')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.savefig('../img/model_comparison_v2_vs_v4.png', dpi=300, bbox_inches='tight')
    print("✅ 对比图表已保存到: ../img/model_comparison_v2_vs_v4.png")
    
    return fig

def analyze_methodological_differences():
    """分析方法学差异"""
    print("\n🧮 方法学差异分析:")
    
    print("\n📋 V2模型特点:")
    print("- 基于8月数据作为基准月份")
    print("- 手动设计季节性和周效应因子")
    print("- 申购因子：月初+5%, 月中+0%, 月末-3%")
    print("- 赎回因子：月初+3%, 月中+0%, 月末-2%")
    print("- 周一申购+10%, 周五赎回+5%")
    print("- 严格业务逻辑：赎回 < 申购")
    print("- 预测均值更接近历史均值")
    
    print("\n📋 V4模型特点:")
    print("- 使用ARIMA(5,1,6)模型预测申购")
    print("- 使用ARIMA(6,1,6)模型预测赎回")
    print("- 基于184天完整时间序列")
    print("- 自动参数选择(AIC最小化)")
    print("- 赎回序列需要一阶差分才平稳")
    print("- 考虑了时间序列的复杂依赖关系")
    print("- 预测可能受到趋势外推影响")
    
    print("\n🔍 差异原因分析:")
    print("1. **数据使用范围不同**:")
    print("   - V2: 仅使用8月数据作为基准 (约31天)")
    print("   - V4: 使用3-8月完整184天数据")
    
    print("2. **预测方法不同**:")
    print("   - V2: 基于统计假设和业务规则的经验方法")
    print("   - V4: 基于时间序列分析的统计方法")
    
    print("3. **业务逻辑约束**:")
    print("   - V2: 强制赎回 < 申购 (业务规则)")
    print("   - V4: 无此约束，可能出现赎回 > 申购的情况")
    
    print("4. **趋势假设**:")
    print("   - V2: 假设9月保持8月的平均水平")
    print("   - V4: 可能捕捉到数据中的趋势并外推")
    
    print("5. **波动性处理**:")
    print("   - V2: 手动设定波动范围和因子")
    print("   - V4: 基于历史数据统计特性的自然波动")

def save_comparison_data():
    """保存对比数据"""
    print("\n💾 保存对比数据...")
    
    v2_data, v4_data, august_data = analyze_differences()
    
    # 保存详细对比数据
    comparison_df = v2_data[['report_date', 'purchase', 'redeem', 
                             'purchase_v4', 'redeem_v4', 
                             'purchase_diff', 'redeem_diff',
                             'purchase_diff_pct', 'redeem_diff_pct']].copy()
    
    comparison_df['v2_net_flow'] = comparison_df['purchase'] - comparison_df['redeem']
    comparison_df['v4_net_flow'] = comparison_df['purchase_v4'] - comparison_df['redeem_v4']
    comparison_df['net_flow_diff'] = comparison_df['v2_net_flow'] - comparison_df['v4_net_flow']
    
    comparison_df.to_csv('../data/model_comparison_v2_vs_v4.csv', index=False)
    print("✅ 详细对比数据已保存: ../data/model_comparison_v2_vs_v4.csv")
    
    # 保存汇总统计
    summary_stats = {
        'v2_stats': {
            'avg_purchase': v2_data['purchase'].mean(),
            'avg_redeem': v2_data['redeem'].mean(),
            'total_purchase': v2_data['purchase'].sum(),
            'total_redeem': v2_data['redeem'].sum(),
            'net_flow': (v2_data['purchase'] - v2_data['redeem']).sum()
        },
        'v4_stats': {
            'avg_purchase': v4_data['purchase'].mean(),
            'avg_redeem': v4_data['redeem'].mean(),
            'total_purchase': v4_data['purchase'].sum(),
            'total_redeem': v4_data['redeem'].sum(),
            'net_flow': (v4_data['purchase'] - v4_data['redeem']).sum()
        },
        'differences': {
            'purchase_avg_diff': v2_data['purchase_diff'].mean(),
            'redeem_avg_diff': v2_data['redeem_diff'].mean(),
            'purchase_max_diff': v2_data['purchase_diff'].max(),
            'redeem_max_diff': v2_data['redeem_diff'].max()
        }
    }
    
    import json
    with open('../data/model_comparison_summary.json', 'w') as f:
        json.dump(summary_stats, f, indent=2, default=str)
    
    print("✅ 汇总统计已保存: ../data/model_comparison_summary.json")
    
    return comparison_df

def main():
    """主函数"""
    print("🔍 基金预测模型V2 vs V4 详细对比分析")
    print("=" * 60)
    
    # 1. 加载和分析数据
    v2_data, v4_data, august_data = analyze_differences()
    
    # 2. 创建可视化
    create_comparison_visualization()
    
    # 3. 分析方法学差异
    analyze_methodological_differences()
    
    # 4. 保存对比数据
    comparison_df = save_comparison_data()
    
    print(f"\n🎯 对比分析完成！")
    print(f"生成文件:")
    print(f"  📊 对比图表: ../img/model_comparison_v2_vs_v4.png")
    print(f"  📋 详细数据: ../data/model_comparison_v2_vs_v4.csv")
    print(f"  📈 汇总统计: ../data/model_comparison_summary.json")

if __name__ == "__main__":
    main()