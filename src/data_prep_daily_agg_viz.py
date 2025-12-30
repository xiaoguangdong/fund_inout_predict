#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
每日汇总可视化
按report_date汇总所有用户的total_purchase_amt和total_redeem_amt，并生成折线图
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

try:
    from statsmodels.tsa.stattools import adfuller
    HAS_STATSMODELS = True
except ImportError:
    HAS_STATSMODELS = False
    print("⚠️  Statsmodels库不可用，将跳过ADF平稳性检验")

def load_and_aggregate_daily_data():
    """加载数据并按日期汇总所有用户的申购赎回金额"""
    
    print("📊 加载用户余额数据...")
    
    # 读取数据
    df = pd.read_csv('data/user_balance_table.csv')
    
    print(f"✅ 数据加载完成，共{len(df)}条记录")
    print(f"📅 数据日期范围: {df['report_date'].min()} 到 {df['report_date'].max()}")
    print(f"👥 包含用户数: {df['user_id'].nunique()}个")
    
    # 按日期汇总所有用户的申购赎回金额
    daily_totals = df.groupby('report_date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    # 转换日期格式
    daily_totals['date'] = pd.to_datetime(daily_totals['report_date'].astype(str), format='%Y%m%d')
    daily_totals = daily_totals.set_index('date').sort_index()
    
    print(f"📈 汇总完成，共{len(daily_totals)}个交易日")
    
    return daily_totals

def create_daily_line_chart(daily_totals):
    """创建每日汇总折线图"""
    
    print("\n📊 创建折线图可视化...")
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 创建图表
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(16, 12))
    
    # 第一个子图：申购赎回金额趋势
    ax1.plot(daily_totals.index, daily_totals['total_purchase_amt']/1000000, 
             'b-', label='申购金额', linewidth=2, alpha=0.8)
    ax1.plot(daily_totals.index, daily_totals['total_redeem_amt']/1000000, 
             'r-', label='赎回金额', linewidth=2, alpha=0.8)
    
    ax1.set_title('每日申购赎回金额趋势', fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('金额（亿元）', fontsize=12)
    ax1.legend(fontsize=12)
    ax1.grid(True, alpha=0.3)
    
    # 设置x轴日期格式
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax1.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # 第二个子图：净值变化趋势（申购-赎回）
    net_flow = daily_totals['total_purchase_amt'] - daily_totals['total_redeem_amt']
    colors = ['green' if x >= 0 else 'red' for x in net_flow]
    
    ax2.plot(daily_totals.index, net_flow/1000000, 'purple', linewidth=2, label='净流入（申购-赎回）')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.fill_between(daily_totals.index, net_flow/1000000, 0, 
                     where=(net_flow >= 0), color='green', alpha=0.3, label='净流入')
    ax2.fill_between(daily_totals.index, net_flow/1000000, 0, 
                     where=(net_flow < 0), color='red', alpha=0.3, label='净流出')
    
    ax2.set_title('每日净流入趋势（申购-赎回）', fontsize=16, fontweight='bold', pad=20)
    ax2.set_xlabel('日期', fontsize=12)
    ax2.set_ylabel('金额（亿元）', fontsize=12)
    ax2.legend(fontsize=12)
    ax2.grid(True, alpha=0.3)
    
    # 设置x轴日期格式
    ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    ax2.xaxis.set_major_locator(mdates.DayLocator(interval=7))
    plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('img/daily_aggregation_chart.png', dpi=300, bbox_inches='tight')
    print("✅ 折线图已保存到: img/daily_aggregation_chart.png")
    
    # 显示图表
    plt.show()
    
    return fig

def print_statistics(daily_totals):
    """打印统计信息"""
    
    print("\n" + "="*60)
    print("📊 每日汇总统计信息")
    print("="*60)
    
    # 基本统计
    print(f"\n📅 统计期间: {daily_totals.index.min().strftime('%Y-%m-%d')} 到 {daily_totals.index.max().strftime('%Y-%m-%d')}")
    print(f"📈 总交易日数: {len(daily_totals)}天")
    
    # 申购统计
    purchase_stats = daily_totals['total_purchase_amt']
    print(f"\n💰 申购金额统计 (单位: 亿元):")
    print(f"  • 总金额: {purchase_stats.sum()/1000000:.2f}")
    print(f"  • 日均: {purchase_stats.mean()/1000000:.2f}")
    print(f"  • 最大值: {purchase_stats.max()/1000000:.2f} ({daily_totals.loc[purchase_stats.idxmax()].name.strftime('%Y-%m-%d')})")
    print(f"  • 最小值: {purchase_stats.min()/1000000:.2f} ({daily_totals.loc[purchase_stats.idxmin()].name.strftime('%Y-%m-%d')})")
    print(f"  • 标准差: {purchase_stats.std()/1000000:.2f}")
    
    # 赎回统计
    redeem_stats = daily_totals['total_redeem_amt']
    print(f"\n💰 赎回金额统计 (单位: 亿元):")
    print(f"  • 总金额: {redeem_stats.sum()/1000000:.2f}")
    print(f"  • 日均: {redeem_stats.mean()/1000000:.2f}")
    print(f"  • 最大值: {redeem_stats.max()/1000000:.2f} ({daily_totals.loc[redeem_stats.idxmax()].name.strftime('%Y-%m-%d')})")
    print(f"  • 最小值: {redeem_stats.min()/1000000:.2f} ({daily_totals.loc[redeem_stats.idxmin()].name.strftime('%Y-%m-%d')})")
    print(f"  • 标准差: {redeem_stats.std()/1000000:.2f}")
    
    # 净流入统计
    net_flow = daily_totals['total_purchase_amt'] - daily_totals['total_redeem_amt']
    print(f"\n💱 净流入统计 (单位: 亿元):")
    print(f"  • 总净流入: {net_flow.sum()/1000000:.2f}")
    print(f"  • 日均净流入: {net_flow.mean()/1000000:.2f}")
    print(f"  • 最大净流入: {net_flow.max()/1000000:.2f} ({daily_totals.loc[net_flow.idxmax()].name.strftime('%Y-%m-%d')})")
    print(f"  • 最大净流出: {net_flow.min()/1000000:.2f} ({daily_totals.loc[net_flow.idxmin()].name.strftime('%Y-%m-%d')})")
    
    # 业务逻辑验证
    positive_days = (net_flow > 0).sum()
    negative_days = (net_flow < 0).sum()
    zero_days = (net_flow == 0).sum()
    
    print(f"\n✅ 业务逻辑验证:")
    print(f"  • 净流入天数: {positive_days}天 ({positive_days/len(daily_totals)*100:.1f}%)")
    print(f"  • 净流出天数: {negative_days}天 ({negative_days/len(daily_totals)*100:.1f}%)")
    print(f"  • 持平天数: {zero_days}天 ({zero_days/len(daily_totals)*100:.1f}%)")
    
    # 月度趋势
    print(f"\n📅 月度趋势:")
    monthly_data = daily_totals.groupby(daily_totals.index.to_period('M')).agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    })
    
    for month, row in monthly_data.iterrows():
        net = row['total_purchase_amt'] - row['total_redeem_amt']
        print(f"  • {month}: 申购{row['total_purchase_amt']/1000000:.2f}亿, 赎回{row['total_redeem_amt']/1000000:.2f}亿, 净流入{net/1000000:.2f}亿")

def save_daily_summary(daily_totals):
    """保存每日汇总数据"""
    
    # 重置索引，将日期作为列
    summary_df = daily_totals.reset_index()
    summary_df['date'] = summary_df['date'].dt.strftime('%Y-%m-%d')
    summary_df['purchase_billion'] = summary_df['total_purchase_amt'] / 1000000
    summary_df['redeem_billion'] = summary_df['total_redeem_amt'] / 1000000
    summary_df['net_flow_billion'] = (summary_df['total_purchase_amt'] - summary_df['total_redeem_amt']) / 1000000
    
    # 选择需要的列
    final_df = summary_df[['date', 'purchase_billion', 'redeem_billion', 'net_flow_billion']]
    final_df.columns = ['日期', '申购金额(亿元)', '赎回金额(亿元)', '净流入(亿元)']
    
    # 保存到CSV
    final_df.to_csv('data/daily_summary.csv', index=False, encoding='utf-8-sig')
    print(f"✅ 每日汇总数据已保存到: data/daily_summary.csv")
    
    return final_df

def adfuller_stationarity_test(daily_totals):
    """对汇总数据进行ADF平稳性检验"""
    
    if not HAS_STATSMODELS:
        print("\n⚠️  跳过ADF平稳性检验 - statsmodels库不可用")
        return
    
    print("\n" + "="*60)
    print("📊 ADF平稳性检验分析")
    print("="*60)
    
    # 提取序列
    purchase_series = daily_totals['total_purchase_amt'].values
    redeem_series = daily_totals['total_redeem_amt'].values
    
    print(f"检验数据基本信息:")
    print(f"  • 数据长度: {len(purchase_series)}个交易日")
    print(f"  • 时间范围: {daily_totals.index.min().strftime('%Y-%m-%d')} 到 {daily_totals.index.max().strftime('%Y-%m-%d')}")
    
    # 检验申购序列
    print(f"\n{'='*50}")
    print("申购金额 ADF平稳性检验")
    print('='*50)
    
    adf_purchase = adfuller(purchase_series)
    print(f"ADF统计量: {adf_purchase[0]:.6f}")
    print(f"p值: {adf_purchase[1]:.6f}")
    print(f"临界值:")
    for key, value in adf_purchase[4].items():
        print(f"  {key}%: {value:.6f}")
    
    if adf_purchase[1] <= 0.05:
        print(f"结论: 申购金额序列是平稳序列 ✅")
        print("  原因: p值 ≤ 0.05，拒绝原假设（存在单位根）")
        purchase_stationary = True
    else:
        print(f"结论: 申购金额序列是非平稳序列 ❌")
        print("  原因: p值 > 0.05，不能拒绝原假设（存在单位根）")
        purchase_stationary = False
    
    # 检验赎回序列
    print(f"\n{'='*50}")
    print("赎回金额 ADF平稳性检验")
    print('='*50)
    
    adf_redeem = adfuller(redeem_series)
    print(f"ADF统计量: {adf_redeem[0]:.6f}")
    print(f"p值: {adf_redeem[1]:.6f}")
    print(f"临界值:")
    for key, value in adf_redeem[4].items():
        print(f"  {key}%: {value:.6f}")
    
    if adf_redeem[1] <= 0.05:
        print(f"结论: 赎回金额序列是平稳序列 ✅")
        print("  原因: p值 ≤ 0.05，拒绝原假设（存在单位根）")
        redeem_stationary = True
    else:
        print(f"结论: 赎回金额序列是非平稳序列 ❌")
        print("  原因: p值 > 0.05，不能拒绝原假设（存在单位根）")
        redeem_stationary = False
    
    # 净流入序列检验
    net_flow_series = (daily_totals['total_purchase_amt'] - daily_totals['total_redeem_amt']).values
    
    print(f"\n{'='*50}")
    print("净流入金额 ADF平稳性检验")
    print('='*50)
    
    adf_net = adfuller(net_flow_series)
    print(f"ADF统计量: {adf_net[0]:.6f}")
    print(f"p值: {adf_net[1]:.6f}")
    print(f"临界值:")
    for key, value in adf_net[4].items():
        print(f"  {key}%: {value:.6f}")
    
    if adf_net[1] <= 0.05:
        print(f"结论: 净流入金额序列是平稳序列 ✅")
        print("  原因: p值 ≤ 0.05，拒绝原假设（存在单位根）")
        net_stationary = True
    else:
        print(f"结论: 净流入金额序列是非平稳序列 ❌")
        print("  原因: p值 > 0.05，不能拒绝原假设（存在单位根）")
        net_stationary = False
    
    # 总结分析
    print(f"\n{'='*60}")
    print("平稳性检验总结")
    print('='*60)
    
    print("平稳性检验结果:")
    print(f"  • 申购金额序列: {'平稳' if purchase_stationary else '非平稳'}")
    print(f"  • 赎回金额序列: {'平稳' if redeem_stationary else '非平稳'}")
    print(f"  • 净流入金额序列: {'平稳' if net_stationary else '非平稳'}")
    
    print(f"\n对ARIMA模型的影响:")
    if not purchase_stationary or not redeem_stationary or not net_stationary:
        print("  • 发现非平稳序列，建议使用ARIMA模型进行差分")
        print("  • ARIMA(1,1,1)中的一阶差分可以处理非平稳性")
        print("  • 差分操作: Δy_t = y_t - y_{t-1}")
    else:
        print("  • 所有序列都是平稳的")
        print("  • 可以直接使用AR/MA模型，无需差分")
        print("  • ARIMA模型仍然适用，但d参数可能为0")
    
    print(f"\n建议:")
    if not purchase_stationary or not redeem_stationary:
        print("  • 对于非平稳序列，建议先进行一阶差分")
        print("  • 差分后重新检验平稳性")
        print("  • 如果差分后仍非平稳，可能需要二阶差分")
    else:
        print("  • 序列平稳性良好，可以直接建模")
        print("  • 建议使用AIC/BIC准则选择最优模型参数")

if __name__ == "__main__":
    print("🚀 开始创建每日汇总可视化...")
    
    # 加载和汇总数据
    daily_totals = load_and_aggregate_daily_data()
    
    # 创建折线图
    create_daily_line_chart(daily_totals)
    
    # 打印统计信息
    print_statistics(daily_totals)
    
    # 保存汇总数据
    summary_df = save_daily_summary(daily_totals)
    
    # ADF平稳性检验
    adfuller_stationarity_test(daily_totals)
    
    print("\n🎉 每日汇总可视化完成！")
    print("\n📁 输出文件:")
    print("  • 可视化图表: img/daily_aggregation_chart.png")
    print("  • 汇总数据: data/daily_summary.csv")