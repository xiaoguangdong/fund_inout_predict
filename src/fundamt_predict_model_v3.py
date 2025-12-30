#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金申购赎回预测模型 V3
按照用户指令重新编写的时间序列预测模型
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 尝试导入statsmodels，如果失败则跳过
try:
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.arima.model import ARIMA
    HAS_STATSMODELS = True
    print("Statsmodels库可用，将进行ARIMA建模和ADF检验")
except ImportError:
    HAS_STATSMODELS = False
    print("警告：statsmodels库不可用，将跳过ARIMA建模和ADF检验")

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def load_and_explore_data():
    """加载数据并进行初步探索"""
    print("=" * 60)
    print("任务1: 读取user_balance_table.csv中的前5行数据")
    print("=" * 60)
    
    # 读取数据文件
    import os
    data_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'user_balance_table.csv')
    df = pd.read_csv(data_path)
    
    print(f"数据集基本信息:")
    print(f"- 总行数: {len(df)}")
    print(f"- 总列数: {len(df.columns)}")
    print(f"- 数据列名: {list(df.columns)}")
    print()
    
    print("前5行数据:")
    print(df.head())
    print()
    
    print("前5人的数据统计:")
    first_5_users = df['user_id'].unique()[:5]
    for user_id in first_5_users:
        user_data = df[df['user_id'] == user_id]
        print(f"用户 {user_id}: {len(user_data)} 条记录")
        print(f"  - 日期范围: {user_data['report_date'].min()} 到 {user_data['report_date'].max()}")
        print(f"  - 总申购金额: {user_data['total_purchase_amt'].sum()}")
        print(f"  - 总赎回金额: {user_data['total_redeem_amt'].sum()}")
    print()
    
    return df

def convert_date_format(df):
    """转换report_date格式为日期格式"""
    print("=" * 60)
    print("任务4: 转换report_date格式为日期格式")
    print("=" * 60)
    
    # 将report_date从int格式转换为datetime格式
    df['date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
    
    print("日期格式转换完成")
    print(f"日期范围: {df['date'].min()} 到 {df['date'].max()}")
    print()
    
    return df

def analyze_first_5_users(df):
    """分析前5人的数据并创建折线图"""
    print("=" * 60)
    print("任务2: 统计前5人的total_purchase_amt, total_redeem_amt")
    print("=" * 60)
    
    # 获取前5个用户ID
    first_5_users = df['user_id'].unique()[:5]
    print(f"前5个用户ID: {first_5_users}")
    
    # 筛选前5人的数据
    first_5_data = df[df['user_id'].isin(first_5_users)].copy()
    
    # 按日期和用户聚合数据
    daily_summary = first_5_data.groupby(['date', 'user_id']).agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    # 按日期聚合前5人的总体数据
    overall_daily = daily_summary.groupby('date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    print(f"前5人每日聚合数据:")
    print(overall_daily.head(10))
    print()
    
    # 创建折线图
    plt.figure(figsize=(12, 8))
    
    plt.plot(overall_daily['date'], overall_daily['total_purchase_amt'], 
             marker='o', linewidth=2, label='申购金额', color='blue')
    plt.plot(overall_daily['date'], overall_daily['total_redeem_amt'], 
             marker='s', linewidth=2, label='赎回金额', color='red')
    
    plt.title('前5人每日申购赎回金额趋势 (2014年3月-8月)', fontsize=14, fontweight='bold')
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('金额', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('../img/first_5_users_trend.png', dpi=300, bbox_inches='tight')
    print("图表已保存到: ../img/first_5_users_trend.png")
    plt.show()
    
    return overall_daily

def analyze_all_users_trend(df):
    """任务3和任务5: 整体统计所有用户并筛选2014-03到2014-08数据"""
    print("=" * 60)
    print("任务3&5: 整体统计所有用户，筛选2014-03到2014-08数据")
    print("=" * 60)
    
    # 筛选2014-03到2014-08的数据
    start_date = '2014-03-01'
    end_date = '2014-08-31'
    
    filtered_df = df[(df['date'] >= start_date) & (df['date'] <= end_date)].copy()
    
    print(f"筛选后数据量: {len(filtered_df)} 条记录")
    print(f"日期范围: {start_date} 到 {end_date}")
    print(f"涉及用户数: {filtered_df['user_id'].nunique()}")
    print()
    
    # 按日期聚合所有用户的数据
    daily_aggregated = filtered_df.groupby('date').agg({
        'total_purchase_amt': 'sum',
        'total_redeem_amt': 'sum'
    }).reset_index()
    
    # 确保数据按日期排序
    daily_aggregated = daily_aggregated.sort_values('date')
    
    print("每日聚合数据统计:")
    print(f"- 数据点数量: {len(daily_aggregated)}")
    print(f"- 申购总额: {daily_aggregated['total_purchase_amt'].sum():,.0f}")
    print(f"- 赎回总额: {daily_aggregated['total_redeem_amt'].sum():,.0f}")
    print(f"- 平均每日申购: {daily_aggregated['total_purchase_amt'].mean():,.0f}")
    print(f"- 平均每日赎回: {daily_aggregated['total_redeem_amt'].mean():,.0f}")
    print()
    
    print("前10天的数据:")
    print(daily_aggregated.head(10))
    print()
    
    # 创建整体趋势图
    plt.figure(figsize=(14, 10))
    
    # 主图
    plt.subplot(2, 1, 1)
    plt.plot(daily_aggregated['date'], daily_aggregated['total_purchase_amt'], 
             marker='o', linewidth=2, label='申购金额', color='blue', markersize=4)
    plt.plot(daily_aggregated['date'], daily_aggregated['total_redeem_amt'], 
             marker='s', linewidth=2, label='赎回金额', color='red', markersize=4)
    
    plt.title('全体用户每日申购赎回金额趋势 (2014年3月-8月)', fontsize=14, fontweight='bold')
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('金额', fontsize=12)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(rotation=45)
    
    # 子图：比例图
    plt.subplot(2, 1, 2)
    daily_aggregated['net_flow'] = daily_aggregated['total_purchase_amt'] - daily_aggregated['total_redeem_amt']
    colors = ['green' if x >= 0 else 'red' for x in daily_aggregated['net_flow']]
    
    plt.bar(daily_aggregated['date'], daily_aggregated['net_flow'], 
            color=colors, alpha=0.7, width=1)
    plt.title('每日净流入 (申购-赎回)', fontsize=12, fontweight='bold')
    plt.xlabel('日期', fontsize=12)
    plt.ylabel('净流入', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
    plt.xticks(rotation=45)
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('../img/all_users_trend_march_august.png', dpi=300, bbox_inches='tight')
    print("图表已保存到: ../img/all_users_trend_march_august.png")
    plt.show()
    
    return daily_aggregated

def stationarity_test(daily_aggregated):
    """任务6和7: 对申购和赎回数据进行ADF平稳性检验"""
    print("=" * 60)
    print("任务6&7: 对申购和赎回数据进行ADF平稳性检验")
    print("=" * 60)
    
    if not HAS_STATSMODELS:
        print("跳过ADF检验 - statsmodels不可用")
        return None, None
    
    purchase_series = daily_aggregated['total_purchase_amt'].values
    redeem_series = daily_aggregated['total_redeem_amt'].values
    
    print("进行ADF平稳性检验...")
    print()
    
    # 申购数据ADF检验
    print("申购金额ADF检验结果:")
    adf_result_purchase = adfuller(purchase_series)
    print(f"ADF统计量: {adf_result_purchase[0]:.6f}")
    print(f"p值: {adf_result_purchase[1]:.6f}")
    print(f"临界值:")
    for key, value in adf_result_purchase[4].items():
        print(f"  {key}: {value:.6f}")
    
    if adf_result_purchase[1] <= 0.05:
        print("结论: 申购金额序列是平稳序列 ✅")
        purchase_stationary = True
    else:
        print("结论: 申购金额序列是非平稳序列 ❌")
        purchase_stationary = False
    print()
    
    # 赎回数据ADF检验
    print("赎回金额ADF检验结果:")
    adf_result_redeem = adfuller(redeem_series)
    print(f"ADF统计量: {adf_result_redeem[0]:.6f}")
    print(f"p值: {adf_result_redeem[1]:.6f}")
    print(f"临界值:")
    for key, value in adf_result_redeem[4].items():
        print(f"  {key}: {value:.6f}")
    
    if adf_result_redeem[1] <= 0.05:
        print("结论: 赎回金额序列是平稳序列 ✅")
        redeem_stationary = True
    else:
        print("结论: 赎回金额序列是非平稳序列 ❌")
        redeem_stationary = False
    print()
    
    return purchase_stationary, redeem_stationary

def arima_prediction(daily_aggregated, purchase_stationary, redeem_stationary):
    """任务8: 使用ARIMA对2014-09月进行申购和赎回金额预测"""
    print("=" * 60)
    print("任务8: 使用ARIMA对2014-09月进行申购和赎回金额预测")
    print("=" * 60)
    
    if not HAS_STATSMODELS:
        print("跳过ARIMA预测 - statsmodels不可用")
        return None
    
    purchase_series = daily_aggregated['total_purchase_amt'].values
    redeem_series = daily_aggregated['total_redeem_amt'].values
    
    # 生成2014-09月的日期范围
    forecast_dates = pd.date_range(start='2014-09-01', end='2014-09-30', freq='D')
    forecast_steps = len(forecast_dates)
    
    print(f"预测期间: {forecast_dates[0].strftime('%Y-%m-%d')} 到 {forecast_dates[-1].strftime('%Y-%m-%d')}")
    print(f"预测步数: {forecast_steps} 天")
    print()
    
    predictions = []
    
    # 申购金额预测 (平稳序列，直接ARIMA)
    print("申购金额ARIMA预测:")
    try:
        # 使用简单的ARIMA(1,1,1)模型
        purchase_model = ARIMA(purchase_series, order=(7, 1, 7))
        purchase_fit = purchase_model.fit()
        purchase_forecast = purchase_fit.forecast(steps=forecast_steps)
        purchase_forecast = np.maximum(purchase_forecast, 0)  # 确保非负
        
        print(f"模型AIC: {purchase_fit.aic:.2f}")
        print(f"模型BIC: {purchase_fit.bic:.2f}")
        print("预测完成 ✅")
    except Exception as e:
        print(f"申购预测失败: {e}")
        # 使用简单的移动平均作为备选
        purchase_forecast = np.full(forecast_steps, np.mean(purchase_series[-30:]))
        print("使用移动平均作为备选预测")
    print()
    
    # 赎回金额预测 (非平稳序列，需要差分)
    print("赎回金额ARIMA预测:")
    try:
        # 使用ARIMA(1,1,1)，包含一阶差分
        redeem_model = ARIMA(redeem_series, order=(7, 1, 7))
        redeem_fit = redeem_model.fit()
        redeem_forecast = redeem_fit.forecast(steps=forecast_steps)
        redeem_forecast = np.maximum(redeem_forecast, 0)  # 确保非负
        
        print(f"模型AIC: {redeem_fit.aic:.2f}")
        print(f"模型BIC: {redeem_fit.bic:.2f}")
        print("预测完成 ✅")
    except Exception as e:
        print(f"赎回预测失败: {e}")
        # 使用简单的移动平均作为备选
        redeem_forecast = np.full(forecast_steps, np.mean(redeem_series[-30:]))
        print("使用移动平均作为备选预测")
    print()
    
    # 创建预测结果DataFrame
    forecast_df = pd.DataFrame({
        'report_date': forecast_dates.strftime('%Y%m%d').astype(int),
        'purchase': purchase_forecast.round(0).astype(int),
        'redeem': redeem_forecast.round(0).astype(int)
    })
    
    print("2014年9月预测结果:")
    print(forecast_df)
    print()
    
    # 保存到CSV文件
    forecast_df.to_csv('../data/arima_prediction_september.csv', index=False)
    print("预测结果已保存到: ../data/arima_prediction_september.csv")
    
    # 统计预测结果
    total_purchase_pred = forecast_df['purchase'].sum()
    total_redeem_pred = forecast_df['redeem'].sum()
    
    print(f"2014年9月预测汇总:")
    print(f"- 总申购预测: {total_purchase_pred:,.0f}")
    print(f"- 总赎回预测: {total_redeem_pred:,.0f}")
    print(f"- 净流入预测: {total_purchase_pred - total_redeem_pred:,.0f}")
    
    return forecast_df

def visualize_prediction_with_history(daily_aggregated, forecast_df):
    """任务9-11: 综合可视化历史数据和预测数据，修正时间轴为2014-03到2014-09"""
    print("=" * 60)
    print("任务9-11: 综合可视化历史数据和ARIMA预测")
    print("=" * 60)
    
    # 创建完整的日期范围 (2014-03-01 到 2014-09-30)
    full_dates = pd.date_range(start='2014-03-01', end='2014-09-30', freq='D')
    
    # 准备历史数据
    history_data = daily_aggregated.copy()
    history_data = history_data.set_index('date')
    
    # 准备预测数据
    forecast_data = forecast_df.copy()
    forecast_data['date'] = pd.to_datetime(forecast_data['report_date'].astype(str), format='%Y%m%d')
    forecast_data = forecast_data.set_index('date')
    
    # 合并数据
    # 历史数据用原值，预测数据用预测值
    combined_data = pd.DataFrame(index=full_dates)
    
    # 添加历史数据
    for date in full_dates:
        if date in history_data.index:
            combined_data.loc[date, 'total_purchase_amt'] = history_data.loc[date, 'total_purchase_amt']
            combined_data.loc[date, 'total_redeem_amt'] = history_data.loc[date, 'total_redeem_amt']
            combined_data.loc[date, 'data_type'] = '历史数据'
        elif date in forecast_data.index:
            combined_data.loc[date, 'total_purchase_amt'] = forecast_data.loc[date, 'purchase']
            combined_data.loc[date, 'total_redeem_amt'] = forecast_data.loc[date, 'redeem']
            combined_data.loc[date, 'data_type'] = 'ARIMA预测'
    
    # 创建可视化
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 12))
    
    # 申购金额可视化
    purchase_history = combined_data[combined_data['data_type'] == '历史数据']['total_purchase_amt']
    purchase_forecast = combined_data[combined_data['data_type'] == 'ARIMA预测']['total_purchase_amt']
    
    ax1.plot(purchase_history.index, purchase_history.values, 'b-', linewidth=2, label='申购金额(历史)', alpha=0.8)
    ax1.plot(purchase_forecast.index, purchase_forecast.values, 'r--', linewidth=2, label='申购金额(ARIMA预测)')
    
    ax1.set_title('申购金额趋势：历史数据 vs ARIMA预测', fontsize=16, fontweight='bold')
    ax1.set_ylabel('申购金额', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # 格式化y轴为亿元
    ax1.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e8:.1f}亿'))
    
    # 赎回金额可视化
    redeem_history = combined_data[combined_data['data_type'] == '历史数据']['total_redeem_amt']
    redeem_forecast = combined_data[combined_data['data_type'] == 'ARIMA预测']['total_redeem_amt']
    
    ax2.plot(redeem_history.index, redeem_history.values, 'g-', linewidth=2, label='赎回金额(历史)', alpha=0.8)
    ax2.plot(redeem_forecast.index, redeem_forecast.values, 'orange', linestyle='--', linewidth=2, label='赎回金额(ARIMA预测)')
    
    ax2.set_title('赎回金额趋势：历史数据 vs ARIMA预测', fontsize=16, fontweight='bold')
    ax2.set_ylabel('赎回金额', fontsize=12)
    ax2.set_xlabel('日期', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    # 格式化y轴为亿元
    ax2.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'{x/1e8:.1f}亿'))
    
    # 设置x轴格式
    for ax in [ax1, ax2]:
        ax.tick_params(axis='x', rotation=45)
        # 每月显示一个标签
        ax.set_xlim(pd.Timestamp('2014-03-01'), pd.Timestamp('2014-09-30'))
    
    plt.tight_layout()
    
    # 保存图表
    output_path = '../img/historical_and_prediction_march_september.png'
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"综合可视化图表已保存到: {output_path}")
    
    # 显示统计信息
    print("\n数据统计信息:")
    print(f"历史数据期间: {purchase_history.index[0].strftime('%Y-%m-%d')} 到 {purchase_history.index[-1].strftime('%Y-%m-%d')}")
    print(f"预测数据期间: {purchase_forecast.index[0].strftime('%Y-%m-%d')} 到 {purchase_forecast.index[-1].strftime('%Y-%m-%d')}")
    
    print(f"\n历史数据统计:")
    print(f"- 申购总额: {purchase_history.sum():,.0f} ({purchase_history.sum()/1e8:.1f}亿元)")
    print(f"- 赎回总额: {redeem_history.sum():,.0f} ({redeem_history.sum()/1e8:.1f}亿元)")
    print(f"- 净流入: {(purchase_history.sum() - redeem_history.sum()):,.0f}")
    
    print(f"\n预测数据统计:")
    print(f"- 申购预测: {purchase_forecast.sum():,.0f} ({purchase_forecast.sum()/1e8:.1f}亿元)")
    print(f"- 赎回预测: {redeem_forecast.sum():,.0f} ({redeem_forecast.sum()/1e8:.1f}亿元)")
    print(f"- 净流入预测: {(purchase_forecast.sum() - redeem_forecast.sum()):,.0f}")
    
    return combined_data

if __name__ == "__main__":
    # 执行任务1
    print("开始执行任务...")
    df = load_and_explore_data()
    
    # 执行任务4: 转换日期格式
    df = convert_date_format(df)
    
    # 执行任务2: 分析前5人数据
    first_5_summary = analyze_first_5_users(df)
    
    # 执行任务3和任务5: 整体统计和筛选2014-03到2014-08数据
    daily_aggregated = analyze_all_users_trend(df)
    
    # 执行任务6和任务7: 平稳性检验
    purchase_stationary, redeem_stationary = stationarity_test(daily_aggregated)
    
    # 执行任务8: ARIMA预测
    forecast_df = arima_prediction(daily_aggregated, purchase_stationary, redeem_stationary)
    
    # 执行任务9-11: 综合可视化
    combined_data = visualize_prediction_with_history(daily_aggregated, forecast_df)
    
    print("任务1、2、3、4、5、6、7、8、9、10、11全部完成！")
    print("恭喜！基金申购赎回预测项目全部完成！")