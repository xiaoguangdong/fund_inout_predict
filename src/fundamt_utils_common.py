#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
通用工具函数：评分和可视化
供所有模型版本使用
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

def calculate_score_function(error_ratio):
    """
    根据误差计算得分函数
    根据题目描述（problem_describe.md）：
    - 当误差=0时，得分为10分
    - 当误差>0.3时，得分为0分
    - 误差与得分之间的计算公式为单调递减的（线性递减）
    
    Args:
        error_ratio: 相对误差（0-1之间的值）
    
    Returns:
        float: 得分（0-10分）
    """
    if error_ratio <= 0:
        return 10.0
    elif error_ratio >= 0.3:
        return 0.0
    else:
        # 使用线性递减函数（这是最简单且单调的函数）
        return 10.0 * (1 - error_ratio / 0.3)

def calculate_model_score(predictions_df, daily_totals, version_name="Model"):
    """
    计算综合模型评分（按照problem_describe.md的评估指标）
    
    评分规则：
    1. 相对误差 = |预测值-实际值|/实际值
    2. 得分规则：误差=0时10分满分，误差>0.3时为0分，误差与得分单调递减关系
    3. 总分计算：总分 = 申购得分×45% + 赎回得分×55%
    
    Args:
        predictions_df: DataFrame with columns ['date', 'purchase', 'redeem']
        daily_totals: DataFrame with historical data (index=date, columns=['total_purchase_amt', 'total_redeem_amt'])
        version_name: 模型版本名称
    
    Returns:
        dict: 包含所有评分信息的字典
    """
    print(f"\n=== {version_name} 综合评分计算 ===")
    print("评分标准：按照problem_describe.md评估指标")
    print("  • 误差=0: 10分满分")
    print("  • 误差>0.3: 0分")
    print("  • 误差与得分单调递减关系")
    print("  • 总分 = 申购得分×45% + 赎回得分×55%")
    
    if predictions_df is None or len(predictions_df) == 0:
        print("⚠️ 没有预测结果可评分")
        return None
    
    # 1. 基础统计指标
    purchase_mean = predictions_df['purchase'].mean()
    redeem_mean = predictions_df['redeem'].mean()
    net_flow_mean = purchase_mean - redeem_mean
    
    # 2. 基准对比（使用训练数据的均值作为实际值的估计）
    baseline_purchase = daily_totals['total_purchase_amt'].mean()
    baseline_redeem = daily_totals['total_redeem_amt'].mean()
    baseline_net_flow = baseline_purchase - baseline_redeem
    
    # 3. 相对误差计算
    purchase_error = abs(purchase_mean - baseline_purchase) / baseline_purchase if baseline_purchase > 0 else 0
    redeem_error = abs(redeem_mean - baseline_redeem) / baseline_redeem if baseline_redeem > 0 else 0
    
    # 4. 使用标准评分函数计算得分
    purchase_score = calculate_score_function(purchase_error)
    redeem_score = calculate_score_function(redeem_error)
    
    # 5. 总分计算（申购45% + 赎回55%）
    total_score = purchase_score * 0.45 + redeem_score * 0.55
    
    # 6. 业务逻辑检查（作为额外信息，不影响总分）
    violations = (predictions_df['redeem'] >= predictions_df['purchase']).sum()
    
    # 7. 详细输出
    print("\n=== 详细评分报告 ===")
    print(f"基础统计:")
    print(f"  申购预测均值: {purchase_mean:,.0f}元")
    print(f"  赎回预测均值: {redeem_mean:,.0f}元")
    print(f"  净流入预测均值: {net_flow_mean:,.0f}元")
    print(f"  基准申购均值: {baseline_purchase:,.0f}元")
    print(f"  基准赎回均值: {baseline_redeem:,.0f}元")
    print()
    
    print(f"相对误差分析:")
    print(f"  申购相对误差: {purchase_error:.4f} ({purchase_error*100:.2f}%)")
    print(f"  赎回相对误差: {redeem_error:.4f} ({redeem_error*100:.2f}%)")
    print()
    
    print(f"分项评分:")
    print(f"  申购得分: {purchase_score:.2f}/10 (权重45%)")
    print(f"  赎回得分: {redeem_score:.2f}/10 (权重55%)")
    print()
    
    print(f"=== 最终评分 ===")
    print(f"综合得分: {total_score:.2f}/10")
    
    if total_score >= 8.0:
        grade = "优秀"
    elif total_score >= 6.0:
        grade = "良好"
    elif total_score >= 4.0:
        grade = "一般"
    else:
        grade = "较差"
    
    print(f"评级: {grade}")
    print(f"业务逻辑违规: {violations}天（仅供参考，不影响总分）")
    
    return {
        'total_score': total_score,
        'purchase_score': purchase_score,
        'redeem_score': redeem_score,
        'purchase_error': purchase_error,
        'redeem_error': redeem_error,
        'violations': violations,
        'grade': grade
    }

def create_prediction_visualization(predictions_df, daily_totals, version_name="Model", output_prefix="model"):
    """
    创建预测可视化图表（参考 fundamt_viz_complete_time_series.py）
    
    Args:
        predictions_df: DataFrame with columns ['date', 'purchase', 'redeem']
        daily_totals: DataFrame with historical data
        version_name: 模型版本名称
        output_prefix: 输出文件前缀（如 'v1', 'v2' 等）
    
    Returns:
        tuple: (combined_data, hist_data, pred_data)
    """
    print(f"\n🎨 创建 {version_name} 预测可视化...")
    
    # 准备历史数据（2014-03-01 到 2014-08-31）
    if isinstance(daily_totals.index, pd.DatetimeIndex):
        hist_data = daily_totals[(daily_totals.index >= '2014-03-01') & 
                                 (daily_totals.index <= '2014-08-31')].copy()
    else:
        # 如果索引不是日期，需要转换
        hist_data = daily_totals.copy()
        if 'report_date' in hist_data.columns:
            hist_data['report_date'] = pd.to_datetime(hist_data['report_date'], format='%Y%m%d')
            hist_data = hist_data.set_index('report_date')
            hist_data = hist_data[(hist_data.index >= '2014-03-01') & 
                                  (hist_data.index <= '2014-08-31')].copy()
    
    # 准备预测数据
    pred_data = predictions_df.copy()
    if 'date' in pred_data.columns:
        if pred_data['date'].dtype == 'int64':
            pred_data['report_date'] = pd.to_datetime(pred_data['date'].astype(str), format='%Y%m%d')
        else:
            pred_data['report_date'] = pd.to_datetime(pred_data['date'])
    else:
        pred_data['report_date'] = pd.to_datetime(pred_data['report_date'])
    
    # 重命名列以保持一致
    hist_df = pd.DataFrame({
        'report_date': hist_data.index,
        'purchase': hist_data['total_purchase_amt'].values,
        'redeem': hist_data['total_redeem_amt'].values
    })
    
    pred_df = pred_data[['report_date', 'purchase', 'redeem']].copy()
    
    # 合并数据
    combined_data = pd.concat([hist_df, pred_df], ignore_index=True)
    combined_data = combined_data.sort_values('report_date').reset_index(drop=True)
    
    # 分离历史数据和预测数据
    historical_end_date = datetime(2014, 8, 31)
    prediction_start_date = datetime(2014, 9, 1)
    
    hist_plot = combined_data[combined_data['report_date'] <= historical_end_date]
    pred_plot = combined_data[combined_data['report_date'] >= prediction_start_date]
    
    # 创建可视化
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))
    
    # 图1: 申购金额趋势
    ax1.plot(hist_plot['report_date'], hist_plot['purchase'], 
             'b-', linewidth=2, label='历史数据 (2014-03 到 2014-08)', alpha=0.8)
    ax1.plot(pred_plot['report_date'], pred_plot['purchase'], 
             'r--', linewidth=2, label='预测数据 (2014-09)', alpha=0.8)
    ax1.axvline(x=historical_end_date, color='gray', linestyle=':', alpha=0.7, label='历史/预测分界线')
    ax1.set_title(f'申购金额时间序列趋势 - {version_name}', fontsize=14, fontweight='bold')
    ax1.set_xlabel('日期')
    ax1.set_ylabel('申购金额')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 图2: 赎回金额趋势
    ax2.plot(hist_plot['report_date'], hist_plot['redeem'], 
             'g-', linewidth=2, label='历史数据 (2014-03 到 2014-08)', alpha=0.8)
    ax2.plot(pred_plot['report_date'], pred_plot['redeem'], 
             'orange', linestyle='--', linewidth=2, label='预测数据 (2014-09)', alpha=0.8)
    ax2.axvline(x=historical_end_date, color='gray', linestyle=':', alpha=0.7, label='历史/预测分界线')
    ax2.set_title(f'赎回金额时间序列趋势 - {version_name}', fontsize=14, fontweight='bold')
    ax2.set_xlabel('日期')
    ax2.set_ylabel('赎回金额')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.tick_params(axis='x', rotation=45)
    
    # 图3: 净流入趋势
    hist_net_flow = hist_plot['purchase'] - hist_plot['redeem']
    pred_net_flow = pred_plot['purchase'] - pred_plot['redeem']
    
    ax3.plot(hist_plot['report_date'], hist_net_flow, 
             'purple', linewidth=2, label='历史数据 (2014-03 到 2014-08)', alpha=0.8)
    ax3.plot(pred_plot['report_date'], pred_net_flow, 
             'brown', linestyle='--', linewidth=2, label='预测数据 (2014-09)', alpha=0.8)
    ax3.axvline(x=historical_end_date, color='gray', linestyle=':', alpha=0.7, label='历史/预测分界线')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax3.set_title(f'净流入时间序列趋势 - {version_name}', fontsize=14, fontweight='bold')
    ax3.set_xlabel('日期')
    ax3.set_ylabel('净流入 (申购 - 赎回)')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 图4: 综合对比
    ax4.plot(hist_plot['report_date'], hist_plot['purchase'], 
             'b-', linewidth=2, label='申购 (历史)', alpha=0.7)
    ax4.plot(hist_plot['report_date'], hist_plot['redeem'], 
             'g-', linewidth=2, label='赎回 (历史)', alpha=0.7)
    ax4.plot(pred_plot['report_date'], pred_plot['purchase'], 
             'b--', linewidth=2, label='申购 (预测)', alpha=0.7)
    ax4.plot(pred_plot['report_date'], pred_plot['redeem'], 
             'g--', linewidth=2, label='赎回 (预测)', alpha=0.7)
    ax4.axvline(x=historical_end_date, color='gray', linestyle=':', alpha=0.7, label='分界线')
    ax4.set_title(f'申购赎回金额综合对比 - {version_name}', fontsize=14, fontweight='bold')
    ax4.set_xlabel('日期')
    ax4.set_ylabel('金额')
    ax4.legend()
    ax4.grid(True, alpha=0.3)
    ax4.tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    # 统一文件命名风格：img/model_v{版本}_prediction.png
    output_file = f'img/model_{output_prefix}_prediction.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ 预测可视化已保存到: {output_file}")
    plt.close()
    
    return combined_data, hist_plot, pred_plot

def create_monthly_summary_visualization(predictions_df, daily_totals, version_name="Model", output_prefix="model"):
    """
    创建月度汇总可视化
    
    Args:
        predictions_df: DataFrame with columns ['date', 'purchase', 'redeem']
        daily_totals: DataFrame with historical data
        version_name: 模型版本名称
        output_prefix: 输出文件前缀
    """
    print(f"📈 创建 {version_name} 月度汇总分析...")
    
    # 准备历史数据
    if isinstance(daily_totals.index, pd.DatetimeIndex):
        hist_data = daily_totals[(daily_totals.index >= '2014-03-01') & 
                                 (daily_totals.index <= '2014-08-31')].copy()
    else:
        hist_data = daily_totals.copy()
        if 'report_date' in hist_data.columns:
            hist_data['report_date'] = pd.to_datetime(hist_data['report_date'], format='%Y%m%d')
            hist_data = hist_data.set_index('report_date')
            hist_data = hist_data[(hist_data.index >= '2014-03-01') & 
                                  (hist_data.index <= '2014-08-31')].copy()
    
    # 准备预测数据
    pred_data = predictions_df.copy()
    if 'date' in pred_data.columns:
        if pred_data['date'].dtype == 'int64':
            pred_data['report_date'] = pd.to_datetime(pred_data['date'].astype(str), format='%Y%m%d')
        else:
            pred_data['report_date'] = pd.to_datetime(pred_data['date'])
    else:
        pred_data['report_date'] = pd.to_datetime(pred_data['report_date'])
    
    # 合并数据
    hist_df = pd.DataFrame({
        'report_date': hist_data.index,
        'purchase': hist_data['total_purchase_amt'].values,
        'redeem': hist_data['total_redeem_amt'].values
    })
    pred_df = pred_data[['report_date', 'purchase', 'redeem']].copy()
    
    combined_data = pd.concat([hist_df, pred_df], ignore_index=True)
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
    
    ax1.set_title(f'月度申购赎回金额对比 - {version_name}', fontsize=14, fontweight='bold')
    ax1.set_xlabel('月份')
    ax1.set_ylabel('金额')
    ax1.set_xticks(x)
    ax1.set_xticklabels(months, rotation=45)
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 月度净流入
    colors = ['green' if x > 0 else 'red' for x in monthly_summary['net_flow']]
    bars = ax2.bar(months, monthly_summary['net_flow'], alpha=0.8, color=colors)
    ax2.set_title(f'月度净流入趋势 - {version_name}', fontsize=14, fontweight='bold')
    ax2.set_xlabel('月份')
    ax2.set_ylabel('净流入')
    ax2.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax2.tick_params(axis='x', rotation=45)
    ax2.grid(True, alpha=0.3)
    
    # 净流入率
    ax3.plot(months, monthly_summary['net_flow_rate'], 'o-', linewidth=2, markersize=8, color='purple')
    ax3.set_title(f'月度净流入率趋势 - {version_name}', fontsize=14, fontweight='bold')
    ax3.set_xlabel('月份')
    ax3.set_ylabel('净流入率 (%)')
    ax3.axhline(y=0, color='black', linestyle='-', alpha=0.5)
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3)
    
    # 申购赎回比例
    ax4.plot(months, monthly_summary['purchase'], 'b-o', linewidth=2, markersize=6, label='申购')
    ax4.plot(months, monthly_summary['redeem'], 'r-s', linewidth=2, markersize=6, label='赎回')
    ax4.set_title(f'月度申购赎回趋势对比 - {version_name}', fontsize=14, fontweight='bold')
    ax4.set_xlabel('月份')
    ax4.set_ylabel('金额')
    ax4.legend()
    ax4.tick_params(axis='x', rotation=45)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # 统一文件命名风格
    output_file = f'img/model_{output_prefix}_monthly_summary.png'
    plt.savefig(output_file, dpi=300, bbox_inches='tight')
    print(f"✅ 月度汇总分析已保存到: {output_file}")
    plt.close()
    
    return monthly_summary

