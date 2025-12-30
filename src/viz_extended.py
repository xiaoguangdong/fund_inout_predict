#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金预测扩展可视化
包含历史数据（2014-03到2014-08）和预测数据（2014-09）
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

def load_and_process_data():
    """加载和处理数据"""
    
    # 读取历史数据
    df = pd.read_csv('../data/user_balance_table.csv')
    
    # 按日期汇总
    daily_totals = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    daily_totals.index = pd.to_datetime(daily_totals.index.astype(str), format='%Y%m%d')
    
    # 读取预测数据
    predictions = pd.read_csv('../data/improved_prediction_v4.csv')
    predictions['date'] = pd.to_datetime(predictions['report_date'].astype(str), format='%Y%m%d')
    
    # 筛选2014年3-8月历史数据
    historical_data = daily_totals[(daily_totals.index >= '2014-03-01') & (daily_totals.index <= '2014-08-31')]
    
    return historical_data, predictions

def create_extended_visualization():
    """创建扩展的可视化图表"""
    
    # 设置中文字体
    plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    
    # 加载数据
    historical_data, predictions = load_and_process_data()
    
    # 创建图表
    fig = plt.figure(figsize=(24, 18))
    
    # 1. 主要趋势图 - 2014年3月到9月
    ax1 = plt.subplot(3, 3, (1, 3))  # 跨3列
    
    # 绘制历史数据
    ax1.plot(historical_data.index, historical_data['total_purchase_amt']/1000000, 
             'b-', label='历史申购（2014-03到2014-08）', linewidth=2, alpha=0.8)
    ax1.plot(historical_data.index, historical_data['total_redeem_amt']/1000000, 
             'r-', label='历史赎回（2014-03到2014-08）', linewidth=2, alpha=0.8)
    
    # 绘制预测数据
    ax1.plot(predictions['date'], predictions['purchase']/1000000, 
             'g-^', label='预测申购（2014-09）', markersize=6, linewidth=3)
    ax1.plot(predictions['date'], predictions['redeem']/1000000, 
             'm-d', label='预测赎回（2014-09）', markersize=6, linewidth=3)
    
    # 添加分隔线
    ax1.axvline(x=pd.to_datetime('2014-08-31'), color='gray', linestyle='--', alpha=0.7, 
                label='历史数据结束', linewidth=2)
    ax1.axvline(x=pd.to_datetime('2014-09-01'), color='orange', linestyle='--', alpha=0.7, 
                label='预测开始', linewidth=2)
    
    ax1.set_title('基金申购赎回趋势分析（2014年3月-9月）', fontsize=16, fontweight='bold', pad=20)
    ax1.set_ylabel('金额（亿元）', fontsize=12)
    ax1.legend(loc='upper left', fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # 设置x轴日期格式
    ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax1.xaxis.set_major_locator(mdates.MonthLocator())
    plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
    
    # 2. 预测详细分析
    ax2 = plt.subplot(3, 3, 4)
    
    # 计算每日数据
    purchase_values = predictions['purchase']/1000000
    redeem_values = predictions['redeem']/1000000
    
    days = range(1, len(predictions) + 1)
    ax2.plot(days, purchase_values, 'g-^', label='预测申购', linewidth=2, markersize=4)
    ax2.plot(days, redeem_values, 'm-d', label='预测赎回', linewidth=2, markersize=4)
    ax2.set_title('9月预测详细走势', fontsize=14, fontweight='bold')
    ax2.set_xlabel('日期（9月）')
    ax2.set_ylabel('金额（亿元）')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(range(1, 31, 5))
    
    # 3. 业务逻辑验证
    ax3 = plt.subplot(3, 3, 5)
    
    valid_ratio = (predictions['purchase'] > predictions['redeem']).sum() / len(predictions) * 100
    invalid_ratio = 100 - valid_ratio
    
    colors = ['green' if valid_ratio > 90 else 'orange', 'red']
    bars = ax3.bar(['有效天数\n(赎回<申购)', '异常天数\n(赎回≥申购)'], 
                   [valid_ratio, invalid_ratio], color=colors, alpha=0.7)
    ax3.set_title('业务逻辑验证', fontsize=14, fontweight='bold')
    ax3.set_ylabel('比例 (%)')
    
    for i, (bar, val) in enumerate(zip(bars, [valid_ratio, invalid_ratio])):
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1, 
                f'{val:.1f}%', ha='center', fontweight='bold')
    
    # 4. 统计摘要
    ax4 = plt.subplot(3, 3, 6)
    ax4.axis('off')
    
    # 计算统计信息
    pred_avg_purchase = predictions['purchase'].mean() / 1000000
    pred_avg_redeem = predictions['redeem'].mean() / 1000000
    hist_avg_purchase = historical_data['total_purchase_amt'].mean() / 1000000
    hist_avg_redeem = historical_data['total_redeem_amt'].mean() / 1000000
    
    summary_text = f'''预测统计摘要
    
预测期间: 2014年9月1日-30日
历史基准: 2014年3-8月平均

预测平均值:
• 申购: {pred_avg_purchase:.2f}亿元
• 赎回: {pred_avg_redeem:.2f}亿元

历史平均值:
• 申购: {hist_avg_purchase:.2f}亿元  
• 赎回: {hist_avg_redeem:.2f}亿元

变化幅度:
• 申购: {((pred_avg_purchase-hist_avg_purchase)/hist_avg_purchase)*100:+.1f}%
• 赎回: {((pred_avg_redeem-hist_avg_redeem)/hist_avg_redeem)*100:+.1f}%
    '''
    
    ax4.text(0.1, 0.9, summary_text, transform=ax4.transAxes, fontsize=11,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.8))
    
    # 5. 评估标准说明
    ax5 = plt.subplot(3, 3, 7)
    ax5.axis('off')
    
    evaluation_text = '''评估标准说明
    
根据problem_describe.md评估指标:

1. 评分机制:
   • 申购预测得分与Purchase_i相关
   • 赎回预测得分与Redeem_i相关
   • 误差与得分单调递减关系

2. 得分规则:
   • 误差=0: 10分满分
   • 误差>0.3: 0分
   • 30%红线: 误差上限

3. 总分计算:
   总分 = 申购得分×45% + 赎回得分×55%

4. 相对误差:
   相对误差 = |预测值-实际值|/实际值
    '''
    
    ax5.text(0.1, 0.9, evaluation_text, transform=ax5.transAxes, fontsize=10,
             verticalalignment='top', fontfamily='monospace',
             bbox=dict(boxstyle="round,pad=0.3", facecolor="lightblue", alpha=0.8))
    
    # 6. 月度趋势对比
    ax6 = plt.subplot(3, 3, 8)
    
    # 按月统计历史数据
    historical_data['month'] = historical_data.index.month
    monthly_stats = historical_data.groupby('month')[['total_purchase_amt', 'total_redeem_amt']].mean()
    
    months = ['3月', '4月', '5月', '6月', '7月', '8月', '9月\n(预测)']
    purchase_monthly = [monthly_stats.loc[i, 'total_purchase_amt']/1000000 for i in range(3, 9)]
    purchase_monthly.append(pred_avg_purchase)
    
    redeem_monthly = [monthly_stats.loc[i, 'total_redeem_amt']/1000000 for i in range(3, 9)]
    redeem_monthly.append(pred_avg_redeem)
    
    x = np.arange(len(months))
    width = 0.35
    
    ax6.bar(x - width/2, purchase_monthly, width, label='申购', alpha=0.8, color='blue')
    ax6.bar(x + width/2, redeem_monthly, width, label='赎回', alpha=0.8, color='red')
    
    ax6.set_title('月度趋势对比', fontsize=14, fontweight='bold')
    ax6.set_ylabel('平均金额（亿元）')
    ax6.set_xticks(x)
    ax6.set_xticklabels(months, rotation=45)
    ax6.legend()
    ax6.grid(True, alpha=0.3, axis='y')
    
    # 7. 预测精度分析
    ax7 = plt.subplot(3, 3, 9)
    
    # 模拟评估精度（实际应用中需要真实数据）
    # 这里展示预测值的分布情况
    purchase_std = predictions['purchase'].std() / 1000000
    redeem_std = predictions['redeem'].std() / 1000000
    
    ax7.scatter(predictions['date'], predictions['purchase']/1000000, 
               c='green', alpha=0.6, label='申购预测点', s=30)
    ax7.scatter(predictions['date'], predictions['redeem']/1000000, 
               c='magenta', alpha=0.6, label='赎回预测点', s=30)
    
    # 添加均值线
    ax7.axhline(y=pred_avg_purchase, color='green', linestyle='--', alpha=0.7, 
                label=f'申购均值({pred_avg_purchase:.2f}亿)')
    ax7.axhline(y=pred_avg_redeem, color='magenta', linestyle='--', alpha=0.7, 
                label=f'赎回均值({pred_avg_redeem:.2f}亿)')
    
    ax7.set_title('预测值分布分析', fontsize=14, fontweight='bold')
    ax7.set_xlabel('日期（9月）')
    ax7.set_ylabel('金额（亿元）')
    ax7.legend(fontsize=9)
    ax7.grid(True, alpha=0.3)
    
    # 格式化x轴
    ax7.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d'))
    plt.setp(ax7.xaxis.get_majorticklabels(), rotation=45)
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig('../img/extended_prediction_analysis.png', dpi=300, bbox_inches='tight')
    print("✅ 扩展可视化图表已保存到: ../img/extended_prediction_analysis.png")
    
    # 显示图表
    plt.show()

def create_evaluation_summary():
    """创建评估总结报告"""
    
    historical_data, predictions = load_and_process_data()
    
    print("\n" + "="*60)
    print("📊 基金预测评估总结报告")
    print("="*60)
    
    # 数据基本信息
    print(f"\n📅 预测期间: 2014年9月1日 - 9月30日 (30天)")
    print(f"📈 历史基准: 2014年3月-8月 ({len(historical_data)}天)")
    
    # 预测统计
    pred_stats = {
        '申购均值': predictions['purchase'].mean() / 1000000,
        '申购最大值': predictions['purchase'].max() / 1000000,
        '申购最小值': predictions['purchase'].min() / 1000000,
        '赎回均值': predictions['redeem'].mean() / 1000000,
        '赎回最大值': predictions['redeem'].max() / 1000000,
        '赎回最小值': predictions['redeem'].min() / 1000000,
    }
    
    print(f"\n💰 预测金额统计 (单位: 亿元):")
    for key, value in pred_stats.items():
        print(f"  • {key}: {value:.2f}")
    
    # 业务逻辑验证
    valid_days = (predictions['purchase'] > predictions['redeem']).sum()
    invalid_days = len(predictions) - valid_days
    valid_ratio = valid_days / len(predictions) * 100
    
    print(f"\n✅ 业务逻辑验证:")
    print(f"  • 有效天数: {valid_days}天 ({valid_ratio:.1f}%)")
    print(f"  • 异常天数: {invalid_days}天 ({100-valid_ratio:.1f}%)")
    
    # 历史对比
    hist_purchase_avg = historical_data['total_purchase_amt'].mean() / 1000000
    hist_redeem_avg = historical_data['total_redeem_amt'].mean() / 1000000
    
    purchase_change = ((pred_stats['申购均值'] - hist_purchase_avg) / hist_purchase_avg) * 100
    redeem_change = ((pred_stats['赎回均值'] - hist_redeem_avg) / hist_redeem_avg) * 100
    
    print(f"\n📊 相对历史均值变化:")
    print(f"  • 申购: {purchase_change:+.1f}% ({hist_purchase_avg:.2f}亿 → {pred_stats['申购均值']:.2f}亿)")
    print(f"  • 赎回: {redeem_change:+.1f}% ({hist_redeem_avg:.2f}亿 → {pred_stats['赎回均值']:.2f}亿)")
    
    # 评估标准说明
    print(f"\n🎯 评估标准 (根据problem_describe.md):")
    print(f"  • 总分 = 申购得分×45% + 赎回得分×55%")
    print(f"  • 误差=0分: 10分, 误差>30%: 0分")
    print(f"  • 误差与得分呈单调递减关系")
    
    print(f"\n✅ 文件输出:")
    print(f"  • 预测数据: ../data/comp_predict_table.csv")
    print(f"  • 可视化图表: ../img/extended_prediction_analysis.png")
    
    print("="*60)

if __name__ == "__main__":
    print("🚀 开始创建基金预测扩展可视化...")
    
    # 创建可视化图表
    create_extended_visualization()
    
    # 生成评估总结
    create_evaluation_summary()
    
    print("\n🎉 扩展可视化完成！")