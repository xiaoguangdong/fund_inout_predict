#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
对比两个 Prophet 预测脚本的关键差异
找出为什么 v7 版本预测效果不如 predict_prophet.py 好
"""

import pandas as pd
import numpy as np

def analyze_data_range():
    """分析数据范围差异"""
    print("=" * 60)
    print("1. 数据范围差异分析")
    print("=" * 60)
    
    df = pd.read_csv('data/user_balance_table.csv')
    df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')
    
    daily_totals = df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    
    print(f"\n完整数据范围: {daily_totals.index.min()} 到 {daily_totals.index.max()}")
    print(f"总天数: {len(daily_totals)}")
    
    # predict_prophet.py 使用的数据范围
    df_train = df[(df['report_date'] >= '2014-03-01') & (df['report_date'] <= '2014-08-31')]
    daily_train = df_train.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    
    print(f"\npredict_prophet.py 使用范围: 2014-03-01 到 2014-08-31")
    print(f"训练数据天数: {len(daily_train)}")
    print(f"申购均值: {daily_train['total_purchase_amt'].mean():,.0f}")
    print(f"赎回均值: {daily_train['total_redeem_amt'].mean():,.0f}")
    
    # v7 使用的数据范围（全部数据）
    print(f"\nv7 使用范围: 全部数据 ({daily_totals.index.min()} 到 {daily_totals.index.max()})")
    print(f"训练数据天数: {len(daily_totals)}")
    print(f"申购均值: {daily_totals['total_purchase_amt'].mean():,.0f}")
    print(f"赎回均值: {daily_totals['total_redeem_amt'].mean():,.0f}")
    
    # 对比
    print(f"\n差异分析:")
    print(f"  数据量差异: {len(daily_totals) - len(daily_train)} 天")
    print(f"  申购均值差异: {abs(daily_totals['total_purchase_amt'].mean() - daily_train['total_purchase_amt'].mean()):,.0f}")
    print(f"  赎回均值差异: {abs(daily_totals['total_redeem_amt'].mean() - daily_train['total_redeem_amt'].mean()):,.0f}")

def analyze_holidays_difference():
    """分析节假日设置差异"""
    print("\n" + "=" * 60)
    print("2. 节假日设置差异分析")
    print("=" * 60)
    
    # predict_prophet.py 的节假日设置
    holidays_predict = pd.DataFrame({
        'holiday': ['qingming', 'qingming', 'qingming',
                    'labour', 'labour', 'labour',
                    'duanwu', 'duanwu', 'duanwu',
                    'zhongqiu', 'zhongqiu', 'zhongqiu'],
        'ds': pd.to_datetime([
            '2014-04-05', '2014-04-06', '2014-04-07',
            '2014-05-01', '2014-05-02', '2014-05-03',
            '2014-05-31', '2014-06-01', '2014-06-02',
            '2014-09-06', '2014-09-07', '2014-09-08'
        ]),
        'lower_window': 0,
        'upper_window': 0,
    })
    
    # v7 的节假日设置
    holidays_data = []
    # 清明节: 2014年4月5-7日
    for day in range(5, 8):
        holidays_data.append(['2014-04-{:02d}'.format(day), '清明节'])
    # 五一: 2014年5月1-3日
    for day in range(1, 4):
        holidays_data.append(['2014-05-{:02d}'.format(day), '五一节'])
    # 六一: 2014年5月31-6月2日
    holidays_data.append(['2014-05-31', '儿童节'])
    for day in range(1, 3):
        holidays_data.append(['2014-06-{:02d}'.format(day), '儿童节'])
    # 中秋节: 2014年9月6-8日
    for day in range(6, 9):
        holidays_data.append(['2014-09-{:02d}'.format(day), '中秋节'])
    # 国庆节: 2014年10月1-7日
    for day in range(1, 8):
        holidays_data.append(['2014-10-{:02d}'.format(day), '国庆节'])
    
    holidays_v7 = pd.DataFrame(holidays_data, columns=['ds', 'holiday'])
    holidays_v7['ds'] = pd.to_datetime(holidays_v7['ds'])
    
    print("\npredict_prophet.py 节假日设置:")
    print(f"  节假日数量: {len(holidays_predict)}")
    print(f"  是否有窗口设置: 是 (lower_window=0, upper_window=0)")
    print(f"  包含的节假日: 清明节(3天), 五一(3天), 端午(3天), 中秋(3天)")
    print(holidays_predict)
    
    print("\nv7 节假日设置:")
    print(f"  节假日数量: {len(holidays_v7)}")
    print(f"  是否有窗口设置: 否 (使用默认值)")
    print(f"  包含的节假日: 清明节(3天), 五一(3天), 儿童节(3天), 中秋(3天), 国庆(7天)")
    print(holidays_v7)
    
    print("\n关键差异:")
    print("  1. v7 包含了国庆节（预测期间外），predict_prophet.py 没有")
    print("  2. predict_prophet.py 明确设置了 lower_window=0, upper_window=0")
    print("     - 这意味着节假日效应只在当天生效，不会影响前后几天")
    print("  3. v7 没有设置窗口参数，Prophet 会使用默认值（可能有前后影响）")

def analyze_model_parameters():
    """分析模型参数差异"""
    print("\n" + "=" * 60)
    print("3. 模型参数差异分析")
    print("=" * 60)
    
    print("\npredict_prophet.py 模型参数:")
    print("  申购模型: Prophet(holidays=holidays, yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)")
    print("  赎回模型: Prophet(holidays=holidays, yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)")
    print("  两个模型参数: 完全相同")
    print("  seasonality_mode: 未设置（使用默认值 'additive'）")
    
    print("\nv7 模型参数:")
    print("  申购模型: Prophet(holidays=holidays_df, yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False, seasonality_mode='additive')")
    print("  赎回模型: Prophet(holidays=holidays_df, yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)")
    print("  关键差异: 申购模型显式设置了 seasonality_mode='additive'，赎回模型没有")
    print("  （赎回模型会使用默认的 'additive'，所以实际相同）")

def analyze_prediction_method():
    """分析预测方法差异"""
    print("\n" + "=" * 60)
    print("4. 预测方法差异分析")
    print("=" * 60)
    
    print("\npredict_prophet.py 预测方法:")
    print("  1. 使用 make_future_dataframe(periods=30) 创建包含历史+未来30天的数据框")
    print("  2. 然后过滤出 2014-03-01 到 2014-09-30 的数据")
    print("  3. 对完整数据框（包含历史）进行预测")
    print("  4. 最后只提取 2014-09-01 到 2014-09-30 的预测结果")
    print("  优势: 预测时会考虑历史数据的连续性，Prophet 可以更好地平滑过渡")
    
    print("\nv7 预测方法:")
    print("  1. 直接创建 2014-09-01 到 2014-09-30 的日期范围")
    print("  2. 只对未来的30天进行预测")
    print("  3. 没有包含历史数据")
    print("  劣势: 可能导致预测值与历史数据不够连续，过渡不够平滑")

def summarize_key_differences():
    """总结关键差异"""
    print("\n" + "=" * 60)
    print("5. 关键差异总结（可能影响预测效果的因素）")
    print("=" * 60)
    
    differences = [
        {
            'category': '训练数据范围',
            'predict_prophet': '只使用 2014-03-01 到 2014-08-31 的数据（184天）',
            'v7': '使用所有可用数据（可能包含更早的数据）',
            'impact': '⭐⭐⭐⭐⭐ 非常关键！训练数据范围直接影响模型学习到的模式',
            'reason': '使用全部数据可能包含不同时期的数据分布，影响模型对最近趋势的学习'
        },
        {
            'category': '节假日窗口设置',
            'predict_prophet': 'lower_window=0, upper_window=0（节假日只在当天生效）',
            'v7': '未设置（使用默认值，可能影响前后几天）',
            'impact': '⭐⭐⭐⭐ 重要！影响节假日效应的传播',
            'reason': '明确的窗口设置可以更精确地控制节假日效应的影响范围'
        },
        {
            'category': '预测方法',
            'predict_prophet': '使用 make_future_dataframe 包含历史数据一起预测',
            'v7': '直接创建未来日期范围，只预测未来',
            'impact': '⭐⭐⭐ 中等重要！影响预测的连续性',
            'reason': '包含历史数据可以让 Prophet 更好地平滑过渡，保持时间序列的连续性'
        },
        {
            'category': '节假日列表',
            'predict_prophet': '12个节假日（清明、五一、端午、中秋）',
            'v7': '19个节假日（包含国庆节，但国庆在预测期间外）',
            'impact': '⭐⭐ 次要影响',
            'reason': '国庆节不在预测期间内，影响较小，但可能影响模型训练'
        }
    ]
    
    for i, diff in enumerate(differences, 1):
        print(f"\n{i}. {diff['category']}:")
        print(f"   predict_prophet.py: {diff['predict_prophet']}")
        print(f"   v7: {diff['v7']}")
        print(f"   影响程度: {diff['impact']}")
        print(f"   原因: {diff['reason']}")

def recommendations():
    """给出改进建议"""
    print("\n" + "=" * 60)
    print("6. 改进建议")
    print("=" * 60)
    
    print("""
建议修改 v7 版本以匹配 predict_prophet.py 的成功做法：

1. 【最重要】限制训练数据范围
   - 只使用 2014-03-01 到 2014-08-31 的数据进行训练
   - 修改 load_and_preprocess_data() 方法，添加日期过滤

2. 添加节假日窗口设置
   - 在创建节假日 DataFrame 时添加 lower_window=0, upper_window=0
   - 确保节假日效应只在当天生效

3. 改进预测方法
   - 使用 make_future_dataframe(periods=30) 创建包含历史的未来数据框
   - 对完整数据框进行预测，然后提取 9 月份的预测结果
   - 这样可以保持时间序列的连续性

4. 清理节假日列表
   - 移除不在预测期间内的国庆节（10月1-7日）
   - 保持与 predict_prophet.py 相同的节假日列表
""")

if __name__ == "__main__":
    analyze_data_range()
    analyze_holidays_difference()
    analyze_model_parameters()
    analyze_prediction_method()
    summarize_key_differences()
    recommendations()

