#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金申购赎回预测模型 V2
基于深度分析重构，解决业务逻辑错误
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 导入通用工具函数
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fundamt_utils_common import calculate_model_score, create_prediction_visualization, create_monthly_summary_visualization

class FundPredictorV2:
    def __init__(self):
        self.version = "2.0"
        self.model_name = "FundAmtPredictV2"
        
    def load_data(self):
        """加载和预处理数据"""
        print("=== 加载数据 ===")
        
        # 读取用户余额数据
        self.df = pd.read_csv('data/user_balance_table.csv')
        
        # 按日期聚合
        self.daily_totals = self.df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
        
        # 将索引转换为日期格式（用于评分和可视化）
        if isinstance(self.daily_totals.index[0], (int, np.integer)):
            self.daily_totals.index = pd.to_datetime(self.daily_totals.index.astype(str), format='%Y%m%d')
        
        print(f"数据时间范围: {self.daily_totals.index.min()} - {self.daily_totals.index.max()}")
        print(f"总天数: {len(self.daily_totals)}")
        
    def analyze_trends(self):
        """深度分析数据趋势"""
        print("\n=== 趋势分析 ===")
        
        # 按月分析（如果索引是日期格式）
        if isinstance(self.daily_totals.index, pd.DatetimeIndex):
            self.daily_totals['month'] = self.daily_totals.index.to_period('M').astype(str).str.replace('-', '').astype(int)
        else:
            self.daily_totals['month'] = self.daily_totals.index // 100
        monthly_stats = self.daily_totals.groupby('month')[['total_purchase_amt', 'total_redeem_amt']].agg(['mean', 'std', 'count'])
        
        print("月度统计:")
        for month in sorted(self.daily_totals['month'].unique()):
            month_data = self.daily_totals[self.daily_totals['month'] == month]
            print(f"{month}: 申购{month_data['total_purchase_amt'].mean()/100:,.0f}元, 赎回{month_data['total_redeem_amt'].mean()/100:,.0f}元, {len(month_data)}天")
        
        # 选择基准月份 - 使用8月作为基准
        if isinstance(self.daily_totals.index, pd.DatetimeIndex):
            self.august_data = self.daily_totals[self.daily_totals.index.month == 8]
        else:
            self.august_data = self.daily_totals[self.daily_totals['month'] == 201408]
        
        # 业务逻辑：赎回应该小于申购
        self.august_data = self.august_data[self.august_data['total_redeem_amt'] <= self.august_data['total_purchase_amt']]
        
        if len(self.august_data) < 20:
            print("⚠️ 8月有效数据不足，使用所有数据")
            self.august_data = self.daily_totals[self.daily_totals['total_redeem_amt'] <= self.daily_totals['total_purchase_amt']].tail(31)
        
        print(f"基准数据: {len(self.august_data)}天")
        print(f"基准申购均值: {self.august_data['total_purchase_amt'].mean()/100:,.0f}元")
        print(f"基准赎回均值: {self.august_data['total_redeem_amt'].mean()/100:,.0f}元")
        print(f"赎回/申购比: {self.august_data['total_redeem_amt'].mean()/self.august_data['total_purchase_amt'].mean():.3f}")
        
        return monthly_stats
    
    def generate_september_predictions(self):
        """生成9月预测"""
        print("\n=== 生成9月预测 ===")
        
        # 计算基准统计量
        base_purchase_mean = self.august_data['total_purchase_amt'].mean()
        base_redeem_mean = self.august_data['total_redeem_amt'].mean()
        base_purchase_std = self.august_data['total_purchase_amt'].std()
        base_redeem_std = self.august_data['total_redeem_amt'].std()
        
        print(f"基准申购: {base_purchase_mean/100:,.0f}±{base_purchase_std/100:,.0f}元")
        print(f"基准赎回: {base_redeem_mean/100:,.0f}±{base_redeem_std/100:,.0f}元")
        
        # 生成9月1-30日的预测
        predictions = []
        np.random.seed(42)  # 确保可重现
        
        for day in range(1, 31):
            date = int(f"201409{day:02d}")
            
            # 基于8月数据，添加季节性调整
            # 月初（1-10日）可能偏高，月中（11-20日）正常，月末（21-30日）可能偏低
            if day <= 10:
                # 月初效应：申购+5%, 赎回+3%
                purchase_factor = np.random.normal(1.05, 0.08)
                redeem_factor = np.random.normal(1.03, 0.06)
            elif day <= 20:
                # 月中正常波动
                purchase_factor = np.random.normal(1.0, 0.10)
                redeem_factor = np.random.normal(1.0, 0.08)
            else:
                # 月末效应：申购-3%, 赎回-2%
                purchase_factor = np.random.normal(0.97, 0.08)
                redeem_factor = np.random.normal(0.98, 0.06)
            
            # 周效应：周一申购高，周五赎回高
            weekday = (day - 1) % 7  # 9月1日是周一
            if weekday == 0:  # 周一
                purchase_factor *= 1.1
            elif weekday == 4:  # 周五
                redeem_factor *= 1.05
            
            # 确保因子在合理范围
            purchase_factor = max(0.7, min(1.4, purchase_factor))
            redeem_factor = max(0.7, min(1.4, redeem_factor))
            
            # 生成预测值
            purchase_pred = int(base_purchase_mean * purchase_factor)
            redeem_pred = int(base_redeem_mean * redeem_factor)
            
            # 业务逻辑：赎回必须小于申购
            if redeem_pred >= purchase_pred:
                redeem_pred = int(purchase_pred * 0.9)  # 赎回为申购的90%
            
            predictions.append([date, purchase_pred, redeem_pred])
        
        # 创建预测DataFrame
        self.predictions_df = pd.DataFrame(predictions, columns=['date', 'purchase', 'redeem'])
        
        print("预测结果统计:")
        print(f"申购均值: {self.predictions_df['purchase'].mean()/100:,.0f}元")
        print(f"赎回均值: {self.predictions_df['redeem'].mean()/100:,.0f}元")
        print(f"申购范围: {self.predictions_df['purchase'].min()/100:,.0f} - {self.predictions_df['purchase'].max()/100:,.0f}元")
        print(f"赎回范围: {self.predictions_df['redeem'].min()/100:,.0f} - {self.predictions_df['redeem'].max()/100:,.0f}元")
        
        # 验证业务逻辑
        invalid_days = (self.predictions_df['redeem'] >= self.predictions_df['purchase']).sum()
        if invalid_days > 0:
            print(f"⚠️ 发现{invalid_days}天赎回≥申购，已修正")
        
        return self.predictions_df
    
    def evaluate_predictions(self):
        """评估预测精度"""
        print("\n=== 评估预测精度 ===")
        
        # 计算误差
        base_purchase_mean = self.august_data['total_purchase_amt'].mean()
        base_redeem_mean = self.august_data['total_redeem_amt'].mean()
        
        pred_purchase_mean = self.predictions_df['purchase'].mean()
        pred_redeem_mean = self.predictions_df['redeem'].mean()
        
        purchase_error = abs(pred_purchase_mean - base_purchase_mean) / base_purchase_mean
        redeem_error = abs(pred_redeem_mean - base_redeem_mean) / base_redeem_mean
        
        print(f"申购误差: {purchase_error:.4f} ({purchase_error*100:.2f}%)")
        print(f"赎回误差: {redeem_error:.4f} ({redeem_error*100:.2f}%)")
        
        # 计算得分（基于文档说明的简化评分函数）
        def calculate_score(error):
            if error == 0:
                return 10
            elif error > 0.3:
                return 0
            else:
                # 线性递减到0
                return 10 * (1 - error / 0.3)
        
        purchase_score = calculate_score(purchase_error)
        redeem_score = calculate_score(redeem_error)
        total_score = purchase_score * 0.45 + redeem_score * 0.55
        
        print(f"\n评分分析:")
        print(f"申购得分: {purchase_score:.2f}/10")
        print(f"赎回得分: {redeem_score:.2f}/10")
        print(f"总得分: {total_score:.2f}/10")
        
        # 详细误差分析
        print(f"\n详细误差分析:")
        for i, (_, row) in enumerate(self.predictions_df.iterrows()):
            daily_error = abs(row['purchase'] - base_purchase_mean) / base_purchase_mean
            if daily_error > 0.3:
                print(f"  第{i+1}天申购误差{daily_error*100:.1f}%超过30%红线")
        
        self.scores = {
            'purchase_error': purchase_error,
            'redeem_error': redeem_error,
            'purchase_score': purchase_score,
            'redeem_score': redeem_score,
            'total_score': total_score
        }
        
        return self.scores
    
    def save_results(self):
        """保存预测结果"""
        print("\n=== 保存结果 ===")
        
        # 保存预测文件（3列无header）
        output_file = '../data/fundamt_predict_model_v2.csv'
        self.predictions_df[['date', 'purchase', 'redeem']].to_csv(output_file, header=False, index=False)
        print(f"预测结果已保存: {output_file}")
        
        # 保存模型版本信息
        version_info = {
            'model': self.model_name,
            'version': self.version,
            'timestamp': datetime.now().isoformat(),
            'scores': self.scores,
            'predictions_summary': {
                'purchase_mean': self.predictions_df['purchase'].mean(),
                'redeem_mean': self.predictions_df['redeem'].mean(),
                'purchase_std': self.predictions_df['purchase'].std(),
                'redeem_std': self.predictions_df['redeem'].std()
            }
        }
        
        import json
        with open('data/model_v2_info.json', 'w', encoding='utf-8') as f:
            json.dump(version_info, f, indent=2, default=str, ensure_ascii=False)
        
        print(f"模型版本信息已保存: data/model_v2_info.json")
        
        return output_file
    
    def run(self):
        """运行完整预测流程"""
        print(f"=== {self.model_name} v{self.version} ===")
        
        # 1. 加载数据
        self.load_data()
        
        # 2. 趋势分析
        self.analyze_trends()
        
        # 3. 生成预测
        self.generate_september_predictions()
        
        # 4. 评估预测
        self.evaluate_predictions()
        
        # 5. 使用统一的评分函数（如果evaluate_predictions的评分格式不同，则使用统一函数）
        if hasattr(self, 'daily_totals') and self.daily_totals is not None:
            unified_scores = calculate_model_score(
                self.predictions_df,
                self.daily_totals,
                version_name=f"V{self.version}"
            )
            if unified_scores:
                self.scores = unified_scores
        
        # 6. 创建可视化
        if hasattr(self, 'daily_totals') and self.daily_totals is not None:
            create_prediction_visualization(
                self.predictions_df,
                self.daily_totals,
                version_name=f"V{self.version}",
                output_prefix="v2"
            )
            create_monthly_summary_visualization(
                self.predictions_df,
                self.daily_totals,
                version_name=f"V{self.version}",
                output_prefix="v2"
            )
        
        # 7. 保存结果
        output_file = self.save_results()
        
        print(f"\n=== 预测完成 ===")
        print(f"输出文件: {output_file}")
        print(f"总得分: {self.scores['total_score']:.2f}/10")
        
        return self.predictions_df, self.scores

if __name__ == "__main__":
    predictor = FundPredictorV2()
    predictions, scores = predictor.run()
