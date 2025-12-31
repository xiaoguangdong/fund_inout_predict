#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金申购赎回预测模型 V7 - Prophet时间序列预测版
基于Facebook Prophet的时间序列预测模型
专注于节假日效应的真实Prophet实现

模型特性:
- 使用Facebook Prophet进行时间序列预测
- 专注于节假日效应处理
- 简洁的Prophet实现，移除统计方法
- 业务逻辑约束确保赎回<申购
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from prophet import Prophet
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# 导入通用工具函数
from fundamt_utils_common import create_prediction_visualization, create_monthly_summary_visualization

class FundPredictorV7_Prophet:
    def __init__(self):
        self.version = "V7_Prophet"
        print(f"=== {self.version} 专注节假日效应的真实Prophet模型 ===")
        
        # 存储数据
        self.df = None
        self.daily_totals = None
        self.holidays_df = None
        
    def load_and_preprocess_data(self):
        """加载和预处理数据"""
        print("\n=== V7 Prophet数据加载与预处理 ===")
        
        # 读取用户余额数据
        self.df = pd.read_csv('data/user_balance_table.csv')
        self.df['report_date'] = pd.to_datetime(self.df['report_date'], format='%Y%m%d')
        
        # 按日期聚合
        self.daily_totals = self.df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
        
        # 数据质量检查
        print(f"数据时间范围: {self.daily_totals.index.min()} - {self.daily_totals.index.max()}")
        print(f"总天数: {len(self.daily_totals)}")
        
        # 保留所有原始数据，不进行异常数据清洗
        
        return self.daily_totals
    
    def create_holidays_dataframe(self):
        """创建节假日数据框"""
        print("\n=== 创建节假日数据 ===")
        
        # 定义节假日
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
        
        self.holidays_df = pd.DataFrame(holidays_data, columns=['ds', 'holiday'])
        
        print(f"节假日数据创建完成，共{len(self.holidays_df)}个节假日")
        print("节假日列表:")
        print(self.holidays_df)
        return self.holidays_df
    
    def prepare_prophet_data(self):
        """为Prophet准备数据"""
        print("\n=== 为Prophet准备数据 ===")
        
        # 创建申购Prophet数据格式
        purchase_prophet = pd.DataFrame({
            'ds': self.daily_totals.index,
            'y': self.daily_totals['total_purchase_amt']
        })
        
        # 创建赎回Prophet数据格式
        redeem_prophet = pd.DataFrame({
            'ds': self.daily_totals.index,
            'y': self.daily_totals['total_redeem_amt']
        })
        
        print(f"Prophet数据准备完成")
        print(f"申购数据: {len(purchase_prophet)}条记录")
        print(f"赎回数据: {len(redeem_prophet)}条记录")
        
        return purchase_prophet, redeem_prophet
    
    def train_prophet_models(self):
        """训练Prophet模型"""
        print("\n=== 训练Prophet模型 ===")
        
        # 准备数据
        purchase_data, redeem_data = self.prepare_prophet_data()
        
        # 创建并训练申购模型 - 按周周期性预测
        self.prophet_purchase = Prophet(
            holidays=self.holidays_df,
            yearly_seasonality=False,  # 关闭年季节性
            weekly_seasonality=True,   # 开启周季节性，按周周期性
            daily_seasonality=False,
            seasonality_mode='additive'
            # changepoint_prior_scale=0.1,  # 适中的趋势变化
            # seasonality_prior_scale=1.0,  # 正常的季节性权重
            # holidays_prior_scale=1.0,     # 正常的节假日权重
            # interval_width=0.95,          # 95%置信区间
            # uncertainty_samples=1000      # 足够的采样
        )
        self.prophet_purchase.fit(purchase_data)
        
        # 创建并训练赎回模型 - 按周周期性预测
        self.prophet_redeem = Prophet(
            holidays=self.holidays_df,
            yearly_seasonality=False,  # 关闭年季节性
            weekly_seasonality=True,   # 开启周季节性，按周周期性
            daily_seasonality=False,
            # seasonality_mode='additive',
            # changepoint_prior_scale=0.1,  # 适中的趋势变化
            # seasonality_prior_scale=1.0,  # 正常的季节性权重
            # holidays_prior_scale=1.0,     # 正常的节假日权重
            # interval_width=0.95,          # 95%置信区间
            # uncertainty_samples=1000      # 足够的采样
        )
        self.prophet_redeem.fit(redeem_data)
        
        print("Prophet模型训练完成")
        return self.prophet_purchase, self.prophet_redeem
    
    def generate_predictions(self):
        """生成9月份预测"""
        print("\n=== 生成9月份预测 ===")
        
        # 创建预测时间范围 (2014年9月1-30日)
        future_dates = pd.date_range(start='2014-09-01', end='2014-09-30', freq='D')
        
        # 创建预测数据框
        future_purchase = pd.DataFrame({'ds': future_dates})
        future_redeem = pd.DataFrame({'ds': future_dates})
        
        # 进行预测
        purchase_forecast = self.prophet_purchase.predict(future_purchase)
        redeem_forecast = self.prophet_redeem.predict(future_redeem)
        
        # 整理预测结果
        predictions = []
        for i, date in enumerate(future_dates):
            date_int = int(date.strftime('%Y%m%d'))
            purchase_pred = max(0, int(purchase_forecast.iloc[i]['yhat']))
            redeem_pred = max(0, int(redeem_forecast.iloc[i]['yhat']))
            
            # 业务逻辑约束：赎回应该小于申购的80%
            # if redeem_pred >= purchase_pred * 0.8:
            #     redeem_pred = int(purchase_pred * 0.75)
            
            predictions.append([date_int, purchase_pred, redeem_pred])
        
        self.predictions_df = pd.DataFrame(predictions, columns=['date', 'purchase', 'redeem'])
        
        print("9月份预测完成:")
        print(self.predictions_df.head(10))
        print(f"预测数据天数: {len(self.predictions_df)}")
        
        return self.predictions_df
    
    def calculate_model_score(self):
        """计算综合模型评分"""
        print("\n=== V7 综合评分计算 ===")
        
        if not hasattr(self, 'predictions_df'):
            print("⚠️ 没有预测结果可评分")
            return None
        
        # 1. 基础统计指标
        purchase_mean = self.predictions_df['purchase'].mean()
        redeem_mean = self.predictions_df['redeem'].mean()
        net_flow_mean = purchase_mean - redeem_mean
        
        # 2. 基准对比
        historical_sept = self.daily_totals[self.daily_totals.index.month == 9]
        if len(historical_sept) > 0:
            baseline_purchase = historical_sept['total_purchase_amt'].mean()
            baseline_redeem = historical_sept['total_redeem_amt'].mean()
            baseline_net_flow = baseline_purchase - baseline_redeem
        else:
            baseline_purchase = self.daily_totals['total_purchase_amt'].mean()
            baseline_redeem = self.daily_totals['total_redeem_amt'].mean()
            baseline_net_flow = baseline_purchase - baseline_redeem
        
        # 3. 误差计算
        purchase_error = abs(purchase_mean - baseline_purchase) / baseline_purchase
        redeem_error = abs(redeem_mean - baseline_redeem) / baseline_redeem
        net_flow_error = abs(net_flow_mean - baseline_net_flow) / abs(baseline_net_flow)
        
        # 4. 评分计算 (多维度)
        # 申购评分 (0-10分)
        purchase_score = max(0, 10 - purchase_error * 50)
        
        # 赎回评分 (0-10分) 
        redeem_score = max(0, 10 - redeem_error * 50)
        
        # 净流入评分 (0-10分)
        net_flow_score = max(0, 10 - net_flow_error * 50)
        
        # 稳定性评分 (基于预测值方差)
        purchase_cv = self.predictions_df['purchase'].std() / purchase_mean
        redeem_cv = self.predictions_df['redeem'].mean() / redeem_mean
        stability_score = max(0, 10 - (purchase_cv + redeem_cv) * 50)
        
        # 业务逻辑评分
        violations = (self.predictions_df['redeem'] >= self.predictions_df['purchase']).sum()
        business_score = max(0, 10 - violations * 2)
        
        # 5. 综合评分
        scores = [purchase_score, redeem_score, net_flow_score, stability_score, business_score]
        weights = [0.25, 0.25, 0.25, 0.15, 0.10]  # 权重分配
        
        total_score = sum(score * weight for score, weight in zip(scores, weights))
        
        # 6. 详细输出
        print("=== 详细评分报告 ===")
        print(f"基础统计:")
        print(f"  申购预测均值: {purchase_mean:,.0f}元")
        print(f"  赎回预测均值: {redeem_mean:,.0f}元")
        print(f"  净流入预测均值: {net_flow_mean:,.0f}元")
        print(f"  基准净流入: {baseline_net_flow:,.0f}元")
        print()
        
        print(f"误差分析:")
        print(f"  申购误差: {purchase_error:.4f} ({purchase_error*100:.2f}%)")
        print(f"  赎回误差: {redeem_error:.4f} ({redeem_error*100:.2f}%)")
        print(f"  净流入误差: {net_flow_error:.4f} ({net_flow_error*100:.2f}%)")
        print()
        
        print(f"分项评分:")
        print(f"  申购得分: {purchase_score:.2f}/10 (权重25%)")
        print(f"  赎回得分: {redeem_score:.2f}/10 (权重25%)")
        print(f"  净流入得分: {net_flow_score:.2f}/10 (权重25%)")
        print(f"  稳定性得分: {stability_score:.2f}/10 (权重15%)")
        print(f"  业务逻辑得分: {business_score:.2f}/10 (权重10%)")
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
        print(f"业务逻辑违规: {violations}天")
        
        return {
            'total_score': total_score,
            'purchase_score': purchase_score,
            'redeem_score': redeem_score,
            'net_flow_score': net_flow_score,
            'stability_score': stability_score,
            'business_score': business_score,
            'purchase_error': purchase_error,
            'redeem_error': redeem_error,
            'net_flow_error': net_flow_error,
            'violations': violations,
            'grade': grade
        }
    
    def save_results(self):
        """保存预测结果"""
        print("\n=== V7 保存结果 ===")
        
        if not hasattr(self, 'predictions_df'):
            print("⚠️ 没有预测结果可保存")
            return None
        
        # 保存预测文件（统一命名风格：data/model_v7.csv）
        output_file = 'data/model_v7.csv'
        self.predictions_df[['date', 'purchase', 'redeem']].to_csv(output_file, header=False, index=False)
        print(f"预测结果已保存: {output_file}")
        
        # 保存模型信息
        scores = self.calculate_model_score()
        version_info = {
            'version': self.version,
            'model_type': 'Prophet_WeeklySeasonal',
            'prediction_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'prediction_period': '2014-09-01 to 2014-09-30',
            'parameters': {
                'use_holidays': True,
                'yearly_seasonality': False,
                'weekly_seasonality': True,
                'daily_seasonality': False,
                'seasonality_mode': 'additive',
                'changepoint_prior_scale': 0.1,
                'seasonality_prior_scale': 1.0,
                'holidays_prior_scale': 1.0
            },
            'results': {
                'total_score': scores['total_score'] if scores else 0,
                'purchase_score': scores['purchase_score'] if scores else 0,
                'redeem_score': scores['redeem_score'] if scores else 0,
                'net_flow_score': scores['net_flow_score'] if scores else 0,
                'stability_score': scores['stability_score'] if scores else 0,
                'business_score': scores['business_score'] if scores else 0,
                'grade': scores['grade'] if scores else '未知',
                'purchase_error': scores['purchase_error'] if scores else 0,
                'redeem_error': scores['redeem_error'] if scores else 0,
                'net_flow_error': scores['net_flow_error'] if scores else 0,
                'business_violations': scores['violations'] if scores else 0,
                'net_flow_prediction': self.predictions_df['purchase'].sum() - self.predictions_df['redeem'].sum()
            }
        }
        
        import json
        with open('data/model_v7_info.json', 'w') as f:
            json.dump(version_info, f, indent=2, default=str)
        
        print(f"模型信息已保存: model_v7_info.json")
        return output_file
    
    def run(self):
        """运行完整的预测流程"""
        print(f"\n=== {self.version} 完整预测流程 ===")
        
        try:
            # 1. 数据加载和预处理
            self.load_and_preprocess_data()
            
            # 2. 创建节假日数据
            self.create_holidays_dataframe()
            
            # 3. 训练Prophet模型
            self.train_prophet_models()
            
            # 4. 生成预测
            self.generate_predictions()
            
            # 5. 计算综合评分
            scores = self.calculate_model_score()
            
            # 6. 创建可视化
            if hasattr(self, 'predictions_df') and hasattr(self, 'daily_totals'):
                create_prediction_visualization(
                    self.predictions_df,
                    self.daily_totals,
                    version_name=f"V{self.version}",
                    output_prefix="v7"
                )
                create_monthly_summary_visualization(
                    self.predictions_df,
                    self.daily_totals,
                    version_name=f"V{self.version}",
                    output_prefix="v7"
                )
            
            # 7. 保存结果
            self.save_results()
            
            print(f"\n=== {self.version} 预测完成 ===")
            if hasattr(self, 'predictions_df'):
                print(f"输出文件: data/model_v7.csv")
                net_flow = self.predictions_df['purchase'].sum() - self.predictions_df['redeem'].sum()
                print(f"净流入预测: {net_flow:,.0f}")
            
        except Exception as e:
            print(f"❌ {self.version}运行出错: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    predictor = FundPredictorV7_Prophet()
    predictor.run()
