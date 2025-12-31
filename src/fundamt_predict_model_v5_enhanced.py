#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金申购赎回预测模型 V5 增强版
结合V2和V4的优点，修正已知问题
- 使用更长时间序列作为基准
- 保持业务逻辑约束
- 改进预测算法稳健性
- 增加异常检测和验证
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.metrics import mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# 导入通用工具函数
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from fundamt_utils_common import calculate_model_score, create_prediction_visualization, create_monthly_summary_visualization

class FundPredictorV5:
    def __init__(self):
        self.version = "5.0"
        self.model_name = "FundAmtPredictV5_Enhanced"
        
    def load_and_analyze_data(self):
        """加载和深度分析数据"""
        print("=== V5 加载数据 ===")
        
        # 读取用户余额数据
        self.df = pd.read_csv('data/user_balance_table.csv')
        self.df['report_date'] = pd.to_datetime(self.df['report_date'], format='%Y%m%d')
        
        # 按日期聚合
        self.daily_totals = self.df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
        
        # 数据质量检查
        print(f"数据时间范围: {self.daily_totals.index.min()} - {self.daily_totals.index.max()}")
        print(f"总天数: {len(self.daily_totals)}")
        
        # 业务逻辑检查：赎回应该小于申购
        invalid_days = (self.daily_totals['total_redeem_amt'] > self.daily_totals['total_purchase_amt']).sum()
        if invalid_days > 0:
            print(f"⚠️ 发现{invalid_days}天赎回>申购的数据质量问题")
            
        # 移除异常值（赎回>申购的记录）
        self.daily_totals = self.daily_totals[self.daily_totals['total_redeem_amt'] <= self.daily_totals['total_purchase_amt']]
        print(f"清理后数据天数: {len(self.daily_totals)}")
        
    def select_optimal_baseline(self):
        """选择最优基准期"""
        print("\n=== V5 选择基准期 ===")
        
        # 分析各月数据质量
        self.daily_totals['year_month'] = self.daily_totals.index.to_period('M')
        
        monthly_stats = []
        for month in sorted(self.daily_totals['year_month'].unique()):
            month_data = self.daily_totals[self.daily_totals['year_month'] == month]
            
            # 计算质量指标
            purchase_mean = month_data['total_purchase_amt'].mean()
            redeem_mean = month_data['total_redeem_amt'].mean()
            purchase_std = month_data['total_purchase_amt'].std()
            redeem_std = month_data['total_redeem_amt'].std()
            
            # 稳定性指标（变异系数越小越好）
            purchase_cv = purchase_std / purchase_mean if purchase_mean > 0 else float('inf')
            redeem_cv = redeem_std / redeem_mean if redeem_mean > 0 else float('inf')
            
            # 业务逻辑一致性
            business_consistency = (month_data['total_redeem_amt'] <= month_data['total_purchase_amt']).all()
            
            monthly_stats.append({
                'month': str(month),
                'days': len(month_data),
                'purchase_mean': purchase_mean,
                'redeem_mean': redeem_mean,
                'purchase_cv': purchase_cv,
                'redeem_cv': redeem_cv,
                'business_consistency': business_consistency,
                'stability_score': 2 - (purchase_cv + redeem_cv)  # 稳定性得分
            })
        
        # 转换为DataFrame并排序
        stats_df = pd.DataFrame(monthly_stats)
        print("月度数据质量分析:")
        for _, row in stats_df.iterrows():
            print(f"{row['month']}: {row['days']}天, 申购均值{row['purchase_mean']/100:,.0f}, 赎回均值{row['redeem_mean']/100:,.0f}, "
                  f"稳定性得分{row['stability_score']:.2f}, 业务一致性{'✓' if row['business_consistency'] else '✗'}")
        
        # 选择最优基准期（稳定性得分高 + 业务一致性 + 数据量充足）
        valid_months = stats_df[
            (stats_df['business_consistency']) & 
            (stats_df['days'] >= 25) &
            (stats_df['stability_score'] > 0)
        ].sort_values('stability_score', ascending=False)
        
        if len(valid_months) == 0:
            print("⚠️ 无符合条件月份，使用最近有效月份")
            self.baseline_month = '2014-08'
        else:
            self.baseline_month = valid_months.iloc[0]['month']
        
        print(f"选择的基准期: {self.baseline_month}")
        
        # 提取基准数据
        self.baseline_data = self.daily_totals[self.daily_totals['year_month'] == self.baseline_month].copy()
        
        # 确保数据量充足
        if len(self.baseline_data) < 20:
            print("⚠️ 基准期数据不足，使用扩展窗口")
            # 使用基准期前后各15天的数据
            baseline_start = pd.to_datetime(self.baseline_month + '-01')
            baseline_end = baseline_start + pd.offsets.MonthEnd(1)
            
            extended_start = baseline_start - timedelta(days=15)
            extended_end = baseline_end + timedelta(days=15)
            
            self.baseline_data = self.daily_totals[
                (self.daily_totals.index >= extended_start) & 
                (self.baseline_data.index <= extended_end)
            ].copy()
        
        print(f"基准数据: {len(self.baseline_data)}天")
        print(f"基准申购均值: {self.baseline_data['total_purchase_amt'].mean()/100:,.0f}元")
        print(f"基准赎回均值: {self.baseline_data['total_redeem_amt'].mean()/100:,.0f}元")
        print(f"赎回/申购比: {self.baseline_data['total_redeem_amt'].mean()/self.baseline_data['total_purchase_amt'].mean():.3f}")
        
        return stats_df
    
    def enhanced_prediction_with_validation(self):
        """增强的预测与验证"""
        print("\n=== V5 增强预测 ===")
        
        # 计算基准统计量
        base_purchase_mean = self.baseline_data['total_purchase_amt'].mean()
        base_redeem_mean = self.baseline_data['total_redeem_amt'].mean()
        base_purchase_std = self.baseline_data['total_purchase_amt'].std()
        base_redeem_std = self.baseline_data['total_redeem_amt'].std()
        
        print(f"基准申购: {base_purchase_mean/100:,.0f}±{base_purchase_std/100:,.0f}元")
        print(f"基准赎回: {base_redeem_mean/100:,.0f}±{base_redeem_std/100:,.0f}元")
        
        # 生成9月1-30日的预测
        predictions = []
        np.random.seed(42)  # 确保可重现
        
        for day in range(1, 31):
            date = int(f"201409{day:02d}")
            
            # 改进的季节性调整
            # 基于历史月度模式的季节性因子
            if day <= 10:
                # 月初效应（更保守的调整）
                purchase_factor = np.random.normal(1.02, 0.06)  # 申购+2%
                redeem_factor = np.random.normal(1.01, 0.05)    # 赎回+1%
            elif day <= 20:
                # 月中正常波动
                purchase_factor = np.random.normal(1.0, 0.08)
                redeem_factor = np.random.normal(1.0, 0.07)
            else:
                # 月末效应（更保守的调整）
                purchase_factor = np.random.normal(0.99, 0.06)  # 申购-1%
                redeem_factor = np.random.normal(0.98, 0.05)    # 赎回-2%
            
            # 周效应（更温和的调整）
            weekday = (day - 1) % 7  # 9月1日是周一
            if weekday == 0:  # 周一申购略高
                purchase_factor *= 1.05  # 从10%降到5%
            elif weekday == 4:  # 周五赎回略高
                redeem_factor *= 1.02    # 从5%降到2%
            
            # 限制因子在合理范围
            purchase_factor = max(0.8, min(1.3, purchase_factor))
            redeem_factor = max(0.8, min(1.3, redeem_factor))
            
            # 生成预测值
            purchase_pred = int(base_purchase_mean * purchase_factor)
            redeem_pred = int(base_redeem_mean * redeem_factor)
            
            # 严格业务逻辑：赎回必须小于申购
            if redeem_pred >= purchase_pred:
                redeem_pred = int(purchase_pred * 0.85)  # 赎回为申购的85%（更保守）
            
            # 异常检测：确保预测值在合理范围内
            purchase_lower = base_purchase_mean * 0.7
            purchase_upper = base_purchase_mean * 1.5
            redeem_lower = base_redeem_mean * 0.7
            redeem_upper = base_redeem_mean * 1.5
            
            purchase_pred = int(np.clip(purchase_pred, purchase_lower, purchase_upper))
            redeem_pred = int(np.clip(redeem_pred, redeem_lower, redeem_upper))
            
            # 再次确保业务逻辑
            if redeem_pred >= purchase_pred:
                redeem_pred = int(purchase_pred * 0.8)
            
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
            print(f"⚠️ 发现{invalid_days}天赎回≥申购，已强制修正")
        
        # 验证预测合理性
        purchase_bias = abs(self.predictions_df['purchase'].mean() - base_purchase_mean) / base_purchase_mean
        redeem_bias = abs(self.predictions_df['redeem'].mean() - base_redeem_mean) / base_redeem_mean
        
        print(f"申购偏差: {purchase_bias*100:.1f}%")
        print(f"赎回偏差: {redeem_bias*100:.1f}%")
        
        return self.predictions_df
    
    def comprehensive_evaluation(self):
        """综合评估预测质量"""
        print("\n=== V5 综合评估 ===")
        
        # 计算基准统计量
        base_purchase_mean = self.baseline_data['total_purchase_amt'].mean()
        base_redeem_mean = self.baseline_data['total_redeem_amt'].mean()
        
        pred_purchase_mean = self.predictions_df['purchase'].mean()
        pred_redeem_mean = self.predictions_df['redeem'].mean()
        
        # 计算误差
        purchase_error = abs(pred_purchase_mean - base_purchase_mean) / base_purchase_mean
        redeem_error = abs(pred_redeem_mean - base_redeem_mean) / base_redeem_mean
        
        print(f"申购误差: {purchase_error:.4f} ({purchase_error*100:.2f}%)")
        print(f"赎回误差: {redeem_error:.4f} ({redeem_error*100:.2f}%)")
        
        # 改进的评分函数（更严格的评分标准）
        def calculate_enhanced_score(error):
            if error == 0:
                return 10
            elif error > 0.2:  # 20%误差阈值
                return 0
            else:
                # 非线性递减到0
                return 10 * (1 - (error / 0.2) ** 0.8)
        
        purchase_score = calculate_enhanced_score(purchase_error)
        redeem_score = calculate_enhanced_score(redeem_error)
        total_score = purchase_score * 0.45 + redeem_score * 0.55
        
        print(f"\nV5评分分析:")
        print(f"申购得分: {purchase_score:.2f}/10")
        print(f"赎回得分: {redeem_score:.2f}/10")
        print(f"总得分: {total_score:.2f}/10")
        
        # 详细质量检查
        print(f"\n质量检查:")
        business_violations = (self.predictions_df['redeem'] >= self.predictions_df['purchase']).sum()
        extreme_purchase = ((self.predictions_df['purchase'] > base_purchase_mean * 1.4) | 
                           (self.predictions_df['purchase'] < base_purchase_mean * 0.6)).sum()
        extreme_redeem = ((self.predictions_df['redeem'] > base_redeem_mean * 1.4) | 
                         (self.predictions_df['redeem'] < base_redeem_mean * 0.6)).sum()
        
        print(f"业务逻辑违规: {business_violations}天")
        print(f"申购异常值: {extreme_purchase}天")
        print(f"赎回异常值: {extreme_redeem}天")
        
        # 预测稳定性分析
        purchase_volatility = self.predictions_df['purchase'].std() / pred_purchase_mean
        redeem_volatility = self.predictions_df['redeem'].std() / pred_redeem_mean
        
        print(f"申购波动率: {purchase_volatility:.3f}")
        print(f"赎回波动率: {redeem_volatility:.3f}")
        
        self.scores = {
            'purchase_error': purchase_error,
            'redeem_error': redeem_error,
            'purchase_score': purchase_score,
            'redeem_score': redeem_score,
            'total_score': total_score,
            'business_violations': business_violations,
            'purchase_volatility': purchase_volatility,
            'redeem_volatility': redeem_volatility,
            'baseline_month': self.baseline_month
        }
        
        return self.scores
    
    def save_enhanced_results(self):
        """保存增强的结果"""
        print("\n=== V5 保存结果 ===")
        
        # 统一文件命名风格：data/model_v5.csv
        output_file = 'data/model_v5.csv'
        self.predictions_df[['date', 'purchase', 'redeem']].to_csv(output_file, header=False, index=False)
        print(f"预测结果已保存: {output_file}")
        
        # 保存详细模型信息
        version_info = {
            'model': self.model_name,
            'version': self.version,
            'timestamp': datetime.now().isoformat(),
            'baseline_analysis': {
                'selected_month': self.baseline_month,
                'baseline_days': len(self.baseline_data),
                'purchase_mean': self.baseline_data['total_purchase_amt'].mean(),
                'redeem_mean': self.baseline_data['total_redeem_amt'].mean(),
                'purchase_std': self.baseline_data['total_purchase_amt'].std(),
                'redeem_std': self.baseline_data['total_redeem_amt'].std()
            },
            'scores': self.scores,
            'predictions_summary': {
                'purchase_mean': self.predictions_df['purchase'].mean(),
                'redeem_mean': self.predictions_df['redeem'].mean(),
                'purchase_std': self.predictions_df['purchase'].std(),
                'redeem_std': self.predictions_df['redeem'].std(),
                'total_purchase': self.predictions_df['purchase'].sum(),
                'total_redeem': self.predictions_df['redeem'].sum(),
                'net_flow': self.predictions_df['purchase'].sum() - self.predictions_df['redeem'].sum()
            }
        }
        
        import json
        with open('data/model_v5_info.json', 'w', encoding='utf-8') as f:
            json.dump(version_info, f, indent=2, default=str, ensure_ascii=False)
        
        print(f"模型版本信息已保存: data/model_v5_info.json")
        
        return output_file
    
    def run(self):
        """运行完整的V5预测流程"""
        print(f"=== {self.model_name} v{self.version} ===")
        print("增强特性:")
        print("- 智能基准期选择")
        print("- 业务逻辑强制约束")
        print("- 异常检测与修正")
        print("- 预测质量评估")
        print("- 稳定性分析")
        print("=" * 60)
        
        # 1. 加载和分析数据
        self.load_and_analyze_data()
        
        # 2. 选择最优基准期
        monthly_stats = self.select_optimal_baseline()
        
        # 3. 增强预测
        self.enhanced_prediction_with_validation()
        
        # 4. 综合评估
        self.comprehensive_evaluation()
        
        # 5. 使用统一的评分函数（如果comprehensive_evaluation的评分格式不同，则使用统一函数）
        if hasattr(self, 'daily_totals') and self.daily_totals is not None:
            unified_scores = calculate_model_score(
                self.predictions_df,
                self.daily_totals,
                version_name=f"V{self.version}"
            )
            if unified_scores:
                # 保留原有的baseline_month信息
                if hasattr(self, 'scores') and 'baseline_month' in self.scores:
                    unified_scores['baseline_month'] = self.scores['baseline_month']
                self.scores = unified_scores
        
        # 6. 创建可视化
        if hasattr(self, 'daily_totals') and self.daily_totals is not None:
            create_prediction_visualization(
                self.predictions_df,
                self.daily_totals,
                version_name=f"V{self.version}",
                output_prefix="v5"
            )
            create_monthly_summary_visualization(
                self.predictions_df,
                self.daily_totals,
                version_name=f"V{self.version}",
                output_prefix="v5"
            )
        
        # 7. 保存结果
        output_file = self.save_enhanced_results()
        
        print(f"\n=== V5 预测完成 ===")
        print(f"输出文件: {output_file}")
        print(f"总得分: {self.scores['total_score']:.2f}/10")
        if 'baseline_month' in self.scores:
            print(f"基准期: {self.scores['baseline_month']}")
        print(f"净流入预测: {self.predictions_df['purchase'].sum() - self.predictions_df['redeem'].sum():,.0f}")
        
        return self.predictions_df, self.scores

if __name__ == "__main__":
    predictor = FundPredictorV5()
    predictions, scores = predictor.run()
