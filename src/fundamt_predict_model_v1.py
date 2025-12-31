#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
基金申购赎回预测模型 V1
基于机器学习的预测模型，使用XGBoost和RandomForest
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.multioutput import MultiOutputRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, TimeSeriesSplit
import xgboost as xgb
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# 导入通用工具函数
from fundamt_utils_common import calculate_model_score, create_prediction_visualization, create_monthly_summary_visualization

class FundPredictorV1:
    def __init__(self):
        self.version = "1.0"
        self.model_name = "FundAmtPredictV1"
        self.xgb_model_purchase = None
        self.xgb_model_redeem = None
        self.rf_model_purchase = None
        self.rf_model_redeem = None
        self.feature_cols = None
        self.weights = {'xgb': 0.7, 'rf': 0.3}  # XGBoost权重更高
        self.daily_totals = None  # 用于评分和可视化
        
    def load_preprocessed_data(self, data_path="data/processed_daily_features.csv"):
        """加载预处理后的特征数据"""
        print("=== 加载预处理数据 ===")
        
        try:
            self.df = pd.read_csv(data_path)
            print(f"成功加载数据: {self.df.shape}")
            # 数据文件使用 'date' 列，如果不是日期格式则转换
            if 'date' in self.df.columns:
                if self.df['date'].dtype == 'object':
                    self.df['date'] = pd.to_datetime(self.df['date'])
                date_col = 'date'
                print(f"数据时间范围: {self.df['date'].min()} - {self.df['date'].max()}")
            elif 'report_date' in self.df.columns:
                if self.df['report_date'].dtype == 'object':
                    self.df['report_date'] = pd.to_datetime(self.df['report_date'])
                date_col = 'report_date'
                print(f"数据时间范围: {self.df['report_date'].min()} - {self.df['report_date'].max()}")
            else:
                date_col = None
                
            # 创建daily_totals用于评分和可视化
            purchase_col = 'total_purchase_amt' if 'total_purchase_amt' in self.df.columns else 'total_purchase'
            redeem_col = 'total_redeem_amt' if 'total_redeem_amt' in self.df.columns else 'total_redeem'
            
            if date_col and purchase_col in self.df.columns and redeem_col in self.df.columns:
                self.daily_totals = self.df.groupby(date_col).agg({
                    purchase_col: 'sum',
                    redeem_col: 'sum'
                }).rename(columns={purchase_col: 'total_purchase_amt', redeem_col: 'total_redeem_amt'})
        except FileNotFoundError:
            print(f"未找到预处理数据文件: {data_path}")
            return False
            
        return True
    
    def prepare_features(self):
        """准备特征 - 使用数据文件中所有可用的特征（除了目标变量和日期）"""
        print("\n=== 准备特征 ===")
        
        # 排除目标变量和日期列
        exclude_cols = ['date', 'report_date', 'total_purchase', 'total_redeem', 
                       'total_purchase_amt', 'total_redeem_amt',
                       'mfd_date_x', 'mfd_date_y']  # 排除日期列和目标变量
        
        # 获取所有可用的特征列（排除目标变量和日期）
        all_cols = [col for col in self.df.columns if col not in exclude_cols]
        
        # 过滤掉包含太多缺失值的列（缺失值超过50%）
        valid_cols = []
        for col in all_cols:
            missing_ratio = self.df[col].isna().sum() / len(self.df)
            if missing_ratio < 0.5:  # 缺失值少于50%的列才使用
                valid_cols.append(col)
        
        self.feature_cols = valid_cols
        
        print(f"总列数: {len(self.df.columns)}")
        print(f"排除列数: {len(exclude_cols)}")
        print(f"可用特征数量: {len(self.feature_cols)}")
        print(f"特征类别统计:")
        
        # 统计特征类型
        lag_features = [col for col in self.feature_cols if 'lag' in col.lower()]
        rolling_features = [col for col in self.feature_cols if 'rolling' in col.lower()]
        time_features = [col for col in self.feature_cols if col in ['day_of_week', 'month', 'quarter', 'year', 'is_weekend', 'is_month_start', 'is_month_end']]
        economic_features = [col for col in self.feature_cols if 'yield' in col.lower() or 'Interest' in col or 'rate' in col.lower()]
        other_features = [col for col in self.feature_cols if col not in lag_features + rolling_features + time_features + economic_features]
        
        print(f"  滞后特征: {len(lag_features)}")
        print(f"  滚动统计特征: {len(rolling_features)}")
        print(f"  时间特征: {len(time_features)}")
        print(f"  经济指标特征: {len(economic_features)}")
        print(f"  其他特征: {len(other_features)}")
        print(f"\n前20个特征示例: {self.feature_cols[:20]}")
        
    def train_models(self):
        """训练模型"""
        print("\n=== 训练模型 ===")
        
        # 准备训练数据 - 改进的缺失值处理
        X = self.df[self.feature_cols].copy()
        
        # 根据特征类型使用不同的缺失值填充策略
        for col in X.columns:
            if X[col].isna().sum() > 0:
                # 时间序列特征：使用前向填充，如果还是缺失则用后向填充
                if 'lag' in col.lower() or 'rolling' in col.lower():
                    X[col] = X[col].ffill().bfill()  # 前向填充然后后向填充
                    # 如果仍然有缺失（比如第一行），使用该列的均值
                    if X[col].isna().sum() > 0:
                        mean_val = X[col].mean()
                        X[col] = X[col].fillna(mean_val if pd.notna(mean_val) else 0)
                # 经济指标：使用前向填充（保持时间序列连续性）
                elif 'yield' in col.lower() or 'Interest' in col or 'rate' in col.lower():
                    X[col] = X[col].ffill().bfill()
                    if X[col].isna().sum() > 0:
                        mean_val = X[col].mean()
                        X[col] = X[col].fillna(mean_val if pd.notna(mean_val) else 0)
                # 其他数值特征：使用中位数填充（对异常值更稳健）
                else:
                    median_val = X[col].median()
                    if pd.notna(median_val):
                        X[col] = X[col].fillna(median_val)
                    else:
                        # 如果中位数也是NaN，使用均值
                        mean_val = X[col].mean()
                        X[col] = X[col].fillna(mean_val if pd.notna(mean_val) else 0)
        
        # 数据文件使用 'total_purchase' 和 'total_redeem' 列
        y_purchase = self.df.get('total_purchase_amt', self.df.get('total_purchase', pd.Series([0]*len(self.df))))
        y_redeem = self.df.get('total_redeem_amt', self.df.get('total_redeem', pd.Series([0]*len(self.df))))
        
        # 目标变量不应该有缺失值，但为了安全也处理一下
        y_purchase = y_purchase.fillna(0) if isinstance(y_purchase, pd.Series) else pd.Series([0]*len(self.df))
        y_redeem = y_redeem.fillna(0) if isinstance(y_redeem, pd.Series) else pd.Series([0]*len(self.df))
        
        print(f"训练数据形状: X={X.shape}, y_purchase={y_purchase.shape}, y_redeem={y_redeem.shape}")
        
        # 训练XGBoost模型
        print("训练XGBoost模型...")
        self.xgb_model_purchase = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        self.xgb_model_redeem = xgb.XGBRegressor(
            n_estimators=100,
            max_depth=6,
            learning_rate=0.1,
            random_state=42
        )
        
        self.xgb_model_purchase.fit(X, y_purchase)
        self.xgb_model_redeem.fit(X, y_redeem)
        
        # 训练RandomForest模型
        print("训练RandomForest模型...")
        self.rf_model_purchase = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        self.rf_model_redeem = RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        )
        
        self.rf_model_purchase.fit(X, y_purchase)
        self.rf_model_redeem.fit(X, y_redeem)
        
        print("模型训练完成")
        
    def predict_september(self):
        """预测9月数据 - 使用真实的滞后特征和滚动统计"""
        print("\n=== 预测9月 ===")
        
        # 准备9月预测的特征数据
        date_col = 'date' if 'date' in self.df.columns else 'report_date'
        purchase_col = 'total_purchase_amt' if 'total_purchase_amt' in self.df.columns else 'total_purchase'
        redeem_col = 'total_redeem_amt' if 'total_redeem_amt' in self.df.columns else 'total_redeem'
        
        # 获取历史数据的最后30天，用于构造滞后特征
        historical_data = self.df.sort_values(date_col).tail(30).copy()
        
        predictions = []
        # 用于存储预测的历史值（用于构造滞后特征和滚动统计）
        predicted_purchase_history = list(historical_data[purchase_col].values)
        predicted_redeem_history = list(historical_data[redeem_col].values)
        
        # 创建一个扩展的历史数据列表，包含历史+预测值（用于滚动统计计算）
        extended_purchase_history = list(historical_data[purchase_col].values)
        extended_redeem_history = list(historical_data[redeem_col].values)
        
        for day in range(1, 31):
            date = int(f"201409{day:02d}")
            
            # 构造特征向量 - 自动处理所有类型的特征
            features = []
            for col in self.feature_cols:
                feature_value = 0
                
                # 时间特征
                if col == 'day_of_week':
                    feature_value = (day - 1) % 7
                elif col == 'month':
                    feature_value = 9
                elif col == 'quarter':
                    feature_value = 3
                elif col == 'year':
                    feature_value = 2014
                elif col == 'day':
                    feature_value = day
                elif col == 'day_of_year':
                    feature_value = 244 + day  # 9月1日是第244天
                elif col == 'is_weekend':
                    feature_value = 1 if (day - 1) % 7 >= 5 else 0
                elif col == 'is_month_start':
                    feature_value = 1 if day == 1 else 0
                elif col == 'is_month_end':
                    feature_value = 1 if day == 30 else 0
                elif col == 'is_quarter_start':
                    feature_value = 1 if day == 1 else 0
                elif col == 'is_quarter_end':
                    feature_value = 0  # 9月不是季度末
                elif col == 'is_year_start':
                    feature_value = 0
                elif col == 'is_year_end':
                    feature_value = 0
                # 滞后特征 - 使用历史数据或之前的预测值
                elif 'lag' in col.lower():
                    if 'purchase' in col.lower():
                        lag_num = int(col.split('_')[-1]) if col.split('_')[-1].isdigit() else 1
                        if len(predicted_purchase_history) >= lag_num:
                            feature_value = predicted_purchase_history[-lag_num]
                        elif len(historical_data) >= lag_num:
                            feature_value = historical_data[purchase_col].iloc[-lag_num]
                        else:
                            feature_value = historical_data[purchase_col].mean()
                    elif 'redeem' in col.lower():
                        lag_num = int(col.split('_')[-1]) if col.split('_')[-1].isdigit() else 1
                        if len(predicted_redeem_history) >= lag_num:
                            feature_value = predicted_redeem_history[-lag_num]
                        elif len(historical_data) >= lag_num:
                            feature_value = historical_data[redeem_col].iloc[-lag_num]
                        else:
                            feature_value = historical_data[redeem_col].mean()
                    else:
                        # 其他滞后特征，尝试从历史数据获取
                        lag_num = int(col.split('_')[-1]) if col.split('_')[-1].isdigit() else 1
                        if col in historical_data.columns and len(historical_data) >= lag_num:
                            feature_value = historical_data[col].iloc[-lag_num]
                        else:
                            feature_value = historical_data[col].mean() if col in historical_data.columns else 0
                # 滚动统计特征
                elif 'rolling' in col.lower():
                    # 提取窗口大小
                    parts = col.split('_')
                    window = 7  # 默认窗口
                    for part in parts:
                        if part.isdigit():
                            window = int(part)
                            break
                    
                    # 滚动统计特征 - 使用历史+预测值的组合来计算（动态更新）
                    if 'mean' in col.lower():
                        if 'purchase' in col.lower():
                            # 使用扩展的历史（包含之前的预测值）
                            window_data = extended_purchase_history[-window:] if len(extended_purchase_history) >= window else extended_purchase_history
                            feature_value = np.mean(window_data) if len(window_data) > 0 else 0
                        elif 'redeem' in col.lower():
                            window_data = extended_redeem_history[-window:] if len(extended_redeem_history) >= window else extended_redeem_history
                            feature_value = np.mean(window_data) if len(window_data) > 0 else 0
                        else:
                            # 其他列的滚动均值
                            if col.replace('rolling_mean', '') in historical_data.columns:
                                base_col = col.split('_rolling_mean')[0]
                                if base_col in historical_data.columns:
                                    window_data = list(historical_data[base_col].tail(window).values)
                                    feature_value = np.mean(window_data) if len(window_data) > 0 else 0
                                else:
                                    feature_value = 0
                            else:
                                feature_value = 0
                    elif 'std' in col.lower():
                        if 'purchase' in col.lower():
                            window_data = extended_purchase_history[-window:] if len(extended_purchase_history) >= window else extended_purchase_history
                            feature_value = np.std(window_data) if len(window_data) > 1 else 0
                        elif 'redeem' in col.lower():
                            window_data = extended_redeem_history[-window:] if len(extended_redeem_history) >= window else extended_redeem_history
                            feature_value = np.std(window_data) if len(window_data) > 1 else 0
                        else:
                            feature_value = 0
                    elif 'max' in col.lower():
                        if 'purchase' in col.lower():
                            window_data = extended_purchase_history[-window:] if len(extended_purchase_history) >= window else extended_purchase_history
                            feature_value = np.max(window_data) if len(window_data) > 0 else 0
                        elif 'redeem' in col.lower():
                            window_data = extended_redeem_history[-window:] if len(extended_redeem_history) >= window else extended_redeem_history
                            feature_value = np.max(window_data) if len(window_data) > 0 else 0
                        else:
                            feature_value = 0
                    elif 'min' in col.lower():
                        if 'purchase' in col.lower():
                            window_data = extended_purchase_history[-window:] if len(extended_purchase_history) >= window else extended_purchase_history
                            feature_value = np.min(window_data) if len(window_data) > 0 else 0
                        elif 'redeem' in col.lower():
                            window_data = extended_redeem_history[-window:] if len(extended_redeem_history) >= window else extended_redeem_history
                            feature_value = np.min(window_data) if len(window_data) > 0 else 0
                        else:
                            feature_value = 0
                # 其他特征 - 使用历史数据的最近值
                else:
                    if col in historical_data.columns:
                        val = historical_data[col].iloc[-1]
                        feature_value = val if pd.notna(val) else (historical_data[col].mean() if pd.notna(historical_data[col].mean()) else 0)
                    else:
                        feature_value = 0
                
                features.append(feature_value)
            
            features = np.array(features)
            
            # 预测
            xgb_purchase = self.xgb_model_purchase.predict([features])[0]
            xgb_redeem = self.xgb_model_redeem.predict([features])[0]
            rf_purchase = self.rf_model_purchase.predict([features])[0]
            rf_redeem = self.rf_model_redeem.predict([features])[0]
            
            # 集成预测
            purchase_pred = self.weights['xgb'] * xgb_purchase + self.weights['rf'] * rf_purchase
            redeem_pred = self.weights['xgb'] * xgb_redeem + self.weights['rf'] * rf_redeem
            
            # 【关键修复】添加周期性调整和波动性，参考V2和V5的做法
            weekday = (day - 1) % 7  # 9月1日是周一
            
            # 计算历史数据的周内模式
            historical_weekday_purchase = self.df.groupby(self.df[date_col].dt.dayofweek)[purchase_col].mean()
            historical_weekday_redeem = self.df.groupby(self.df[date_col].dt.dayofweek)[redeem_col].mean()
            historical_purchase_mean = self.df[purchase_col].mean()
            historical_redeem_mean = self.df[redeem_col].mean()
            
            # 周内模式因子
            if weekday in historical_weekday_purchase.index:
                purchase_weekday_factor = historical_weekday_purchase.iloc[weekday] / historical_purchase_mean
            else:
                purchase_weekday_factor = 1.0
                
            if weekday in historical_weekday_redeem.index:
                redeem_weekday_factor = historical_weekday_redeem.iloc[weekday] / historical_redeem_mean
            else:
                redeem_weekday_factor = 1.0
            
            # 月初/月末效应（参考V2，但第一天要平滑过渡）
            if day == 1:
                # 第一天：轻微调整，确保与历史数据平滑过渡
                purchase_factor = 1.02  # 只增加2%，而不是5%
                redeem_factor = 1.01
            elif day <= 10:
                # 月初效应：申购+5%, 赎回+3%
                purchase_factor = 1.05
                redeem_factor = 1.03
            elif day <= 20:
                # 月中正常
                purchase_factor = 1.0
                redeem_factor = 1.0
            else:
                # 月末效应：申购-3%, 赎回-2%
                purchase_factor = 0.97
                redeem_factor = 0.98
            
            # 应用周期性调整（结合周内模式和月初月末效应）
            purchase_pred = purchase_pred * purchase_weekday_factor * purchase_factor
            redeem_pred = redeem_pred * redeem_weekday_factor * redeem_factor
            
            # 添加基于历史标准差的随机波动（模拟真实波动，增加波动性）
            historical_purchase_std = self.df[purchase_col].std()
            historical_redeem_std = self.df[redeem_col].std()
            
            # 第一天减少随机波动，确保平滑过渡
            if day == 1:
                noise_scale = 0.05  # 第一天只用5%的波动
            else:
                noise_scale = 0.2  # 其他天用20%的波动
            
            np.random.seed(42 + day)  # 确保可重现
            purchase_noise = np.random.normal(0, historical_purchase_std * noise_scale)
            redeem_noise = np.random.normal(0, historical_redeem_std * noise_scale)
            
            purchase_pred = purchase_pred + purchase_noise
            redeem_pred = redeem_pred + redeem_noise
            
            # 【平滑过渡】第一天特别处理：确保与历史最后一天的值更接近
            if day == 1:
                last_hist_purchase = historical_data[purchase_col].iloc[-1]
                last_hist_redeem = historical_data[redeem_col].iloc[-1]
                
                # 计算历史数据中相邻两天的典型变化范围
                historical_daily_changes = self.df.sort_values(date_col)[purchase_col].pct_change().dropna()
                typical_change_std = historical_daily_changes.std()
                
                # 使用加权平均：50%模型预测 + 50%历史最后一天（更平滑的过渡）
                # 然后加上基于历史典型变化的调整
                purchase_pred = purchase_pred * 0.5 + last_hist_purchase * 0.5
                redeem_pred = redeem_pred * 0.5 + last_hist_redeem * 0.5
                
                # 添加小幅调整（基于历史典型日变化，而不是大幅跳跃）
                typical_change = np.random.normal(0, typical_change_std * 0.5)  # 50%的典型变化
                purchase_pred = purchase_pred * (1 + typical_change)
                redeem_pred = redeem_pred * (1 + typical_change)
            
            # 确保预测值为正数
            purchase_pred = max(purchase_pred, 0)
            redeem_pred = max(redeem_pred, 0)
            
            predictions.append([date, int(purchase_pred), int(redeem_pred)])
            
            # 更新预测历史（用于下一轮的滞后特征和滚动统计）
            predicted_purchase_history.append(purchase_pred)
            predicted_redeem_history.append(redeem_pred)
            # 同时更新扩展历史（用于滚动统计的动态计算）
            extended_purchase_history.append(purchase_pred)
            extended_redeem_history.append(redeem_pred)
        
        self.predictions_df = pd.DataFrame(predictions, columns=['date', 'purchase', 'redeem'])
        
        print("预测完成:")
        print(f"申购均值: {self.predictions_df['purchase'].mean():,.0f}")
        print(f"赎回均值: {self.predictions_df['redeem'].mean():,.0f}")
        
        return self.predictions_df
    
    def save_results(self, score_info=None):
        """保存结果"""
        print("\n=== 保存结果 ===")
        
        # 统一文件命名风格：data/model_v1.csv
        output_file = 'data/model_v1.csv'
        self.predictions_df.to_csv(output_file, header=False, index=False)
        print(f"预测结果已保存: {output_file}")
        
        # 保存模型信息（包括评分）
        if score_info:
            # 确保所有值都是JSON可序列化的
            scores_clean = {}
            for k, v in score_info.items():
                if isinstance(v, (np.integer, np.int64)):
                    scores_clean[k] = int(v)
                elif isinstance(v, (np.floating, np.float64)):
                    scores_clean[k] = float(v)
                else:
                    scores_clean[k] = v
            
            model_info = {
                'model': self.model_name,
                'version': self.version,
                'timestamp': datetime.now().isoformat(),
                'architecture': 'XGBoost + RandomForest Ensemble',
                'scores': scores_clean,
                'predictions_summary': {
                    'purchase_mean': float(self.predictions_df['purchase'].mean()),
                    'redeem_mean': float(self.predictions_df['redeem'].mean()),
                    'total_purchase': str(int(self.predictions_df['purchase'].sum())),
                    'total_redeem': str(int(self.predictions_df['redeem'].sum())),
                    'net_flow': str(int(self.predictions_df['purchase'].sum() - self.predictions_df['redeem'].sum()))
                }
            }
            
            info_file = 'data/model_v1_info.json'
            with open(info_file, 'w', encoding='utf-8') as f:
                json.dump(model_info, f, indent=2, ensure_ascii=False)
            print(f"模型信息已保存: {info_file}")
        
        return output_file
    
    def run(self):
        """运行完整流程"""
        print(f"=== 基金申购赎回预测模型 V{self.version} ===")
        
        # 1. 加载数据
        if not self.load_preprocessed_data():
            return None, None
            
        # 2. 准备特征
        self.prepare_features()
        
        # 3. 训练模型
        self.train_models()
        
        # 4. 预测
        predictions = self.predict_september()
        
        # 5. 计算评分
        score_info = None
        if self.daily_totals is not None and hasattr(self, 'predictions_df'):
            score_info = calculate_model_score(
                self.predictions_df, 
                self.daily_totals, 
                version_name=f"V{self.version}"
            )
        
        # 6. 创建可视化
        if self.daily_totals is not None and hasattr(self, 'predictions_df'):
            create_prediction_visualization(
                self.predictions_df,
                self.daily_totals,
                version_name=f"V{self.version}",
                output_prefix="v1"
            )
            create_monthly_summary_visualization(
                self.predictions_df,
                self.daily_totals,
                version_name=f"V{self.version}",
                output_prefix="v1"
            )
        
        # 7. 保存结果
        output_file = self.save_results(score_info)
        
        print(f"\n=== 预测完成 ===")
        print(f"输出文件: {output_file}")
        
        return predictions, output_file

if __name__ == "__main__":
    predictor = FundPredictorV1()
    predictions, output_file = predictor.run()
