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
import warnings
warnings.filterwarnings('ignore')

class FundPredictorV1:
    def __init__(self):
        self.version = "1.0"
        self.xgb_model_purchase = None
        self.xgb_model_redeem = None
        self.rf_model_purchase = None
        self.rf_model_redeem = None
        self.feature_cols = None
        self.weights = {'xgb': 0.7, 'rf': 0.3}  # XGBoost权重更高
        
    def load_preprocessed_data(self, data_path="../data/processed_daily_features.csv"):
        """加载预处理后的特征数据"""
        print("=== 加载预处理数据 ===")
        
        try:
            self.df = pd.read_csv(data_path)
            print(f"成功加载数据: {self.df.shape}")
            print(f"数据时间范围: {self.df['report_date'].min()} - {self.df['report_date'].max()}")
        except FileNotFoundError:
            print(f"未找到预处理数据文件: {data_path}")
            return False
            
        return True
    
    def prepare_features(self):
        """准备特征"""
        print("\n=== 准备特征 ===")
        
        # 定义特征列
        self.feature_cols = [
            'day_of_week', 'day_of_month', 'month', 'quarter',
            'purchase_lag1', 'purchase_lag7', 'purchase_lag30',
            'redeem_lag1', 'redeem_lag7', 'redeem_lag30',
            'purchase_ma7', 'purchase_ma30',
            'redeem_ma7', 'redeem_ma30',
            'purchase_std7', 'redeem_std7'
        ]
        
        # 检查特征列是否存在
        missing_cols = [col for col in self.feature_cols if col not in self.df.columns]
        if missing_cols:
            print(f"缺失特征列: {missing_cols}")
            # 使用可用的特征列
            self.feature_cols = [col for col in self.feature_cols if col in self.df.columns]
        
        print(f"使用特征: {self.feature_cols}")
        
    def train_models(self):
        """训练模型"""
        print("\n=== 训练模型 ===")
        
        # 准备训练数据
        X = self.df[self.feature_cols].fillna(0)
        y_purchase = self.df['total_purchase_amt'].fillna(0)
        y_redeem = self.df['total_redeem_amt'].fillna(0)
        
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
        """预测9月数据"""
        print("\n=== 预测9月 ===")
        
        # 准备9月预测的特征数据
        # 这里简化处理，实际应用中需要更复杂的特征工程
        last_date = self.df['report_date'].max()
        
        predictions = []
        for day in range(1, 31):
            date = int(f"201409{day:02d}")
            
            # 简化的特征构造
            features = np.zeros(len(self.feature_cols))
            features[0] = (day - 1) % 7  # day_of_week
            features[1] = day  # day_of_month
            features[2] = 9  # month
            features[3] = 3  # quarter
            
            # 使用历史均值作为滞后特征
            features[4:6] = self.df['total_purchase_amt'].tail(30).mean()  # purchase lags
            features[6:8] = self.df['total_redeem_amt'].tail(30).mean()  # redeem lags
            
            # 移动平均特征
            features[8:12] = self.df['total_purchase_amt'].tail(30).mean()  # MAs
            features[12:] = self.df['total_redeem_amt'].tail(30).mean()
            
            # 预测
            xgb_purchase = self.xgb_model_purchase.predict([features])[0]
            xgb_redeem = self.xgb_model_redeem.predict([features])[0]
            rf_purchase = self.rf_model_purchase.predict([features])[0]
            rf_redeem = self.rf_model_redeem.predict([features])[0]
            
            # 集成预测
            purchase_pred = self.weights['xgb'] * xgb_purchase + self.weights['rf'] * rf_purchase
            redeem_pred = self.weights['xgb'] * xgb_redeem + self.weights['rf'] * rf_redeem
            
            # 确保预测值为正数
            purchase_pred = max(purchase_pred, 0)
            redeem_pred = max(redeem_pred, 0)
            
            predictions.append([date, int(purchase_pred), int(redeem_pred)])
        
        self.predictions_df = pd.DataFrame(predictions, columns=['date', 'purchase', 'redeem'])
        
        print("预测完成:")
        print(f"申购均值: {self.predictions_df['purchase'].mean():,.0f}")
        print(f"赎回均值: {self.predictions_df['redeem'].mean():,.0f}")
        
        return self.predictions_df
    
    def save_results(self):
        """保存结果"""
        print("\n=== 保存结果 ===")
        
        output_file = '../data/fundamt_predict_model_v1.csv'
        self.predictions_df.to_csv(output_file, header=False, index=False)
        print(f"预测结果已保存: {output_file}")
        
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
        
        # 5. 保存结果
        output_file = self.save_results()
        
        print(f"\n=== 预测完成 ===")
        print(f"输出文件: {output_file}")
        
        return predictions, output_file

if __name__ == "__main__":
    predictor = FundPredictorV1()
    predictions, output_file = predictor.run()
