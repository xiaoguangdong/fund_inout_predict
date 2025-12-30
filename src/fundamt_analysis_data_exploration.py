import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class DataExploration:
    def __init__(self, data_path="/Users/sunny/SourceCode/fund_inout_predict/data/"):
        self.data_path = data_path
        self.user_balance = None
        self.user_profile = None
        self.yield_data = None
        self.shibor_data = None
        
    def load_data(self):
        """加载所有数据"""
        print("正在加载数据...")
        
        # 加载用户申购赎回数据
        self.user_balance = pd.read_csv(f"{self.data_path}user_balance_table.csv")
        print(f"用户申购赎回数据: {self.user_balance.shape}")
        
        # 加载用户信息数据
        self.user_profile = pd.read_csv(f"{self.data_path}user_profile_table.csv")
        print(f"用户信息数据: {self.user_profile.shape}")
        
        # 加载收益率数据
        self.yield_data = pd.read_csv(f"{self.data_path}mfd_day_share_interest.csv")
        print(f"收益率数据: {self.yield_data.shape}")
        
        # 加载银行间拆借利率数据
        self.shibor_data = pd.read_csv(f"{self.data_path}mfd_bank_shibor.csv")
        print(f"银行间拆借利率数据: {self.shibor_data.shape}")
        
        print("数据加载完成！")
        
    def analyze_user_balance(self):
        """分析用户申购赎回数据"""
        print("\n=== 用户申购赎回数据分析 ===")
        
        # 数据基本信息
        print("数据基本信息:")
        print(self.user_balance.info())
        print("\n数据统计描述:")
        print(self.user_balance.describe())
        
        # 日期范围
        self.user_balance['report_date'] = pd.to_datetime(self.user_balance['report_date'], format='%Y%m%d')
        print(f"\n数据日期范围: {self.user_balance['report_date'].min()} 到 {self.user_balance['report_date'].max()}")
        
        # 用户数量
        print(f"总用户数: {self.user_balance['user_id'].nunique()}")
        
        # 计算每日总申购和赎回
        daily_stats = self.user_balance.groupby('report_date').agg({
            'total_purchase_amt': 'sum',
            'total_redeem_amt': 'sum',
            'user_id': 'nunique'
        }).reset_index()
        
        daily_stats.columns = ['date', 'total_purchase', 'total_redeem', 'active_users']
        print(f"\n每日汇总数据形状: {daily_stats.shape}")
        
        return daily_stats
        
    def analyze_yield_data(self):
        """分析收益率数据"""
        print("\n=== 收益率数据分析 ===")
        
        self.yield_data['mfd_date'] = pd.to_datetime(self.yield_data['mfd_date'], format='%Y%m%d')
        print(f"收益率数据日期范围: {self.yield_data['mfd_date'].min()} 到 {self.yield_data['mfd_date'].max()}")
        print("\n收益率数据统计描述:")
        print(self.yield_data.describe())
        
        return self.yield_data
        
    def analyze_shibor_data(self):
        """分析银行间拆借利率数据"""
        print("\n=== 银行间拆借利率数据分析 ===")
        
        self.shibor_data['mfd_date'] = pd.to_datetime(self.shibor_data['mfd_date'], format='%Y%m%d')
        print(f"银行间拆借利率数据日期范围: {self.shibor_data['mfd_date'].min()} 到 {self.shibor_data['mfd_date'].max()}")
        print("\n银行间拆借利率数据统计描述:")
        print(self.shibor_data.describe())
        
        return self.shibor_data
        
    def merge_and_analyze(self, daily_stats):
        """合并数据并分析相关性"""
        print("\n=== 数据合并和相关性分析 ===")
        
        # 合并收益率数据
        merged_data = daily_stats.merge(
            self.yield_data[['mfd_date', 'mfd_daily_yield', 'mfd_7daily_yield']], 
            left_on='date', right_on='mfd_date', how='left'
        )
        
        # 合并银行间拆借利率数据
        merged_data = merged_data.merge(
            self.shibor_data, 
            left_on='date', right_on='mfd_date', how='left'
        )
        
        # 计算相关性
        numeric_cols = ['total_purchase', 'total_redeem', 'active_users', 
                       'mfd_daily_yield', 'mfd_7daily_yield',
                       'Interest_O_N', 'Interest_1_W', 'Interest_2_W', 
                       'Interest_1_M', 'Interest_3_M', 'Interest_6_M', 
                       'Interest_9_M', 'Interest_1_Y']
        
        correlation = merged_data[numeric_cols].corr()
        print("\n特征相关性矩阵:")
        print(correlation['total_purchase'].sort_values(ascending=False))
        print("\n赎回相关性矩阵:")
        print(correlation['total_redeem'].sort_values(ascending=False))
        
        return merged_data, correlation
        
    def analyze_user_patterns(self):
        """分析用户行为模式"""
        print("\n=== 用户行为模式分析 ===")
        
        # 用户活跃度分析
        user_activity = self.user_balance.groupby('user_id').size()
        print(f"用户平均活跃天数: {user_activity.mean():.2f}")
        print(f"用户活跃天数中位数: {user_activity.median():.2f}")
        
        # 用户交易行为分析
        user_stats = self.user_balance.groupby('user_id').agg({
            'total_purchase_amt': ['sum', 'mean', 'count'],
            'total_redeem_amt': ['sum', 'mean', 'count'],
            'tBalance': 'mean'
        }).reset_index()
        
        user_stats.columns = ['user_id', 'total_purchase', 'avg_purchase', 'purchase_count',
                             'total_redeem', 'avg_redeem', 'redeem_count', 'avg_balance']
        
        print("\n用户交易统计:")
        print(user_stats.describe())
        
        return user_stats
        
    def analyze_seasonality(self, daily_stats):
        """分析季节性和周期性"""
        print("\n=== 季节性和周期性分析 ===")
        
        # 添加时间特征
        daily_stats['day_of_week'] = daily_stats['date'].dt.dayofweek
        daily_stats['month'] = daily_stats['date'].dt.month
        daily_stats['day'] = daily_stats['date'].dt.day
        
        # 按星期几分析
        dow_stats = daily_stats.groupby('day_of_week')[['total_purchase', 'total_redeem']].mean()
        print("\n按星期几的平均交易量:")
        print(dow_stats)
        
        # 按月份分析
        month_stats = daily_stats.groupby('month')[['total_purchase', 'total_redeem']].mean()
        print("\n按月份的平均交易量:")
        print(month_stats)
        
        return daily_stats

def main():
    explorer = DataExploration()
    explorer.load_data()
    
    # 分析各个数据集
    daily_stats = explorer.analyze_user_balance()
    explorer.analyze_yield_data()
    explorer.analyze_shibor_data()
    
    # 合并数据并分析
    merged_data, correlation = explorer.merge_and_analyze(daily_stats)
    
    # 分析用户行为模式
    user_stats = explorer.analyze_user_patterns()
    
    # 分析季节性
    daily_stats_with_features = explorer.analyze_seasonality(daily_stats)
    
    print("\n=== 数据探索完成 ===")
    print("已生成完整的数据分析报告")

if __name__ == "__main__":
    main()