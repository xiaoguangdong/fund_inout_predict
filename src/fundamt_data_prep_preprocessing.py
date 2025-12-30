import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import TimeSeriesSplit
import warnings
warnings.filterwarnings('ignore')

class DataPreprocessor:
    def __init__(self, data_path="/Users/sunny/SourceCode/fund_inout_predict/data/"):
        self.data_path = data_path
        self.scaler = StandardScaler()
        self.feature_columns = None
        
    def load_and_prepare_data(self):
        """加载和准备数据"""
        print("正在加载和准备数据...")
        
        # 加载数据
        user_balance = pd.read_csv(f"{self.data_path}user_balance_table.csv")
        user_profile = pd.read_csv(f"{self.data_path}user_profile_table.csv")
        yield_data = pd.read_csv(f"{self.data_path}mfd_day_share_interest.csv")
        shibor_data = pd.read_csv(f"{self.data_path}mfd_bank_shibor.csv")
        
        # 转换日期格式
        user_balance['report_date'] = pd.to_datetime(user_balance['report_date'], format='%Y%m%d')
        yield_data['mfd_date'] = pd.to_datetime(yield_data['mfd_date'], format='%Y%m%d')
        shibor_data['mfd_date'] = pd.to_datetime(shibor_data['mfd_date'], format='%Y%m%d')
        
        return user_balance, user_profile, yield_data, shibor_data
        
    def create_daily_features(self, user_balance, yield_data, shibor_data):
        """创建日级别的特征"""
        print("正在创建日级别特征...")
        
        # 按日期汇总用户交易数据
        daily_features = user_balance.groupby('report_date').agg({
            'total_purchase_amt': 'sum',
            'total_redeem_amt': 'sum',
            'direct_purchase_amt': 'sum',
            'purchase_bank_amt': 'sum',
            'consume_amt': 'sum',
            'transfer_amt': 'sum',
            'share_amt': 'sum',
            'tBalance': 'sum',
            'user_id': 'nunique'  # 活跃用户数
        }).reset_index()
        
        daily_features.columns = ['date', 'total_purchase', 'total_redeem', 
                                 'direct_purchase', 'purchase_bank', 'consume', 
                                 'transfer', 'share_amt', 'total_balance', 'active_users']
        
        # 合并收益率数据
        daily_features = daily_features.merge(
            yield_data[['mfd_date', 'mfd_daily_yield', 'mfd_7daily_yield']], 
            left_on='date', right_on='mfd_date', how='left'
        )
        
        # 合并银行间拆借利率数据
        daily_features = daily_features.merge(
            shibor_data, left_on='date', right_on='mfd_date', how='left'
        )
        
        # 删除重复的日期列（如果存在）
        if 'mfd_date' in daily_features.columns:
            daily_features = daily_features.drop(['mfd_date'], axis=1)
        
        print(f"日级别特征数据形状: {daily_features.shape}")
        return daily_features
        
    def create_time_features(self, df):
        """创建时间特征"""
        print("正在创建时间特征...")
        
        # 基本时间特征
        df['year'] = df['date'].dt.year
        df['month'] = df['date'].dt.month
        df['day'] = df['date'].dt.day
        df['day_of_week'] = df['date'].dt.dayofweek  # 0=Monday, 6=Sunday
        df['day_of_year'] = df['date'].dt.dayofyear
        df['quarter'] = df['date'].dt.quarter
        
        # 是否周末
        df['is_weekend'] = (df['day_of_week'] >= 5).astype(int)
        
        # 月初月末
        df['is_month_start'] = df['date'].dt.is_month_start.astype(int)
        df['is_month_end'] = df['date'].dt.is_month_end.astype(int)
        
        # 季度初末
        df['is_quarter_start'] = df['date'].dt.is_quarter_start.astype(int)
        df['is_quarter_end'] = df['date'].dt.is_quarter_end.astype(int)
        
        # 年初年末
        df['is_year_start'] = df['date'].dt.is_year_start.astype(int)
        df['is_year_end'] = df['date'].dt.is_year_end.astype(int)
        
        print("时间特征创建完成")
        return df
        
    def create_lag_features(self, df, target_cols=['total_purchase', 'total_redeem'], 
                           lags=[1, 2, 3, 7, 14, 30]):
        """创建滞后特征"""
        print("正在创建滞后特征...")
        
        for col in target_cols:
            for lag in lags:
                df[f'{col}_lag_{lag}'] = df[col].shift(lag)
                
        print("滞后特征创建完成")
        return df
        
    def create_rolling_features(self, df, target_cols=['total_purchase', 'total_redeem'], 
                               windows=[3, 7, 14, 30]):
        """创建滚动窗口特征"""
        print("正在创建滚动窗口特征...")
        
        for col in target_cols:
            for window in windows:
                # 滚动均值
                df[f'{col}_rolling_mean_{window}'] = df[col].rolling(window=window).mean()
                # 滚动标准差
                df[f'{col}_rolling_std_{window}'] = df[col].rolling(window=window).std()
                # 滚动最大值
                df[f'{col}_rolling_max_{window}'] = df[col].rolling(window=window).max()
                # 滚动最小值
                df[f'{col}_rolling_min_{window}'] = df[col].rolling(window=window).min()
                
        print("滚动窗口特征创建完成")
        return df
        
    def create_economic_features(self, df):
        """创建经济指标特征"""
        print("正在创建经济指标特征...")
        
        # 收益率变化
        df['yield_change'] = df['mfd_daily_yield'].diff()
        df['yield_7_change'] = df['mfd_7daily_yield'].diff()
        
        # 银行间拆借利率变化
        rate_cols = ['Interest_O_N', 'Interest_1_W', 'Interest_2_W', 'Interest_1_M', 
                    'Interest_3_M', 'Interest_6_M', 'Interest_9_M', 'Interest_1_Y']
        
        for col in rate_cols:
            if col in df.columns:
                df[f'{col}_change'] = df[col].diff()
                
        # 利率期限结构特征
        if 'Interest_1_M' in df.columns and 'Interest_1_Y' in df.columns:
            df['rate_spread_1M_1Y'] = df['Interest_1_Y'] - df['Interest_1_M']
        if 'Interest_O_N' in df.columns and 'Interest_1_Y' in df.columns:
            df['rate_spread_O_N_1Y'] = df['Interest_1_Y'] - df['Interest_O_N']
            
        print("经济指标特征创建完成")
        return df
        
    def create_user_behavior_features(self, user_balance, daily_features):
        """创建用户行为特征"""
        print("正在创建用户行为特征...")
        
        # 计算每个用户的交易频率和平均交易量
        user_stats = user_balance.groupby('user_id').agg({
            'total_purchase_amt': ['mean', 'std', 'count'],
            'total_redeem_amt': ['mean', 'std', 'count'],
            'report_date': ['min', 'max']
        }).reset_index()
        
        user_stats.columns = ['user_id', 'avg_purchase', 'std_purchase', 'purchase_count',
                             'avg_redeem', 'std_redeem', 'redeem_count', 'first_date', 'last_date']
        
        # 计算用户活跃天数
        user_stats['active_days'] = (user_stats['last_date'] - user_stats['first_date']).dt.days + 1
        user_stats['purchase_frequency'] = user_stats['purchase_count'] / user_stats['active_days']
        user_stats['redeem_frequency'] = user_stats['redeem_count'] / user_stats['active_days']
        
        # 用户分类
        user_stats['is_high_value_user'] = (user_stats['avg_purchase'] > user_stats['avg_purchase'].quantile(0.8)).astype(int)
        user_stats['is_frequent_user'] = (user_stats['purchase_frequency'] > user_stats['purchase_frequency'].quantile(0.8)).astype(int)
        
        print("用户行为特征创建完成")
        return user_stats
        
    def fill_missing_values(self, df):
        """填充缺失值"""
        print("正在填充缺失值...")
        
        # 前向填充
        numeric_columns = df.select_dtypes(include=[np.number]).columns
        df[numeric_columns] = df[numeric_columns].fillna(method='ffill')
        
        # 后向填充（针对开头缺失值）
        df[numeric_columns] = df[numeric_columns].fillna(method='bfill')
        
        # 剩余缺失值用中位数填充
        for col in numeric_columns:
            if df[col].isnull().sum() > 0:
                df[col] = df[col].fillna(df[col].median())
                
        print("缺失值填充完成")
        return df
        
    def prepare_train_test_split(self, df, target_cols=['total_purchase', 'total_redeem'], 
                                test_start_date='2014-07-01'):
        """准备训练测试集分割"""
        print("正在准备训练测试集分割...")
        
        # 转换日期字符串为datetime
        test_start = pd.to_datetime(test_start_date)
        
        # 分割数据
        train_data = df[df['date'] < test_start].copy()
        test_data = df[df['date'] >= test_start].copy()
        
        print(f"训练集大小: {len(train_data)} 天")
        print(f"测试集大小: {len(test_data)} 天")
        
        # 准备特征和目标变量
        feature_cols = [col for col in df.columns if col not in target_cols + ['date']]
        
        # 只选择数值型特征进行标准化
        numeric_feature_cols = []
        for col in feature_cols:
            if df[col].dtype in ['int64', 'float64', 'int32', 'float32']:
                numeric_feature_cols.append(col)
        
        X_train = train_data[numeric_feature_cols]
        y_train = train_data[target_cols]
        X_test = test_data[numeric_feature_cols]
        y_test = test_data[target_cols]
        
        print(f"数值特征数量: {len(numeric_feature_cols)}")
        print(f"目标变量: {target_cols}")
        
        return X_train, y_train, X_test, y_test, train_data, test_data, numeric_feature_cols
        
    def scale_features(self, X_train, X_test):
        """特征标准化"""
        print("正在标准化特征...")
        
        # 拟合标准化器
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        print("特征标准化完成")
        return X_train_scaled, X_test_scaled
        
    def get_prediction_dates(self, start_date='2014-09-01', end_date='2014-09-30'):
        """获取需要预测的日期"""
        start = pd.to_datetime(start_date)
        end = pd.to_datetime(end_date)
        prediction_dates = pd.date_range(start=start, end=end, freq='D')
        
        print(f"预测日期范围: {start_date} 到 {end_date}")
        print(f"预测天数: {len(prediction_dates)} 天")
        
        return prediction_dates

def main():
    preprocessor = DataPreprocessor()
    
    # 加载数据
    user_balance, user_profile, yield_data, shibor_data = preprocessor.load_and_prepare_data()
    
    # 创建日级别特征
    daily_features = preprocessor.create_daily_features(user_balance, yield_data, shibor_data)
    
    # 创建时间特征
    daily_features = preprocessor.create_time_features(daily_features)
    
    # 创建滞后特征
    daily_features = preprocessor.create_lag_features(daily_features)
    
    # 创建滚动窗口特征
    daily_features = preprocessor.create_rolling_features(daily_features)
    
    # 创建经济指标特征
    daily_features = preprocessor.create_economic_features(daily_features)
    
    # 填充缺失值
    daily_features = preprocessor.fill_missing_values(daily_features)
    
    # 准备训练测试集
    X_train, y_train, X_test, y_test, train_data, test_data, feature_cols = preprocessor.prepare_train_test_split(daily_features)
    
    # 标准化特征
    X_train_scaled, X_test_scaled = preprocessor.scale_features(X_train, X_test)
    
    # 保存预处理后的数据
    daily_features.to_csv('/Users/sunny/SourceCode/fund_inout_predict/data/processed_daily_features.csv', index=False)
    
    print("\n=== 数据预处理完成 ===")
    print(f"总特征数: {len(feature_cols)}")
    print(f"训练集形状: {X_train_scaled.shape}")
    print(f"测试集形状: {X_test_scaled.shape}")
    print("预处理后的数据已保存到 processed_daily_features.csv")

if __name__ == "__main__":
    main()