import pandas as pd
from prophet import Prophet
import matplotlib.pyplot as plt

# 读取数据
df = pd.read_csv('data/user_balance_table.csv', encoding='utf-8')
df['report_date'] = pd.to_datetime(df['report_date'], format='%Y%m%d')

# 只保留 2014-03-01 到 2014-08-31 的数据
df_train = df[(df['report_date'] >= '2014-03-01') & (df['report_date'] <= '2014-08-31')]

# 按天聚合
daily = df_train.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()

# 设置节假日
holidays = pd.DataFrame({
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

# 申购金额建模与预测
df_purchase = daily[['report_date', 'total_purchase_amt']].rename(columns={'report_date': 'ds', 'total_purchase_amt': 'y'})
m_purchase = Prophet(holidays=holidays, yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
m_purchase.fit(df_purchase)
future_purchase = m_purchase.make_future_dataframe(periods=30)
future_purchase = future_purchase[(future_purchase['ds'] >= '2014-03-01') & (future_purchase['ds'] <= '2014-09-30')]
forecast_purchase = m_purchase.predict(future_purchase)

# 赎回金额建模与预测
df_redeem = daily[['report_date', 'total_redeem_amt']].rename(columns={'report_date': 'ds', 'total_redeem_amt': 'y'})
m_redeem = Prophet(holidays=holidays, yearly_seasonality=False, weekly_seasonality=True, daily_seasonality=False)
m_redeem.fit(df_redeem)
future_redeem = m_redeem.make_future_dataframe(periods=30)
future_redeem = future_redeem[(future_redeem['ds'] >= '2014-03-01') & (future_redeem['ds'] <= '2014-09-30')]
forecast_redeem = m_redeem.predict(future_redeem)

# 只保留 2014-09-01 到 2014-09-30 的预测结果
pred_purchase = forecast_purchase[(forecast_purchase['ds'] >= '2014-09-01') & (forecast_purchase['ds'] <= '2014-09-30')][['ds', 'yhat']]
pred_redeem = forecast_redeem[(forecast_redeem['ds'] >= '2014-09-01') & (forecast_redeem['ds'] <= '2014-09-30')][['ds', 'yhat']]

# 合并结果
result = pd.DataFrame({
    'report_date': pred_purchase['ds'].dt.strftime('%Y%m%d'),
    'purchase': pred_purchase['yhat'].values,
    'redeem': pred_redeem['yhat'].values
})

# 写入csv
result.to_csv('data/prophet_forecast_201409.csv', index=False, encoding='utf-8-sig')
print('预测结果已保存到 prophet_forecast_201409.csv')

# ================= 可视化部分 =================
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# 真实值（2014-03-01到2014-08-31）
true_dates = daily['report_date']
true_purchase = daily['total_purchase_amt']
true_redeem = daily['total_redeem_amt']

# Prophet预测值（2014-03-01到2014-09-30）
all_pred_purchase = forecast_purchase[['ds', 'yhat']]
all_pred_redeem = forecast_redeem[['ds', 'yhat']]

# 2014-09-01到2014-09-30的预测区间
pred_09 = all_pred_purchase[(all_pred_purchase['ds'] >= '2014-09-01') & (all_pred_purchase['ds'] <= '2014-09-30')]
redeem_09 = all_pred_redeem[(all_pred_redeem['ds'] >= '2014-09-01') & (all_pred_redeem['ds'] <= '2014-09-30')]

plt.figure(figsize=(16, 7))
# 申购金额
plt.plot(true_dates, true_purchase, label='申购金额-真实', color='blue')
plt.plot(all_pred_purchase['ds'], all_pred_purchase['yhat'], label='申购金额-Prophet预测', color='blue', linestyle=':')
plt.plot(pred_09['ds'], pred_09['yhat'], label='申购金额-2014-09预测', color='blue', linestyle='--')
# 赎回金额
plt.plot(true_dates, true_redeem, label='赎回金额-真实', color='orange')
plt.plot(all_pred_redeem['ds'], all_pred_redeem['yhat'], label='赎回金额-Prophet预测', color='orange', linestyle=':')
plt.plot(redeem_09['ds'], redeem_09['yhat'], label='赎回金额-2014-09预测', color='orange', linestyle='--')

plt.xlabel('日期')
plt.ylabel('金额')
plt.title('2014-03-01到2014-09-30申购与赎回金额（Prophet预测）')
plt.legend()
plt.xticks(rotation=45)
plt.xlim([pd.to_datetime('2014-03-01'), pd.to_datetime('2014-09-30')])
plt.tight_layout()
plt.show() 