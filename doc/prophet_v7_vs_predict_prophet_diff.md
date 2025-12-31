# Prophet V7 vs predict_prophet.py 差异分析报告

## 执行摘要

通过对比分析发现，`predict_prophet.py` 的预测效果优于 `fundamt_predict_model_v7_prophet.py`，主要原因是：

1. **训练数据范围不同**（最关键因素）
2. **节假日窗口设置不同**
3. **预测方法不同**
4. **节假日列表差异**

---

## 详细差异分析

### 1. 训练数据范围差异 ⭐⭐⭐⭐⭐

#### predict_prophet.py
- **数据范围**: 2014-03-01 到 2014-08-31（184天）
- **申购均值**: 276,165,219
- **赎回均值**: 274,793,920

#### v7
- **数据范围**: 2013-07-01 到 2014-08-31（427天）
- **申购均值**: 216,840,945
- **赎回均值**: 170,300,463

#### 影响分析
- **数据量差异**: 243天（v7使用了更早期的数据）
- **均值差异**:
  - 申购均值差异: 59,324,274（21.5%）
  - 赎回均值差异: 104,493,458（38.1%）

**为什么这很重要？**
- 早期数据（2013年7月-2014年2月）的数据分布可能与最近6个月（2014年3-8月）不同
- 包含早期数据会稀释模型对最近趋势的学习
- Prophet 模型会学习到整体数据的平均值，而不是最近趋势
- 这导致预测结果偏向历史平均值，而不是最近的趋势

---

### 2. 节假日窗口设置差异 ⭐⭐⭐⭐

#### predict_prophet.py
```python
holidays = pd.DataFrame({
    'holiday': [...],
    'ds': [...],
    'lower_window': 0,  # 明确设置
    'upper_window': 0,  # 明确设置
})
```
- **效果**: 节假日效应只在当天生效，不会影响前后几天

#### v7
```python
holidays_df = pd.DataFrame(holidays_data, columns=['ds', 'holiday'])
# 没有设置 lower_window 和 upper_window
```
- **效果**: 使用 Prophet 默认值，可能会影响节假日前后几天

**为什么这很重要？**
- 明确的窗口设置可以精确控制节假日效应的影响范围
- 对于金融数据，通常节假日效应应该只在当天生效
- 默认窗口可能导致模型过度调整

---

### 3. 预测方法差异 ⭐⭐⭐

#### predict_prophet.py
```python
# 1. 创建包含历史+未来30天的数据框
future_purchase = m_purchase.make_future_dataframe(periods=30)
future_purchase = future_purchase[(future_purchase['ds'] >= '2014-03-01') &
                                   (future_purchase['ds'] <= '2014-09-30')]

# 2. 对完整数据框（包含历史）进行预测
forecast_purchase = m_purchase.predict(future_purchase)

# 3. 提取 9 月份的预测结果
pred_purchase = forecast_purchase[(forecast_purchase['ds'] >= '2014-09-01') &
                                  (forecast_purchase['ds'] <= '2014-09-30')]
```

**优势**:
- 预测时会考虑历史数据的连续性
- Prophet 可以更好地平滑过渡
- 预测值与前一个历史值更连续

#### v7
```python
# 直接创建未来30天的日期范围
future_dates = pd.date_range(start='2014-09-01', end='2014-09-30', freq='D')
future_purchase = pd.DataFrame({'ds': future_dates})

# 只对未来进行预测
purchase_forecast = self.prophet_purchase.predict(future_purchase)
```

**劣势**:
- 没有包含历史数据
- 可能导致预测值与最后一个历史值不够连续
- 时间序列的平滑性可能受影响

---

### 4. 节假日列表差异 ⭐⭐

#### predict_prophet.py
- **节假日数量**: 12个
- **包含**: 清明节(3天), 五一(3天), 端午(3天), 中秋(3天)
- **日期**: 都在训练期间或预测期间内

#### v7
- **节假日数量**: 19个
- **包含**: 清明节(3天), 五一(3天), 儿童节(3天), 中秋(3天), 国庆节(7天)
- **差异**:
  - 包含国庆节（2014-10-01 到 2014-10-07），但国庆节不在预测期间内
  - 儿童节 vs 端午节的命名不同，但日期相同

**影响**: 相对较小，但国庆节不在预测期间内，可能影响模型训练

---

## 代码差异对比

### 数据加载

**predict_prophet.py**:
```python
# 只保留 2014-03-01 到 2014-08-31 的数据
df_train = df[(df['report_date'] >= '2014-03-01') &
              (df['report_date'] <= '2014-08-31')]
daily = df_train.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum().reset_index()
```

**v7**:
```python
# 使用所有数据
self.df = pd.read_csv('data/user_balance_table.csv')
self.df['report_date'] = pd.to_datetime(self.df['report_date'], format='%Y%m%d')
self.daily_totals = self.df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
# 没有日期过滤
```

---

### 节假日设置

**predict_prophet.py**:
```python
holidays = pd.DataFrame({
    'holiday': ['qingming', 'qingming', 'qingming',
                'labour', 'labour', 'labour',
                'duanwu', 'duanwu', 'duanwu',
                'zhongqiu', 'zhongqiu', 'zhongqiu'],
    'ds': pd.to_datetime([...]),
    'lower_window': 0,  # 关键！
    'upper_window': 0,  # 关键！
})
```

**v7**:
```python
holidays_data = []
# ... 添加节假日数据
self.holidays_df = pd.DataFrame(holidays_data, columns=['ds', 'holiday'])
# 缺少 lower_window 和 upper_window
```

---

### 预测方法

**predict_prophet.py**:
```python
future_purchase = m_purchase.make_future_dataframe(periods=30)
future_purchase = future_purchase[(future_purchase['ds'] >= '2014-03-01') &
                                   (future_purchase['ds'] <= '2014-09-30')]
forecast_purchase = m_purchase.predict(future_purchase)
pred_purchase = forecast_purchase[(forecast_purchase['ds'] >= '2014-09-01') &
                                  (forecast_purchase['ds'] <= '2014-09-30')]
```

**v7**:
```python
future_dates = pd.date_range(start='2014-09-01', end='2014-09-30', freq='D')
future_purchase = pd.DataFrame({'ds': future_dates})
purchase_forecast = self.prophet_purchase.predict(future_purchase)
```

---

## 改进建议

### 优先级 1: 限制训练数据范围

修改 `load_and_preprocess_data()` 方法：

```python
def load_and_preprocess_data(self):
    """加载和预处理数据"""
    self.df = pd.read_csv('data/user_balance_table.csv')
    self.df['report_date'] = pd.to_datetime(self.df['report_date'], format='%Y%m%d')

    # 只保留 2014-03-01 到 2014-08-31 的数据
    self.df = self.df[(self.df['report_date'] >= '2014-03-01') &
                      (self.df['report_date'] <= '2014-08-31')]

    self.daily_totals = self.df.groupby('report_date')[['total_purchase_amt', 'total_redeem_amt']].sum()
    return self.daily_totals
```

### 优先级 2: 添加节假日窗口设置

修改 `create_holidays_dataframe()` 方法：

```python
def create_holidays_dataframe(self):
    """创建节假日数据框"""
    holidays_data = []
    # ... 添加节假日数据

    self.holidays_df = pd.DataFrame(holidays_data, columns=['ds', 'holiday'])
    self.holidays_df['ds'] = pd.to_datetime(self.holidays_df['ds'])

    # 添加窗口设置
    self.holidays_df['lower_window'] = 0
    self.holidays_df['upper_window'] = 0

    return self.holidays_df
```

### 优先级 3: 改进预测方法

修改 `generate_predictions()` 方法：

```python
def generate_predictions(self):
    """生成9月份预测"""
    # 使用 make_future_dataframe 创建包含历史的未来数据框
    future_purchase = self.prophet_purchase.make_future_dataframe(periods=30)
    future_purchase = future_purchase[(future_purchase['ds'] >= '2014-03-01') &
                                      (future_purchase['ds'] <= '2014-09-30')]

    future_redeem = self.prophet_redeem.make_future_dataframe(periods=30)
    future_redeem = future_redeem[(future_redeem['ds'] >= '2014-03-01') &
                                  (future_redeem['ds'] <= '2014-09-30')]

    # 对完整数据框进行预测
    purchase_forecast = self.prophet_purchase.predict(future_purchase)
    redeem_forecast = self.prophet_redeem.predict(future_redeem)

    # 提取 9 月份的预测结果
    pred_purchase = purchase_forecast[(purchase_forecast['ds'] >= '2014-09-01') &
                                      (purchase_forecast['ds'] <= '2014-09-30')]
    pred_redeem = redeem_forecast[(redeem_forecast['ds'] >= '2014-09-01') &
                                  (redeem_forecast['ds'] <= '2014-09-30')]

    # 整理预测结果
    predictions = []
    for i in range(len(pred_purchase)):
        date = pred_purchase.iloc[i]['ds']
        date_int = int(date.strftime('%Y%m%d'))
        purchase_pred = max(0, int(pred_purchase.iloc[i]['yhat']))
        redeem_pred = max(0, int(pred_redeem.iloc[i]['yhat']))
        predictions.append([date_int, purchase_pred, redeem_pred])

    self.predictions_df = pd.DataFrame(predictions, columns=['date', 'purchase', 'redeem'])
    return self.predictions_df
```

### 优先级 4: 清理节假日列表

移除国庆节（不在预测期间内）：

```python
def create_holidays_dataframe(self):
    """创建节假日数据框"""
    holidays_data = []

    # 清明节: 2014年4月5-7日
    for day in range(5, 8):
        holidays_data.append(['2014-04-{:02d}'.format(day), '清明节'])

    # 五一: 2014年5月1-3日
    for day in range(1, 4):
        holidays_data.append(['2014-05-{:02d}'.format(day), '五一节'])

    # 端午: 2014年5月31-6月2日（与 predict_prophet.py 保持一致）
    for day in [31]:
        holidays_data.append(['2014-05-{:02d}'.format(day), '端午节'])
    for day in range(1, 3):
        holidays_data.append(['2014-06-{:02d}'.format(day), '端午节'])

    # 中秋节: 2014年9月6-8日
    for day in range(6, 9):
        holidays_data.append(['2014-09-{:02d}'.format(day), '中秋节'])

    # 不包含国庆节（不在预测期间内）

    self.holidays_df = pd.DataFrame(holidays_data, columns=['ds', 'holiday'])
    self.holidays_df['ds'] = pd.to_datetime(self.holidays_df['ds'])
    self.holidays_df['lower_window'] = 0
    self.holidays_df['upper_window'] = 0

    return self.holidays_df
```

---

## 结论

`predict_prophet.py` 的预测效果更好，主要原因是：

1. **使用了更合适的训练数据范围**（最近6个月而不是全部历史数据）
2. **精确的节假日窗口设置**（只在当天生效）
3. **更好的预测方法**（包含历史数据保持连续性）

建议按照上述优先级修改 v7 版本，特别是**限制训练数据范围**这一最关键的因素。

