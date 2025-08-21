import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, r2_score

# 模拟真实值和预测值
y_true = np.array([100, 200, 300, 400, 500])
y_pred = np.array([110, 190, 310, 390, 480])

# 计算误差指标
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

# 绘制散点图
plt.figure(figsize=(8, 8))
plt.scatter(y_true, y_pred, color='blue', label='Predictions')
plt.plot([y_true.min(), y_true.max()], [y_true.min(), y_true.max()], 'r--', label='Ideal Line (y=x)')
plt.xlabel('Measured Yield (Actual)')
plt.ylabel('Predicted Yield')
plt.title(f'Prediction vs. Measurement\nRMSE: {rmse:.2f}, R^2: {r2:.2f}')
plt.legend()
plt.grid(True)
plt.show()
