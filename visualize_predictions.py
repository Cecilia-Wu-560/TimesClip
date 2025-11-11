import numpy as np
import matplotlib.pyplot as plt

# 加载原始输入数据和预测结果
input_data = np.load('test_input.npy')
predictions = np.load('predictions.npy')

# 获取历史长度和预测长度
history_length = len(input_data)
prediction_length = predictions.shape[1]

# 创建时间轴
history_time = np.arange(history_length)
prediction_time = np.arange(history_length, history_length + prediction_length)

# 绘制图表
plt.figure(figsize=(12, 6))

# 绘制历史数据
plt.plot(history_time, input_data, label='Historical Data', color='blue')

# 绘制预测数据
plt.plot(prediction_time, predictions[0], label='Predictions', color='red', linestyle='--')

# 添加图例和标签
plt.xlabel('Time')
plt.ylabel('Value')
plt.title('Time Series Prediction Results')
plt.legend()
plt.grid(True, alpha=0.3)

# 保存图像
plt.tight_layout()
plt.savefig('prediction_results.png')
print("Prediction visualization saved to prediction_results.png")

# 显示统计信息
print(f"History length: {history_length}")
print(f"Prediction length: {prediction_length}")
print(f"Input data range: [{np.min(input_data):.3f}, {np.max(input_data):.3f}]")
print(f"Prediction range: [{np.min(predictions[0]):.3f}, {np.max(predictions[0]):.3f}]")