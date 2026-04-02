#导入通用库
import numpy as np
#导入通用库
import pandas as pd
#导入通用库
import matplotlib.pyplot as plt
#导入模型库
from sklearn.linear_model import LogisticRegression
#导入切片模型
from sklearn.model_selection import train_test_split

from sklearn.metrics import accuracy_score  #解释：这句话的作用
#accuracy_score 用来计算模型预测的准确率
#在本实验中，它用于评价手动实现的逻辑回归模型和scikit-learn逻辑回归模型的分类效果。

# 设置随机种子以确保结果可重复
np.random.seed(42)

# 生成模拟数据集
n_samples = 100
study_hours = np.random.uniform(1, 10, n_samples)  # 学习时间：1-10小时
exam_scores = np.random.uniform(20, 100, n_samples)  # 考试分数：20-100分
labels = (exam_scores >= 60).astype(int)  # 及格（1）或不及格（0）

# 创建数据框
data = pd.DataFrame({
    'Study_Hours': study_hours,
    'Exam_Scores': exam_scores,
    'Pass': labels
})
print("数据预览：")
print(data.head())

# 定义 sigmoid 函数
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


# 手动实现逻辑回归（梯度下降）
def manual_logistic_regression(X, y, learning_rate=0.01, epochs=1000): #设置参数，查看实验结果
    # 初始化参数：w（权重向量）和 b（偏置）
    w = np.zeros(X.shape[1])  # 两个特征对应两个权重
    b = 0.0
    n = len(y)
    
    # 梯度下降
    for _ in range(epochs):
        # 前向传播
        z = np.dot(X, w) + b
        y_pred = sigmoid(z)
        
        # 计算梯度
        dw = (1/n) * np.dot(X.T, (y_pred - y))  # 权重梯度
        db = (1/n) * np.sum(y_pred - y)         # 偏置梯度
        
        # 更新参数
        w -= learning_rate * dw
        b -= learning_rate * db
    
    return w, b

# 数据准备
X = data[['Study_Hours', 'Exam_Scores']].values
y = data['Pass'].values

# 训练手动实现的模型
w, b = manual_logistic_regression(X, y)
print(f"\n手动实现模型参数：w = {w.round(2)}, b = {b:.2f}")

# 手动模型预测
z_manual = np.dot(X, w) + b
y_pred_manual = sigmoid(z_manual)
y_pred_class_manual = (y_pred_manual >= 0.5).astype(int)
accuracy_manual = accuracy_score(y, y_pred_class_manual)
print(f"手动实现模型准确度：{accuracy_manual:.2f}")

# 使用 scikit-learn 实现逻辑回归
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
model = LogisticRegression(max_iter=1000)
#补充代码
model.fit(X_train, y_train)
#补充代码
y_pred_sklearn = model.predict(X_test)

accuracy_sklearn = accuracy_score(y_test, y_pred_sklearn)
print(f"scikit-learn 模型参数：w = {model.coef_[0].round(2)}, b = {model.intercept_[0]:.2f}")
print(f"scikit-learn 模型准确度：{accuracy_sklearn:.2f}")

# 可视化 sigmoid 函数和数据
plt.figure(figsize=(10, 6))
plt.scatter(X[:, 0], X[:, 1], c=y, cmap='bwr', label='Data Points', edgecolors='k')

# 绘制手动实现的决策边界（w1*x1 + w2*x2 + b = 0）
x1_range = np.linspace(1, 10, 100)
x2_boundary = -(w[0] * x1_range + b) / w[1]
plt.plot(x1_range, x2_boundary, 'g-', label='Manual Decision Boundary')

plt.xlabel('Study Hours')
plt.ylabel('Exam Scores')
plt.title('Logistic Regression with Sigmoid and Gradient Descent')
plt.legend()
plt.grid(True)
plt.show()

