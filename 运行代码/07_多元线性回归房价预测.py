import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 读取 Boston 房价数据
data_url = "http://lib.stat.cmu.edu/datasets/boston"
raw_df = pd.read_csv(data_url, sep=r"\s+", skiprows=22, header=None)

X = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
y = raw_df.values[1::2, 2]

# 拆分数据集
x_train, x_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=128
)

print(x_train.shape, x_test.shape)

# 初始化模型
lr = LinearRegression()
lr.fit(x_train, y_train)

# 预测
y_predict = lr.predict(x_test)

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 可视化
plt.plot(range(x_test.shape[0]), y_test, color="red")
plt.plot(range(x_test.shape[0]), y_predict, color="green")
plt.legend(["原始值", "预测值"])
plt.title("多元线性回归房价预测")
plt.show()

# 显示系数
print(lr.coef_)