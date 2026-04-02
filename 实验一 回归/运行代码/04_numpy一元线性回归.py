import numpy as np
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

#生成变量 X
np.random.seed(0)
X = np.random.rand(100, 1)*10  #X 值在 0 到 10 之间

#生成变量 y
y = 3*X.squeeze()+ 2 + np.random.randn(100)*0.5

#显示 X，y
plt.scatter(X, y, color='blue')
plt.xlabel('X')
plt.ylabel('y')
plt.title('一元线性回归数据点')
plt.show()

#添加截距项
X_b = np.c_[np.ones((100, 1)), X]

#使用正规方程求解参数
theta_best = np.linalg.inv(X_b.T.dot(X_b)).dot(X_b.T).dot(y)

#输出参数
print('最佳参数: ', theta_best)

#使用最佳参数进行预测
y_predict = X_b.dot(theta_best)

#绘制回归线
plt.scatter(X, y, color='blue')
plt.plot(X, y_predict, color='red', linewidth=2)
plt.xlabel('X')
plt.ylabel('y')
plt.title('一元线性回归线')
plt.show()