import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 梯度下降迭代 w 参数
def w_calc(x, y, alpha=0.0001, maxIter=200):
    w = np.asmatrix(np.random.randn(2, 1))   # 初始化 w
    for i in range(maxIter):
        dw = 2 * (x.T * x * w - x.T * y)
        w -= alpha * dw
    return w

# 准备训练数据
x, y, z = datasets.make_regression(100, 1, noise=2, coef=True)
print("x,y", x, y, z)

# 构造 x（加截距项）
x0 = np.array([1] * 100)
x = np.column_stack((x0, x))
x = np.asmatrix(x)
y = np.asmatrix(y).T

# 优化 w
w = w_calc(x, y)

# 利用优化后的参数画出拟合后的模型
print("w-", w)
w0 = w[0, 0]
w1 = w[1, 0]

plotx1 = np.arange(-7, 7, 0.01)
plotx2 = w0 + w1 * plotx1

plt.plot(plotx1, plotx2, c='r')
plt.scatter(x[:, 1].A, y.A)
plt.title("梯度下降模拟一元线性回归")
plt.show()