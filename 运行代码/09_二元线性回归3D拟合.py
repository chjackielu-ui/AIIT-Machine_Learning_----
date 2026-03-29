import numpy as np
import matplotlib.pyplot as plt
from sklearn import datasets

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 显示中文
plt.rcParams['axes.unicode_minus'] = False  # 显示负号

# 梯度下降
def w_calc(x, y, alpha=0.0001, maxIter=2000):
    w = np.asmatrix(np.random.randn(3, 1))  # 初始化 w
    for i in range(maxIter):
        dw = 2 * (x.T * x * w - x.T * y)
        w -= alpha * dw
    return w

# 创建3D图
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')  

# 调整视角
ax.view_init(elev=10, azim=-10)

# 生成数据（2个特征）
x, y, z = datasets.make_regression(100, 2, noise=10, coef=True)
print("x,y", x, y, z)

# 绘制散点
ax.scatter(x[:, 0], x[:, 1], y, c='b')

# 构造矩阵（加截距项）
x0 = np.array([1] * 100)
x = np.column_stack((x0, x))
x = np.asmatrix(x)
y = np.asmatrix(y).T

# 求参数
w = w_calc(x, y)
print("w-", w)

# 解析参数
w0 = w[0, 0]
w1 = w[1, 0]
w2 = w[2, 0]

# 构造平面
plotx1 = np.arange(-7, 7, 1)
plotx2 = np.arange(-7, 7, 1)
plotx1, plotx2 = np.meshgrid(plotx1, plotx2)
plotx3 = w0 + w1 * plotx1 + w2 * plotx2

# 绘制拟合平面
ax.plot_surface(plotx1, plotx2, plotx3, cmap=plt.cm.summer)

# 标题
plt.title("二元线性回归3D拟合")

plt.show()