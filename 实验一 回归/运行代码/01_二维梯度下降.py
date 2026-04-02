import matplotlib.pyplot as plt
import numpy as np

#生成一组试验 X 数据
x = np.arange(-200,200,0.001)
print(x)

#预先定义目标函数
def xx(x):
    return x**2 + 4*x + 3

#目标函数梯度
def grad_1d(x):
    return 2*x + 4

# 定义当前梯度数值
grad_cur = 0.1

#预先定义计算精度，算法终止距离
precision = 0.000001

#预先定义步长，每一次前进的步伐
lr = 0.04

#任意选取函数初始点
cur_x = 180

#开始梯度计算
while np.abs(grad_cur)>=precision:
    plt.scatter(cur_x, xx(cur_x))
    grad_cur = grad_1d(cur_x)
    #用步长乘以损失函数的梯度，得到当前位置下降的距离
    cur_x = cur_x - grad_cur*lr
    print(cur_x)

#对结果进行可视化
print(cur_x)
plt.plot(x,xx(x))
plt.show()