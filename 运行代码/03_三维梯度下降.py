import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import numpy as np

#生成两个维度上的基础数据
x = np.arange(-500,500,0.1)
y = np.arange(-500,500,0.1)

#转为二维数据
x, y = np.meshgrid(x, y)

#目标函数
def zz(x,y):
    return x**2 + 4*x + y**2 + 6*y + 3

#目标函数梯度
def grad_x(x):
    return 2*x + 4

def grad_y(y):
    return 2*y+6

#定义 x 方向、y 方向梯度初始值
gd_x = gd_y = 0.1

#定义计算精度
precision = 0.000001

#定义步长
lr = 0.04

#定义初始 x,y 值
cur_x = 480
cur_y = 490

#3d
fig = plt.figure()
ax = Axes3D(fig,auto_add_to_figure=False)
fig.add_axes(ax)

#调整三维坐标视角
ax.view_init(elev=60,azim=-20)

while np.abs(gd_x)>=precision and np.abs(gd_y)>=precision:
    #绘制点
    ax.scatter(cur_x,cur_y,zz(cur_x,cur_y),c='b')
    #计算当前点梯度
    gd_x = grad_x(cur_x)
    gd_y = grad_y(cur_y)
    #迭代 x,y
    cur_x = cur_x - gd_x*lr
    cur_y = cur_y - gd_y*lr
    print(cur_x,cur_y,gd_x,gd_y)

#绘制 zz 函数曲面
ax.plot_surface(x,y,zz(x,y),cmap=plt.cm.summer)

plt.show()