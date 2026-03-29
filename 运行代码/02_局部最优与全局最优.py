import matplotlib.pyplot as plt
import numpy as np

x = np.arange(-10,10,0.001)

#目标函数
def xx(x):
    #return x**2 + 4*x + 3
    return x*np.sin(x)

#目标函数梯度
def grad_1d(x):
    #return 2*x + 4
    return np.sin(x)+x*np.cos(x)

grad_cur = 0.1
precision = 0.000001
lr = 0.2
cur_x = -7

while np.abs(grad_cur)>precision:
    plt.scatter(cur_x, xx(cur_x))
    grad_cur = grad_1d(cur_x)
    cur_x = cur_x - grad_cur*lr
    print(cur_x,grad_cur)

plt.plot(x,xx(x))
plt.show()