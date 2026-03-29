from sklearn import datasets
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 生成符合线性回归的数据
X, y = datasets.make_regression(100,1,noise=5)
print(X.shape) #(100, 1)

# 初始化模型
lr = LinearRegression()

# 缺少代码，划分数据集，测试集比例80%
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.8, random_state=42
)

# 拟合训练数据
lr.fit(X_train, y_train)

# 验证测试集
y_predict = lr.predict(X_test)

# 可视化
fig = plt.figure(figsize=(10,10))
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.scatter(X_test, y_test)
plt.plot(X_test, y_predict,c='r')
plt.show()