import numpy as np
import os
import matplotlib.pyplot as plt
from PIL import Image
#1.读入数据
def load_mnist(path,kind='train'):
    labels_path = os.path.join(path, f'{kind}-labels-idx1-ubyte')
    images_path = os.path.join(path, f'{kind}-images-idx3-ubyte')
    with open(labels_path, 'rb') as lbpath:
        labels = np.frombuffer(lbpath.read(), dtype=np.uint8, offset=8)
    with open(images_path, 'rb') as imgpath:
        images = np.frombuffer(imgpath.read(), dtype=np.uint8, offset=16).reshape(len(labels), 784)
    return images, labels
#2.把数据带入
X_train, y_train = load_mnist('./mnist',kind='train')
X_test, y_test = load_mnist('./mnist',kind='t10k')
X_train = X_train.astype(np.float32) / 255.0#“归一化”让数字变小，使得后面不会出现数值溢出
X_test = X_test.astype(np.float32) / 255.0
#3.定义网络，权重，偏置
layer_sizes = [784, 128, 64, 10]
def he_init(shape):
    return np.random.randn(*shape) * np.sqrt(2.0 / shape[0])#我通过把权重的方差放大2倍，从而抵消了 ReLU 砍掉一半（0.5）的梯度，除60000是为了减小方差太大从而导致数值溢出
params = {}
for i in range(len(layer_sizes) - 1):
    params[f'W{i + 1}'] = he_init((layer_sizes[i], layer_sizes[i + 1]))
    params[f'b{i + 1}'] = np.zeros((1, layer_sizes[i + 1]))
#4.确定好ReLU，softmax,损失函数，向前传播，反向传播
def relu(Z): return np.maximum(0, Z)
def relu_derivative(Z): return (Z > 0).astype(np.float32)
def softmax(Z):
    Z = Z - np.max(Z, axis=1, keepdims=True)
    expZ = np.exp(Z)
    return expZ / np.sum(expZ, axis=1, keepdims=True)
def forward_pass(X, params):
    cache = {'A0': X}
    Z1 = X @ params['W1'] + params['b1']
    A1 = relu(Z1)
    cache['Z1'], cache['A1'] = Z1, A1
    Z2 = A1 @ params['W2'] + params['b2']
    A2 = relu(Z2)
    cache['Z2'], cache['A2'] = Z2, A2
    Z3 = A2 @ params['W3'] + params['b3']
    A3 =softmax(Z3)
    cache['Z3'], cache['A3'] = Z3, A3
    return A3, cache
def backward_pass(X, y_onehot, params, cache):
    m = X.shape[0]
    grads = {}
    dZ3 = (cache['A3'] - y_onehot) / m
    grads['W3'] = cache['A2'].T @ dZ3
    grads['b3'] = np.sum(dZ3, axis=0, keepdims=True)
    dA2 = dZ3 @ params['W3'].T
    dZ2 = dA2 * relu_derivative(cache['Z2'])
    grads['W2'] = cache['A1'].T @ dZ2
    grads['b2'] = np.sum(dZ2, axis=0, keepdims=True)
    dA1 = dZ2 @ params['W2'].T
    dZ1 = dA1 * relu_derivative(cache['Z1'])
    grads['W1'] = cache['A0'].T @ dZ1
    grads['b1'] = np.sum(dZ1, axis=0, keepdims=True)
    return grads
def one_hot(y, num_classes=10): return np.eye(num_classes)[y]
def cross_entropy_error(y, t):
 delta = 1e-7
 return -np.sum(t * np.log(y + delta))
#4.定义循环的数据
learning_rate = 0.1
batch_size = 100
epochs = 20

train_losses, train_accs = [], []

for epoch in range(epochs):
    permutation = np.random.permutation(X_train.shape[0])
    X_shuffled = X_train[permutation]
    y_shuffled = y_train[permutation]

    epoch_loss = 0.0
    correct = 0

    for i in range(0, X_train.shape[0], batch_size):
        X_batch = X_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]

        y_pred, cache = forward_pass(X_batch, params)
        y_onehot = one_hot(y_batch)

        loss = cross_entropy_error(y_pred, y_onehot)
        epoch_loss += loss

        grads = backward_pass(X_batch, y_onehot, params, cache)
        for key in params:
            params[key] -= learning_rate * grads[key]

        correct += np.sum(np.argmax(y_pred, axis=1) == y_batch)

    avg_loss = epoch_loss / X_train.shape[0]
    acc = correct / X_train.shape[0]
    train_losses.append(avg_loss)
    train_accs.append(acc)
    print(f"Epoch {epoch + 1}/{epochs} | Loss: {avg_loss:.4f} | Acc: {acc * 100:.2f}%")
#5.可视化
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(range(1, epochs + 1), train_losses, marker='o')

plt.subplot(1, 2, 2)
plt.plot(range(1, epochs + 1), train_accs, marker='o', color='green')

plt.show()

#6.测试
y_pred_test, buxuyao1 = forward_pass(X_test, params)
test_acc = np.sum(np.argmax(y_pred_test, axis=1) == y_test)
test_acc_2 = test_acc / X_test.shape[0]
print(f"最终测试集准确率: {test_acc_2 * 100:.2f}%")
#7.保存
np.savez('my_data.npz', **params)#**是把params里面的数据打开并按标签分配
print("模型已保存为 my_data.npz")
#8.手写数字的识别

img_path = 'my_number2.png'
img = Image.open(img_path).convert('L')
img_array = np.array(img) / 255.0
X_input = img_array.reshape(1, 784)
y_pred_img, buxuyao2 = forward_pass(X_input, params)
pred_digit = np.argmax(y_pred_img, axis=1)[0]#我们这里输入的是二维矩阵，所以argmax会返回一维矩阵的数据
confidence = np.max(y_pred_img) * 100

print(f"模型识别结果：{pred_digit} ")
print(f"确信度(概率)：{confidence:.2f}%")

plt.imshow(img_array, cmap='gray')#把数字矩阵变成像素点
plt.title(f"Model Prediction: {pred_digit}")
plt.axis('off')#关闭坐标轴
plt.show()
