import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from torchsummary import summary # 引入模块summary用于查看网络的详细结构信息
import time


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # 判断是否有GPU
batch_size = 512  # 设置包的大小

#下面利用函数DataLoader()下载手写数字图像数据集，
#下载后默认存放在./data/MNIST子目录下
#下载训练集，6万张图片，同时打包，包的大小由参数batch_size确定
train_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./data', train=True, download=True,
                   transform=transforms.Compose([transforms.ToTensor(),
                                                 transforms.Normalize((0.1307,), (0.3081,))])),
    batch_size=batch_size, shuffle=True)

test_loader = torch.utils.data.DataLoader(
    datasets.MNIST('./data', train=False,
                   transform=transforms.Compose([transforms.ToTensor(),
                                                 transforms.Normalize((0.1307,), (0.3081,))
                                                 ])),
    batch_size=batch_size, shuffle=True)


class Example1(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 10, 5)
        self.conv2 = nn.Conv2d(10, 20, 3)
        self.fc1 = nn.Linear(2000, 500)
        self.fc2 = nn.Linear(500, 10)

    def forward(self, x):
        out = self.conv1(x)
        out = torch.relu(out)
        out = torch.max_pool2d(out, 2, 2)

        out = self.conv2(out)
        out = torch.relu(out)
        out = out.view(x.size(0), -1)
        # 卷积层输出的是一个多通道的特征图（三维张量：通道×高度×宽度），而全连接层（Linear Layer）只接受一维向量（特征向量）。
        # 这行代码就像把一个立方体拆解并拉成一根长线，以便输入后面的 fc1 层

        out = self.fc1(out)
        out = torch.relu(out)
        out = self.fc2(out)

        return out


start = time.time()
example1 = Example1().to(device)
optimizer = optim.Adam(example1.parameters())

# --- 用于保存损失值的列表 ---
loss_history = []

for epoch in range(20):
    example1.train()
    for i, (x, y) in enumerate(train_loader):
        x, y = x.to(device), y.to(device)
        pre_y = example1(x)
        loss = nn.CrossEntropyLoss()(pre_y, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # --- 记录损失值 ---
        loss_history.append(loss.item())

        if i % 30 == 0:
            print(r'训练的代数：{} [当前代完成进度：{} / {} ({:.0f}%)]，当前损失函数值: {:.6f}'.format(epoch, i * len(x),
                                                                                                    len(train_loader.dataset),
                                                                                                    100. * i / len(
                                                                                                        train_loader),
                                                                                                    loss.item()))

torch.save(example1, 'example1.pth')
example1 = torch.load('example1.pth')

example1.eval()
correct = 0
with torch.no_grad():
    for x, y in test_loader:
        x, y = x.to(device), y.to(device)
        pre_y = example1(x)
        pre_y = torch.argmax(pre_y, dim=1)
        t = (pre_y == y).long().sum()
        correct += t
end = time.time()
print('运行时间：{:.1f}秒'.format(end - start))
correct = correct.data.cpu().item()
correct = 1. * correct / len(test_loader.dataset)
print('在测试集上的预测准确率：{:0.2f}%'.format(100 * correct))

print(example1)   # 粗略查看网络结构

#输出example1的详细网络结构信息
print(summary(example1, input_size=(1, 28, 28)))

sum = 0
for param in example1.parameters(): #计算整个网络的参数量
    sum += torch.numel(param)
print('该网络参数总量：%d'%sum)

# --- 可视化部分 ---
plt.figure(figsize=(10, 5))
plt.plot(loss_history, label='Training Loss')
plt.title('Training Loss over Time')
plt.xlabel('Iterations (Batch)')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)
plt.show()
