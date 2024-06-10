import torch
import torch.nn as nn
import numpy as np
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, SubsetRandomSampler
import matplotlib.pyplot as plt


class ToeplitzConv2D(nn.Module):
    def __init__(self, in_channels, out_channels, input_size, filter_size):
        super(ToeplitzConv2D, self).__init__()
        # -- set params
        self.filter_h, self.filter_w = filter_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.input_size = input_size

        # -- initialize kernel
        self.kernel = torch.Tensor(out_channels, in_channels, self.filter_h, self.filter_w)
        nn.init.xavier_uniform_(self.kernel)

        # -- construct Toeplitz matrix
        self.weight = nn.Parameter(self.construct_toeplitz_2d_multi_channel())
        self.weight.mask = self.weight.ne(0).int()

    def construct_toeplitz_2d_multi_channel(self):
        """
            Construct a Toeplitz matrix for 2D convolution with multiple channels.
        """
        # -- get dimensions
        input_h, input_w = self.input_size
        output_h = input_h - self.filter_h + 1
        output_w = input_w - self.filter_w + 1
        self.out_dim = output_h * output_w

        # -- initialize Toeplitz matrix
        toeplitz_matrix = torch.zeros((self.out_channels, self.out_dim, self.in_channels * input_h * input_w))

        # -- construct Toeplitz matrix
        for out_ch in range(self.out_channels):
            for in_ch in range(self.in_channels):
                for i in range(output_h):
                    for j in range(output_w):
                        row = i * output_w + j
                        for m in range(self.filter_h):
                            for n in range(self.filter_w):
                                col = in_ch * input_h * input_w + (i + m) * input_w + (j + n)
                                toeplitz_matrix[out_ch, row, col] = self.kernel[out_ch, in_ch, m, n]

        return toeplitz_matrix

    def forward(self, x):
        batch_size = x.size(0)
        input_flat = x.view(batch_size, -1)

        # -- forward pass
        output = torch.stack([torch.matmul(input_flat, self.weight[j].T) for j in range(self.out_channels)], dim=1)
        # fixme: why not .view(B, C, output_h, output_w) here?
        # return output.view(batch_size, self.out_channels, int(self.out_dim ** 0.5), int(self.out_dim ** 0.5))
        return output


# Define the new model function
class MyModel(nn.Module):
    def __init__(self, in_channels, out_channels, input_size, filter_size):
        super(MyModel, self).__init__()
        self.tpz1 = ToeplitzConv2D(in_channels, out_channels, input_size, filter_size)
        self.sopl = nn.Softplus(beta=10)

    def forward(self, x):
        output = self.tpz1(x)
        return self.sopl(output)


def stats(model, w, test_loader):
    """
    Compute statistics
    """
    # -- load test data
    x, test_label = next(iter(test_loader))

    # -- resize input
    out_channels, out_dim, _ = w.size()
    batch_size, in_channels, input_height, input_width = x.size()
    x = x.view(batch_size, in_channels * input_height * input_width)

    # -- forward pass
    y = model(x)

    # -- compute reconstruction error
    rec_err_a = []
    for out_ch in range(out_channels):
        rec_err_a.append(((x - torch.matmul(y[:, out_ch, :], w[out_ch])).norm(dim=1) ** 2).mean().item())
        # rec_err_b = ((torch.matmul(x, w.permute(0, 2, 1)) - torch.matmul(y,
        # torch.matmul(w, w.permute(0, 2, 1)))).norm(dim=1) ** 2).mean().item()

    # -- compute activation statistics
    y_norm_chnl = [y_.norm(dim=1).mean().item() for y_ in [x, *[y[:, out_ch, :] for out_ch in range(out_channels)]]]

    return rec_err_a, y_norm_chnl


# -- params
Theta = 0.01
n_train, n_test = 5000, 10

# -- load data
inp_h, inp_w = 7, 7
data_dir = '../../data'
transform = transforms.Compose([transforms.Resize((inp_h, inp_w)), transforms.ToTensor()])
dataset_train = datasets.MNIST(data_dir, train=True, download=False, transform=transform)
dataset_test = datasets.MNIST(data_dir, train=False, download=False, transform=transform)
train_sampler = SubsetRandomSampler(np.random.choice(range(50000), n_train, False))
test_sampler = SubsetRandomSampler(np.random.choice(range(10000), n_test, False))
train_loader = DataLoader(dataset_train, batch_size=1, sampler=train_sampler)
test_loader = DataLoader(dataset_test, batch_size=n_test, sampler=test_sampler)

# -- define model
model = MyModel(in_channels=1, out_channels=2, input_size=(inp_h, inp_w), filter_size=(3, 3))

# -- training loop
rec_err_a_ch1, rec_err_a_ch2, y_norm_flat, y_norm_chnl = [], [], [], []
for i, (input_tensor, labels) in enumerate(train_loader):
    # -- resize input  # fixme: maybe only combine H & W here and combine C & HW inside the layer.
    batch_size, in_channels, input_height, input_width = input_tensor.size()
    input_tensor_flat = input_tensor.view(batch_size, in_channels * input_height * input_width)

    # -- forward pass
    output = model(input_tensor_flat)

    # -- apply Oja's subspace rule
    for idx, (name, m) in enumerate(model.named_modules()):
        if isinstance(m, ToeplitzConv2D):
            for out_ch in range(m.out_channels):
                m.weight.data[out_ch] += Theta * (torch.matmul(output[:, out_ch, :].T, input_tensor_flat) -
                                          torch.matmul(torch.matmul(output[:, out_ch, :].T, output[:, out_ch, :]),
                                                       m.weight.data[out_ch]))
                m.weight.data[out_ch] *= m.weight.mask[out_ch]

    # view the weights
    if i % 200 == 0 and i < 1700:
        plt.subplot(1, 2, 1)
        plt.imshow(model.tpz1.weight[0].detach().numpy(), vmin=-0.7, vmax=0.7)
        plt.subplot(1, 2, 2)
        plt.imshow(model.tpz1.weight[1].detach().numpy(), vmin=-0.7, vmax=0.7)
        plt.show()
        plt.close()

    # -- compute statistics
    my_stats = stats(model, model.tpz1.weight.data, test_loader)
    rec_err_a_ch1.append(my_stats[0][0])
    rec_err_a_ch2.append(my_stats[0][1])
    y_norm_chnl.append(my_stats[1])

plt.plot(rec_err_a_ch1, label='Reconstruction Error Channel 1')
plt.plot(rec_err_a_ch2, label='Reconstruction Error Channel 2')
plt.legend()
plt.show()
plt.close()

plt.plot(np.array(y_norm_chnl)[:, 0], label='Activation Norm per Channel')
plt.plot(np.array(y_norm_chnl)[:, 1], label='Activation Norm per Channel')
plt.plot(np.array(y_norm_chnl)[:, 2], label='Activation Norm per Channel')
plt.legend()
plt.show()
plt.close()

