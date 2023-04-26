import os
import torch
import numpy as np

from torch import nn
from torch.nn import functional as F
from torch.nn.utils import _stateless
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.utils.data.sampler import SubsetRandomSampler

from utils import log, measure_angle, stats
from optim import MyOptimizer, generic_rule


class MyModel(nn.Module):
    def __init__(self, in_dim, out_dim):
        super(MyModel, self).__init__()

        # -- prediction params
        self.fc1 = nn.Linear(in_dim, 170, bias=False)
        self.fc2 = nn.Linear(170, 130, bias=False)
        self.fc3 = nn.Linear(130, 100, bias=False)
        self.fc4 = nn.Linear(100, 70, bias=False)
        self.fc5 = nn.Linear(70, out_dim, bias=False)

        # -- feedback
        self.fk1 = nn.Linear(in_dim, 170, bias=False)
        self.fk2 = nn.Linear(170, 130, bias=False)
        self.fk3 = nn.Linear(130, 100, bias=False)
        self.fk4 = nn.Linear(100, 70, bias=False)
        self.fk5 = nn.Linear(70, out_dim, bias=False)

        # -- non-linearity
        self.Beta = 10
        self.sopl = nn.Softplus(beta=self.Beta)

    def forward(self, x):

        y0 = x.view(x.shape[0], -1)

        y1 = self.sopl(self.fc1(y0))
        y2 = self.sopl(self.fc2(y1))
        y3 = self.sopl(self.fc3(y2))
        y4 = self.sopl(self.fc4(y3))
        return (y0, y1, y2, y3, y4), self.fc5(y4)


class Train:
    def __init__(self, vec, fbk, res_dir, test_name, database='CIFAR10', dim=28):

        np.random.seed(5)
        torch.manual_seed(5)
        in_dim = dim * dim

        # -- data settings
        transform = transforms.Compose([transforms.Resize((dim, dim)), transforms.ToTensor()])
        if database is 'CIFAR10':
            in_dim = 3 * dim * dim
            dataset_train = datasets.CIFAR10('../../data', train=True, download=False, transform=transform)
            dataset_test = datasets.CIFAR10('../../data', train=False, download=False, transform=transform)
        elif database is 'FASHIONMNIST':
            dataset_train = datasets.FashionMNIST('../../data', train=True, download=False, transform=transform)
            dataset_test = datasets.FashionMNIST('../../data', train=False, download=False, transform=transform)
        elif database is 'MNIST':
            dataset_train = datasets.MNIST('../../data', train=True, download=False, transform=transform)
            dataset_test = datasets.MNIST('../../data', train=False, download=False, transform=transform)
        else:
            raise ValueError('Unknown database')

        n_test = 100
        self.train_loader = DataLoader(dataset_train, batch_size=1, shuffle=True)
        test_sampler = SubsetRandomSampler(np.random.choice(range(10000), n_test, False))
        self.test_loader = DataLoader(dataset_test, batch_size=n_test, sampler=test_sampler)

        # -- model settings
        self.model = MyModel(in_dim=in_dim, out_dim=10)
        self.fbk = fbk
        self.fk_xavier_normal = False

        # -- optimizer settings
        self.OptimAdpt = MyOptimizer(generic_rule, vec, self.fbk)
        self.loss_func = nn.CrossEntropyLoss()

        # -- logging settings
        self.res_dir = res_dir
        self.test_name = test_name

    @staticmethod
    def weights_init(m):

        classname = m.__class__.__name__
        if classname.find('Linear') != -1:

            # -- weights
            init_range = torch.sqrt(torch.tensor(6.0 / (m.in_features + m.out_features)))
            m.weight.data.uniform_(-init_range, init_range)

    def reinitialize(self):

        self.model.apply(self.weights_init)

        if self.fk_xavier_normal:
            if self.fbk == 'fix':
                print('Feedback Xavier init: normal')
                nn.init.xavier_normal_(self.model.fk1.weight.data)
                nn.init.xavier_normal_(self.model.fk2.weight.data)
                nn.init.xavier_normal_(self.model.fk3.weight.data)
                nn.init.xavier_normal_(self.model.fk4.weight.data)
                nn.init.xavier_normal_(self.model.fk5.weight.data)

        if self.fbk == 'sym':
            self.model.fk1.weight.data = self.model.fc1.weight.data
            self.model.fk2.weight.data = self.model.fc2.weight.data
            self.model.fk3.weight.data = self.model.fc3.weight.data
            self.model.fk4.weight.data = self.model.fc4.weight.data
            self.model.fk5.weight.data = self.model.fc5.weight.data

        params = {key: val.clone() for key, val in self.model.named_parameters() if '.' in key}

        return params

    def train(self):

        self.model.train()

        # -- initialize
        params = self.reinitialize()

        for eps, (x, label) in enumerate(self.train_loader):

            # -- predict
            y, logits = _stateless.functional_call(self.model, params, x)

            # -- update network params
            self.OptimAdpt(params, logits, label, y, self.model.Beta)

            # -- stats
            loss, acc = stats(self.test_loader, self.model, self.loss_func, self.res_dir, params, self.model.Beta)

            print(f'Iteration {eps}: loss = {loss}, acc = {acc} ')

            log([loss], f'{self.res_dir}/loss.txt')
            log([acc], f'{self.res_dir}/acc_meta.txt')

            if eps > 5100:
                break


def main():
    fbk = 'sym'
    vec = []
    test_name = 'F_BP/'
    res_dir = f'./results/{test_name}'
    if not os.path.exists(res_dir):
        os.makedirs(res_dir)

    my_train = Train(vec, fbk, res_dir, test_name, database='MNIST')
    my_train.train()


if __name__ == '__main__':
    main()
