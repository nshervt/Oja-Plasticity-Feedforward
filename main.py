import os
import torch
import argparse
import warnings
import datetime
import numpy as np

from torch import nn
from random import randrange
from torch.nn.utils import _stateless
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.utils.data.sampler import SubsetRandomSampler

from optim import MyOptimizer, generic_rule
from utils import log, measure_angle, stats, Plot

warnings.simplefilter(action='ignore', category=UserWarning)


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
    def __init__(self, args, Theta, database='CIFAR10', dim=28):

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
        self.train_loader = DataLoader(dataset_train, batch_size=args.batch_size, shuffle=True)
        test_sampler = SubsetRandomSampler(np.random.choice(range(10000), n_test, False))
        self.test_loader = DataLoader(dataset_test, batch_size=n_test, sampler=test_sampler)

        # -- model settings
        self.model = MyModel(in_dim=in_dim, out_dim=10)
        self.fbk = args.fbk
        self.fk_xavier_normal = False

        # -- training settings
        self.epochs = args.epochs

        # -- optimizer settings
        self.OptimAdpt = MyOptimizer(generic_rule, args.vec, self.fbk, Theta)
        self.loss_func = nn.CrossEntropyLoss()

        # -- logging settings
        self.res_dir = args.res_dir
        self.test_name = args.test_name
        self.plot = Plot(self.res_dir)

    @staticmethod
    def weights_init(m):

        classname = m.__class__.__name__
        if classname.find('Linear') != -1:

            # -- xavier init (uniform)
            init_range = torch.sqrt(torch.tensor(6.0 / (m.in_features + m.out_features)))
            m.weight.data.uniform_(-init_range, init_range)

            # -- naive init (normal)
            # m.weight.data.normal_(0, 1)
            # m.weight.data *= 1e-2

    def reinitialize(self):

        for name, m in self.model.named_modules():
            if isinstance(m, torch.nn.Linear) and name.startswith('fc'):
                # -- init forward weights
                init_range = torch.sqrt(torch.tensor(6.0 / (m.in_features + m.out_features)))
                m.weight.data.uniform_(-init_range, init_range)
            elif isinstance(m, torch.nn.Linear) and name.startswith('fk'):
                # -- init backward weights
                init_range = torch.sqrt(torch.tensor(6.0 / (m.in_features + m.out_features)))
                m.weight.data.uniform_(-init_range, init_range)

        # -- initialize feedback weights
        n_layers = len([name for name, _ in self.model.named_children() if 'fc' in name])
        if self.fk_xavier_normal and self.fbk == 'fix':
            print('Feedback Xavier init: normal')
            for i in range(1, n_layers + 1):
                nn.init.xavier_normal_(getattr(self.model, f'fk{i}').weight.data)

        # -- enforce symmetric feedback initialization when backprop is training
        if self.fbk == 'sym':
            for i in range(1, n_layers + 1):
                getattr(self.model, f'fk{i}').weight.data = getattr(self.model, f'fc{i}').weight.data

        params = {key: val.clone() for key, val in self.model.named_parameters() if '.' in key}

        return params

    def train(self):

        self.model.train()

        # -- initialize
        params = self.reinitialize()

        # -- initialize dw with zeros
        dw = [torch.zeros_like(val) for key, val in params.items() if 'fc' in key]

        # generate a clone of params
        W0 = [val.clone() for key, val in params.items() if 'fc' in key]

        for ep_idx in range(0, self.epochs):

            for bc_idx, (x, label) in enumerate(self.train_loader):

                # -- predict
                with torch.no_grad():
                    y, logits = _stateless.functional_call(self.model, params, x)

                # -- update network params
                self.OptimAdpt(params, logits, label, y, self.model.Beta)

                # -- stats
                # todo: see if I should pass a clone of params before the update instead of params
                loss, acc, dw = stats(self.test_loader, self.model, self.loss_func, self.res_dir, params,
                                      self.model.Beta, bc_idx, self.Theta, self.vec, dw, W0)

                print(f'Iteration {bc_idx}: loss = {loss}, acc = {acc} ')

                log([loss], f'{self.res_dir}/loss.txt')
                log([acc], f'{self.res_dir}/acc.txt')

                if bc_idx > 5100:
                    break

        self.plot()


def parse_args():
    desc = "Pytorch implementation of feedback alignment."
    parser = argparse.ArgumentParser(description=desc)

    args = parser.parse_args()

    args.fbk = 'fix'
    args.vec = []
    args.test_name = 'MNIST'
    test_sub_name = ''
    args.epochs = 1
    args.batch_size = 1

    args.res_dir = f'./results/{args.test_name}/{test_sub_name}/' \
        f'{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}_{str(randrange(40))}'

    return check_args(args)


def check_args(args):

    # -- create results directory
    if not os.path.exists(args.res_dir):
        os.makedirs(args.res_dir)

    # -- store settings
    with open(f'{args.res_dir}/args.txt', 'w') as fp:
        for item in vars(args).items():
            fp.write(f'{item[0]} : {item[1]}\n')

    return args


def main():

    # -- load arguments
    args = parse_args()

    # -- set plasticity params
    Theta =[0.08 , -0.00   , 0.]  # F_FA
    # Theta =[0.01, 0, -0.0040]  # F_Oja
    # Theta =[0.011  , -0.05   , -0.005]  # F_bio

    # -- train
    my_train = Train(args, Theta, database='MNIST', dim=28)
    my_train.train()


if __name__ == '__main__':
    main()
