import os
import copy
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
    def __init__(self, dim, in_channel, out_dim):
        """
            Initialize MyModel object.

        This method creates a neural network model with forward pathways and
        activation functions. We have followed a naming convention for the
        module names, which are defined
        as follows:
        - 'fd': forward pathway connections,
        - 'fk': feedback pathway connections (via :meth:`MyModel.add_feedback_pathways`),

        .. note::
            Pre max-pooling layers should always include :attr:`pool_setting`
            containing (kernel, stride, padding).

            Example::
                self.mxp = nn.MaxPool2d(2, stride=2)
                self.fdx = nn.Conv2d(6, 6, 3, padding=1, bias=False)
                self.fdx.pool_setting = (self.mxp.kernel_size, self.mxp.stride,
                                         self.mxp.padding)

        :param dim: (int) Input dimension.
        :param in_channel: (int) Number of input channels.
        :param out_dim: (int) Output dimension.
        """
        super(MyModel, self).__init__()

        self.dim = dim

        # -- activation functions
        self.Beta = 10
        self.sopl = nn.Softplus(beta=self.Beta)

        # -- forward pathway
        self.fd1 = nn.Linear(in_channel * dim * dim, 100, bias=False)
        self.fd2 = nn.Linear(100, 90, bias=False)
        self.fd3 = nn.Linear(90, 80, bias=False)
        self.fd4 = nn.Linear(80, 70, bias=False)
        self.fd5 = nn.Linear(70, 60, bias=False)
        self.fd6 = nn.Linear(60, 50, bias=False)
        self.fd7 = nn.Linear(50, 40, bias=False)
        self.fd8 = nn.Linear(40, 30, bias=False)
        self.fd9 = nn.Linear(30, 20, bias=False)
        self.fd10 = nn.Linear(20, out_dim, bias=False)

    def add_feedback_pathways(self):
        """
            Add feedback pathways to the model.

        This method creates a deep copy of each forward pathway layer and
        adds it to the model as a new feedback pathway layer. Per our naming
        convention, each feedback pathway layer is named as `fk` followed by
        a unique integer index.

        :return: None
        """
        # -- feedback pathways
        for i, layer in enumerate([layer for name, layer in self.named_children() if 'fd' in name]):
            setattr(self, f"fk{i + 1}", copy.deepcopy(layer))

    def forward(self, x):
        """
            Perform forward pass of information.

        The function takes in an input tensor x and performs forward propagation
        through the network.

        :param x: (torch.Tensor) input images.
        :return: tuple: a tuple containing the input, activations across network
            layers, and predicted logits.
        """
        y0 = x.view(x.shape[0], -1)

        y1 = self.sopl(self.fd1(y0))
        y2 = self.sopl(self.fd2(y1))
        y3 = self.sopl(self.fd3(y2))
        y4 = self.sopl(self.fd4(y3))
        y5 = self.sopl(self.fd5(y4))
        y6 = self.sopl(self.fd6(y5))
        y7 = self.sopl(self.fd7(y6))
        y8 = self.sopl(self.fd8(y7))
        y9 = self.sopl(self.fd9(y8))

        return (y0, y1, y2, y3, y4, y5, y6, y7, y8, y9), self.fd10(y9)


class Train:
    def __init__(self, args):
        """
            Initialize the Train object.

        :param args: (argparse.Namespace) The command-line arguments.
        """
        # -- set seeds
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)

        # -- data settings
        transform = transforms.Compose([transforms.Resize((args.dim, args.dim)), transforms.ToTensor()])
        if args.database == 'CIFAR10':
            in_channel = 3
            dataset_train = datasets.CIFAR10('../../data', train=True, download=False, transform=transform)
            dataset_test = datasets.CIFAR10('../../data', train=False, download=False, transform=transform)
        elif args.database == 'FashionMNIST':
            in_channel = 1
            dataset_train = datasets.FashionMNIST('../../data', train=True, download=False, transform=transform)
            dataset_test = datasets.FashionMNIST('../../data', train=False, download=False, transform=transform)
        elif args.database == 'MNIST':
            in_channel = 1
            dataset_train = datasets.MNIST('../../data', train=True, download=False, transform=transform)
            dataset_test = datasets.MNIST('../../data', train=False, download=False, transform=transform)
        else:
            raise ValueError(f"Unknown database: {args.database}")

        train_sampler = SubsetRandomSampler(np.random.choice(range(50000), args.n_train, False))
        self.train_loader = DataLoader(dataset_train, batch_size=args.batch_size, sampler=train_sampler)
        test_sampler = SubsetRandomSampler(np.random.choice(range(10000), args.n_test, False))
        self.test_loader = DataLoader(dataset_test, batch_size=args.n_test, sampler=test_sampler)

        # todo: #-- processor params
        # self.device = args.device

        # -- load model
        self.model = self.load_model(args.dim, in_channel)  # todo: .to(self.device)

        # -- training settings
        self.epochs = args.epochs

        # -- optimizer settings
        self.fbk = args.fbk
        self.OptimAdpt = MyOptimizer(generic_rule, args.vec, self.fbk, args.Theta)
        self.loss_func = nn.CrossEntropyLoss()
        self.vec = args.vec
        self.Theta = args.Theta

        # -- logging settings
        self.res_dir = args.res_dir
        self.test_name = args.test_name
        self.plot = Plot(self.res_dir)

    def load_model(self, dim, in_channel):
        """
            Load classifier model

        Loads the classifier network and sets the grad computation flags and
        convolution and pooling attributes for its variables. For module naming
        conventions see :meth:`MyModel.__init__`.

        :param args: (argparse.Namespace) The command-line arguments.
        :return: model
        """
        # -- init model
        model = MyModel(dim, in_channel, out_dim=10)
        model.add_feedback_pathways()

        # -- set param attributes
        for key, mod in model.named_children():
            for param in mod.parameters():
                param.classname = mod.__class__.__name__
                param.requires_grad = 'fk' not in key
                param.out_channels = mod.__dict__.get('out_channels', None)
                param.padding = mod.__dict__.get('padding', None)
                param.pool_setting = mod.__dict__.get('pool_setting', None)

        return model

    def reinitialize(self):
        """
            Initialize module parameters.

        Initializes and clones the model parameters, creating a separate copy
        of the data in new memory. This duplication enables the modification
        of the parameters using inplace operations

        :return: dict: module parameters
        """

        # -- initialize params
        for name, m in self.model.named_modules():
            if isinstance(m, torch.nn.Linear):
                # torch.nn.init.orthogonal_(m.weight)
                torch.nn.init.xavier_uniform(m.weight)
            elif isinstance(m, torch.nn.Conv2d):
                # torch.nn.init.orthogonal_(m.weight)
                torch.nn.init.xavier_uniform(m.weight)

        # -- enforce symmetric feedback initialization when backprop is training
        if self.fbk == 'sym':
            n_layers = len([name for name, _ in self.model.named_children() if 'fd' in name])
            for i in range(1, n_layers + 1):
                getattr(self.model, f'fk{i}').weight.data = getattr(self.model, f'fd{i}').weight.data

        # -- clone params
        params = {key: val.clone() for key, val in self.model.named_parameters() if '.' in key}
        named_parameters = dict(self.model.named_parameters())
        for key in params:
            params[key].__dict__.update({
                'classname': named_parameters[key].classname,
                'padding': named_parameters[key].padding,
                'out_channels': named_parameters[key].out_channels,
                'pool_setting': named_parameters[key].pool_setting})

        return params

    def train(self):
        """
            Perform training.

        :return: None
        """
        self.model.train()

        # -- initialize
        params = self.reinitialize()

        # -- initialize dw with zeros
        dw = [torch.zeros_like(val) for key, val in params.items() if 'fd' in key]

        # generate a clone of params
        W0 = [val.clone() for key, val in params.items() if 'fd' in key]

        for ep_idx in range(0, self.epochs):

            for bc_idx, (x, label) in enumerate(self.train_loader):

                # -- predict
                with torch.no_grad():
                    y, logits = _stateless.functional_call(self.model, params, x)

                # -- update network params
                self.OptimAdpt(params, logits, label, y, self.model.Beta)

                # -- stats
                # todo: see if I should pass a clone of params before the update instead of params
                loss, acc, dw = stats(self.test_loader, self.train_loader, self.model, self.loss_func, self.res_dir,
                                      params, self.model.Beta, bc_idx, self.Theta, self.vec, self.fbk, dw, W0, x,
                                      label, bc_idx == len(self.train_loader)-1)

                print(f'Iteration {bc_idx}: loss = {loss}, acc = {acc} ')

                log([loss.detach().numpy()], f'{self.res_dir}/loss.txt')
                log([acc], f'{self.res_dir}/acc.txt')

        self.plot()


def parse_args():
    """
        Parses the input arguments for the meta-learning model.

    The function creates an argument parser with various input parameters for
    the model. These parameters include processor, data, training, log, and
    model parameters. After parsing the input arguments, the function sets up
    the storage and GPU settings and returns the validated input arguments
    using :func:`check_args`.

    :return: args: (argparse.Namespace) The validated input arguments for the
    model.
    """
    desc = "Pytorch implementation of feedback alignment."
    parser = argparse.ArgumentParser(description=desc)

    # -- set training params
    parser.add_argument('--seed', type=int, default=5, help='Random seed.')
    parser.add_argument('--epochs', type=int, default=1, help='Number of training epochs.')
    parser.add_argument('--batch_size', type=int, default=1, help='Number of data points per training batch.')
    parser.add_argument('--n_train', type=int, default=5110, help='.')
    parser.add_argument('--n_test', type=int, default=100, help='.')
    parser.add_argument('--database', type=str, default='CIFAR10', help='Training database.')
    parser.add_argument('--dim', type=int, default=32, help='.')

    # -- set plasticity rules
    parser.add_argument('--fbk', type=str, default='sym',
                        help='Feedback connection type: 1) sym = Symmetric feedback; 2) fix = Fixed random feedback.')
    parser.add_argument('--vec', nargs='*', default=[],
                        help='Index vector specifying the plasticity terms to be used for model training in '
                             'adaptation.')

    # -- set plasticity params
    parser.add_argument('--Theta', nargs='*', default=[0.01], help='Plasticity hyper-parameters.')

    # -- set save directory
    parser.add_argument('--test_name', type=str, default='', help='.')
    parser.add_argument('--test_sub_name', type=str, default='', help='.')

    args = parser.parse_args()

    args.res_dir = f'./results/{args.test_name}/{args.test_sub_name}/' \
        f'{datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")}_{str(randrange(80))}'

    return check_args(args)


def check_args(args):
    """
        Check validity of the input arguments.

    This function checks validity of the input arguments. It also stores the
    settings by writing them to a file named `args.txt` in the `res_dir`
    directory specified in the input arguments.

    :param args: (argparse.Namespace) The command-line arguments.
    :return: args: (argparse.Namespace) The validated input arguments.
    """
    # -- create results directory
    if not os.path.exists(args.res_dir):
        os.makedirs(args.res_dir)

    # -- turn thetas into floats
    """
    FashionMNIST F_Oja test:    theta_0, theta_9, theta_2 = 0.005  , -0.00   , 0.0007
    FashionMNIST F0 test:       theta_0, theta_9, theta_2 = 0.0018 , -0.00   , 0.
    FashionMNIST F_BP test:     theta_0, theta_9, theta_2 = 0.0119 , -0.00   , 0.
    MNIST F_BP test:            theta_0, theta_9, theta_2 = 0.0119 , -0.00   , 0.
    MNIST F_0 test:             theta_0, theta_9, theta_2 = 0.0029 , -0.00   , 0.
    MNIST F_eHebb test:         theta_0, theta_9, theta_2 = 
    MNIST F_Oja test:           theta_0, theta_9, theta_2 = 
    MNIST F_bio test:           theta_0, theta_9, theta_2 = 0.011  , -0.05   , -0.005
    MNIST DFA F0 test:          theta_0, theta_9, theta_2 = 0.0021 , -0.00   , 0.
    """
    args.Theta = [float(item) for item in args.Theta]

    # args.Theta =[0.08 , -0.00   , 0.]  # F_FA
    # args.Theta =[0.01, 0, -0.0040]  # F_Oja

    # -- store settings
    with open(f'{args.res_dir}/args.txt', 'w') as fp:
        for item in vars(args).items():
            fp.write(f'{item[0]} : {item[1]}\n')

    return args


def main():
    """
        Main function for training classifier.

    This function serves as the entry point for training the classifier model
    and performs the following operations:
    1) Loads and parses command-line arguments,
    2) Initializes :class:`Train` and trains the model.

    :return: None
    """
    # -- load arguments
    args = parse_args()

    # -- train
    my_train = Train(args)
    my_train.train()


if __name__ == '__main__':
    main()
