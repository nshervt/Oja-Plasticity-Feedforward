import os
import torch
import numpy as np

from torch import nn
from torch.nn import functional as F
from torch.nn.utils import _stateless
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from torch.utils.data.sampler import SubsetRandomSampler

from utils import log, measure_angle


def generic_rule(activation, e, params, feedback, vec, fbk):
    """
        FashionMNIST F_Oja test:    lr, t12, t16, t16b = 0.005  , -0.0007   , 0.    , 0.
        FashionMNIST F0 test:       lr, t12, t16, t16b = 0.0018 , -0.00     , 0.    , 0.
        FashionMNIST F_BP test:     lr, t12, t16, t16b = 0.0119 , -0.00     , 0.    , 0.
        MNIST F_bio test:           lr, t12, t16, t16b = 0.011  , -0.005    , -0.05 , 0.
        MNIST F_BP test:            lr, t12, t16, t16b = 0.0119 , -0.00     , 0.    , 0.
        MNIST F_0 test:             lr, t12, t16, t16b = 0.0029 , -0.00     , 0.    , 0.
        MNIST DFA F0 test:          lr, t12, t16, t16b = 0.0021 , -0.00     , 0.    , 0.
    :param activation:
    :param e:
    :param params:
    :param feedback:
    :param vec:
    :param fbk:
    :return:
    """

    #WM: lr, lrB, drB, t12, t16, t16b = 0.0073, -0.002, 0.003, 0., 0., 0.
    # lr, lrB, drB, t12, t16, t16b = 0.0119, -0.001, 0.003, 0., 0., 0.
    # DFA+16: lr, t12, t16, t16b = 0.0085, -0.0, -0.034, -.0340
    # FA+12: lr, t12, t16, t16b = 0.01, -0.0040, 0., 0.

    lr, t12, t16, t16b = 0.011  , -0.005    , -0.05 , 0.

    # DFA+12: lr, t12, t16, t16b = 0.007, -0.0025, 0., 0.
    # DFA+16: lr, t12, t16, t16b = 0.0031, -0.0, -0.015, -0.001

    # -- weight update
    i = 0
    dB = []
    WM = False
    for k, p in params.items():
        if 'fc' in k:
            p.update = - lr * torch.matmul(e[i + 1].T, activation[i])

            if '12' in vec:
                p.update -= t12 * (torch.matmul(activation[i + 1].T, activation[i]) - torch.matmul(torch.matmul(activation[i + 1].T, activation[i + 1]), p))
            if '16' in vec:
                p.update -= t16 * torch.matmul(e[i + 1].T, (e[i] - t16b))

            if WM:
                Beta = 10
                sopl = nn.Softplus(beta=Beta)

                # -- feedback updates
                delta_1 = torch.randn(activation[i].shape)
                delta_2 = torch.matmul(delta_1, p.T)
                if '5' in k:
                    print(k)
                    dB.append(F.softmax(torch.matmul(delta_2.T, delta_1), dim=1))
                else:
                    dB.append(sopl(torch.matmul(delta_2.T, delta_1)))

            params[k] = p + p.update

            i += 1

    if WM:
        i = 0
        for k, p in params.items():
            if 'fk' in k:
                if 'weight' in k:
                    p.update = - lrB * dB[i]  # add decay rate and try again to meta-learn

                    params[k] = (1 - drB) * p + p.update

                i += 1

    if fbk == 'sym':
        # -- feedback update (symmetric)
        feedback_ = dict({k: v for k, v in params.items() if 'fc' in k})
        for i, ((k, B), (k_, _)) in enumerate(zip(feedback.items(), feedback_.items())):
            params[k].data = params[k_]


class MyOptimizer:
    def __init__(self, update_rule, vec, fbk):
        self.update_rule = update_rule
        self.vec = vec
        self.fbk = fbk

    def __call__(self, params, logits, label, activation, Beta):

        """
            One step update of the inner-loop (derived formulation).
        :param params: model parameters
        :param logits: unnormalized prediction values
        :param label: target class
        :param activation: vector of activations
        :param Beta: smoothness coefficient for non-linearity
        :param Theta: meta-parameters

        :return:
        """
        # -- error
        feedback = dict({k: v for k, v in params.items() if 'fk' in k})
        e = [F.softmax(logits) - F.one_hot(label, num_classes=10)]
        for y, i in zip(reversed(activation), reversed(list(feedback))):
            e.insert(0, torch.matmul(e[0], feedback[i]) * (1 - torch.exp(-Beta * y)))

        # -- weight update
        self.update_rule([*activation, F.softmax(logits, dim=1)], e, params, feedback, self.vec, self.fbk)
