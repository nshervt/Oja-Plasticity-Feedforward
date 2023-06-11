import torch

from torch import nn
from torch.nn import functional as F


def generic_rule(activation, e, params, feedback, vec, fbk, Theta):
    """
        FashionMNIST F_Oja test:    theta_0, theta_9, theta_2 = 0.005  , -0.00   , 0.0007
        FashionMNIST F0 test:       theta_0, theta_9, theta_2 = 0.0018 , -0.00   , 0.
        FashionMNIST F_BP test:     theta_0, theta_9, theta_2 = 0.0119 , -0.00   , 0.
        MNIST F_bio test:           theta_0, theta_9, theta_2 = 0.011  , -0.05   , -0.005
        MNIST F_BP test:            theta_0, theta_9, theta_2 = 0.0119 , -0.00   , 0.
        MNIST F_0 test:             theta_0, theta_9, theta_2 = 0.0029 , -0.00   , 0.
        MNIST DFA F0 test:          theta_0, theta_9, theta_2 = 0.0021 , -0.00   , 0.
    :param activation:
    :param e:
    :param params:
    :param feedback:
    :param vec:
    :param fbk:
    :return:
    """
    # -- weight update
    i = 0
    for k, p in params.items():
        if 'fc' in k:
            p.update = - Theta[0] * torch.matmul(e[i + 1].T, activation[i])

            if '2' in vec:
                p.update -= Theta[1] * torch.matmul(e[i + 1].T, e[i])
            if '9' in vec:
                p.update -= Theta[2] * (torch.matmul(activation[i + 1].T, activation[i]) -
                                       torch.matmul(torch.matmul(activation[i + 1].T, activation[i + 1]), p))

            params[k] = p + p.update

            i += 1

    if fbk == 'sym':
        # -- feedback update (symmetric)
        feedback_ = dict({k: v for k, v in params.items() if 'fc' in k})
        for i, ((k, B), (k_, _)) in enumerate(zip(feedback.items(), feedback_.items())):
            params[k].data = params[k_]


class MyOptimizer:
    def __init__(self, update_rule, vec, fbk, Theta):
        self.update_rule = update_rule
        self.vec = vec
        self.fbk = fbk
        self.Theta = Theta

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
        e = [F.softmax(logits) - F.one_hot(label, num_classes=logits.shape[1])]
        for y, i in zip(reversed(activation), reversed(list(feedback))):
            e.insert(0, torch.matmul(e[0], feedback[i]) * (1 - torch.exp(-Beta * y)))

        # -- weight update
        self.update_rule([*activation, F.softmax(logits, dim=1)], e, params, feedback, self.vec, self.fbk, self.Theta)
