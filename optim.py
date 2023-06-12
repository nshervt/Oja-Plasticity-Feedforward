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
        if 'fd' in k:
            if 'Linear' in p.classname:
                p.update = - Theta[0] * torch.matmul(e[i + 1].T, activation[i].view(activation[i].size(0), -1))
            elif 'Conv2d' in p.classname:
                p.update = - Theta[0] * F.conv2d(activation[i].transpose(0, 1), e[i + 1].transpose(0, 1),
                                                 padding=p.padding).transpose(0, 1)

            if '2' in vec:
                # todo: add eHebb for conv layers
                # todo: fix activation dim
                if 'Linear' in p.classname:
                    p.update -= Theta[1] * torch.matmul(e[i + 1].T, e[i])
            if '9' in vec:  
                # todo: add Oja for conv layers
                # todo: fix activation dim
                if 'Linear' in p.classname:
                    p.update -= Theta[2] * (torch.matmul(activation[i + 1].T, activation[i]) -
                                           torch.matmul(torch.matmul(activation[i + 1].T, activation[i + 1]), p))

            params[k] = p + p.update
            params[k].__dict__.update({'classname': p.classname, 'padding': p.padding, 'out_channels': p.out_channels})

            i += 1

    if fbk == 'sym':
        # -- feedback update (symmetric)
        forward = [k for k, v in params.items() if 'fd' in k and 'weight' in k]
        for (k, B), fd_k in zip(feedback.items(), forward):
            params[k].data = params[fd_k]
            params[k].__dict__.update({'classname': B.classname, 'padding': B.padding, 'out_channels': B.out_channels})


class MyOptimizer:
    def __init__(self, update_rule, vec, fbk, Theta):
        """
            Initialize the optimizer

        :param update_rule: (function) weight update function,
        :param vec: (list) vector of plasticity rule indices. It determines which plasticity
            rule is applied during the parameter update process.
        :param fbk: (str) the type of feedback matrix used in the model:
            1) 'sym', which indicates that the feedback matrix is symmetric;
            2) 'fix', which indicates that the feedback matrix is a fixed random matrix.)
        :param Theta: meta-parameters
        """
        self.update_rule = update_rule
        self.vec = vec
        self.fbk = fbk
        self.Theta = Theta

    def error_signal(self, logits, label, activation, feedback, Beta):

        e = [F.softmax(logits) - F.one_hot(label, num_classes=logits.shape[1])]
        for y, B in zip(reversed(activation), reversed(list(feedback.values()))):
            if 'Linear' in B.classname:
                e.insert(0, torch.matmul(e[0], B) * (1 - torch.exp(-Beta * y.view(y.size(0), -1))))
            elif 'Conv2d' in B.classname:
                if len(e[0].shape) == 2:
                    dim = int((e[0].shape[1] / B.out_channels) ** 0.5)
                    e[0] = e[0].view(-1, B.out_channels, dim, dim)
                e.insert(0, F.conv_transpose2d(e[0], B, padding=B.padding) * (1 - torch.exp(-Beta * y)))

        return e

    def __call__(self, params, logits, label, activation, Beta):

        """
            One step update of the inner-loop (derived formulation).
        :param params: model parameters
        :param logits: unnormalized prediction values
        :param label: target class
        :param activation: vector of activations
        :param Beta: smoothness coefficient for non-linearity

        :return:
        """
        # -- error signal
        feedback = {k: v for k, v in params.items() if 'fk' in k}
        e = self.error_signal(logits, label, activation, feedback, Beta)

        # -- weight update
        self.update_rule([*activation, F.softmax(logits, dim=1)], e, params, feedback, self.vec, self.fbk, self.Theta)
