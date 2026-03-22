import os
import re
import torch

import numpy as np
import sys
# from torchviz import make_dot
from torch.nn import functional as F
from torch.nn.utils import stateless
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import kurtosis, skew
from contextlib import contextmanager


def log(data, filename, mode='a'):
    with open(filename, mode) as f:
        np.savetxt(f, np.array(data), newline=' ', fmt='%0.6f')
        f.writelines('\n')


def normalize_vec(vector):
    """
        normalize input vector.
    """
    return vector / torch.linalg.norm(vector)


def measure_angle(v1, v2):
    """
        Compute angle between two vectors.
    """
    n1 = normalize_vec(v1.squeeze())
    n2 = normalize_vec(v2.squeeze())

    return np.nan_to_num((torch.acos(torch.einsum('i, i -> ', n1, n2)) * 180 / torch.pi).cpu().numpy())


def graph_visualizer(logits, params, res_dir, name):
    """
        Visualize computation graph.

    This function visualize the computation graph leading to the provided model
    output (logits) in terms of the provided model parameters.

    :param logits: (torch.Tensor) The logits produced by the model.
    :param params: (dict) The dictionary containing the model parameters.
    :param res_dir: (str) The path to the directory to save the computation graph.
    :param name: (str) The name of the computation graph.

    :return: None
    """
    # -- render computation graph
    make_dot(logits, params=params).render(f'{res_dir}/comp_grph_{name}', format='pdf')

    # -- exit the program
    sys.exit()


@contextmanager
def my_profiler(function_name='.', quit_code=True):
    """
        Context manager for profiling the meta-learning model.

    This function is used to profile the meta-learning model. It uses the
    `torch.autograd.profiler.profile` function to profile the model and
    prints the results to the console.

    :
    """
    # -- print profiling header
    print(f'\nProfiling {function_name} . . .\n')

    # -- start profiling
    with torch.autograd.profiler.profile(record_shapes=True, profile_memory=True, use_cuda=True) as prof:
        # -- yield to the caller and run the wrapped code
        yield

    # -- print profiling results
    total_memory = prof.total_average()
    print(prof.key_averages().table(sort_by="cpu_memory_usage", row_limit=20))
    print(total_memory)

    # -- quit if quit_code is True
    if quit_code:
        quit()
    else:
        print(f'\nFinished profiling {function_name} . . . . . . . . . . . . . .')


def e_y_func(x, label, model, params, W, Beta):
    # -- compute activations
    y, logits = stateless.functional_call(model, params, x)

    # -- compute errors (BP)
    e_sym = [F.softmax(logits) - F.one_hot(label, num_classes=logits.shape[1])]
    for y_, i in zip(reversed(y), reversed(list(W))):
        e_sym.insert(0, torch.matmul(e_sym[0], W[i]) * (1 - torch.exp(-Beta * y_)))

    return e_sym, [*y, F.softmax(logits, dim=1)]


def store_reconstructions_layer9(activation, x, W, res_dir, bc_idx, rec_mode='R'):
    """Save selected MNIST inputs and layer 9 reconstructions as PNG and NumPy files."""
    from matplotlib.image import imsave

    if rec_mode not in ('R', 'W'):
        raise ValueError("Unknown reconstruction mode, only 'W' and 'R' accepted")

    # -- samples used in Figures 2c and 3
    sample_indices = [7, 13, 2, 12, 48, 27, 82, 29, 47, 26]
    sample_indices = [idx for idx in sample_indices if idx < x.size(0)]
    if not sample_indices:
        return

    layer = 9
    y_rec = activation[layer].clone()

    if rec_mode == 'R':  # optimal linear reconstruction
        for i in reversed(range(layer)):
            Hl = activation[i].T.clone()
            Hl1 = activation[i + 1].T.clone()
            R_star = torch.matmul(torch.matmul(Hl, Hl1.T), torch.linalg.inv(torch.matmul(Hl1, Hl1.T)))
            y_rec = torch.matmul(R_star, y_rec.T).T

    else:  # transposed weights, excluding the classifier
        for key in reversed(list(W)[:-1]):
            y_rec = torch.matmul(W[key].T, y_rec.T).T

    y_rec = y_rec.reshape(x.size(0), 28, 28)
    inputs = x[sample_indices].detach().cpu().numpy()
    reconstructions = y_rec[sample_indices].detach().cpu().numpy()

    # -- save images and raw arrays
    orig_dir = os.path.join(res_dir, 'original_digits')
    rec_dir = os.path.join(res_dir, 'reconstructed_digits')
    os.makedirs(orig_dir, exist_ok=True)
    os.makedirs(rec_dir, exist_ok=True)
    prefix = f'reconstruction_layer9_{rec_mode}_{bc_idx}'

    for idx, original, rec in zip(sample_indices, inputs, reconstructions):
        imsave(os.path.join(orig_dir, f'input_{bc_idx}_{idx}.png'), original[0], cmap='gray')
        imsave(os.path.join(rec_dir, f'{prefix}_{idx}.png'), rec, cmap='gray', vmin=0, vmax=1)

    np.save(os.path.join(orig_dir, f'input_{bc_idx}.npy'), inputs)
    np.save(os.path.join(rec_dir, f'{prefix}.npy'), reconstructions)


def compute_EVs(EVs, obs, i):
    """
        Compute explained variance (EV) for each set of observations.

    This function constructs a covariance matrix for each set of observations
    and computes the explained variance (EV).

    :param EVs: (dict) set of explained variances for different layer
    :param obs: (torch.Tensor) observations
    :param i: (int) layer index

    :return: None
    """
    # -- compute covariance matrix
    cov = torch.cov(obs.T)

    # -- compute explained variance
    eigs = torch.linalg.eigvalsh(cov)
    total_var = sum(eigs)
    EVs[f'layer{i}'] = [(eig / total_var).item() for eig in reversed(list(eigs))]

    return EVs


def stats(test_x, test_label, train_loader, model, loss_func, res_dir, params, Beta, bc_idx, Theta, vec, fbk, x, label,
          save_dist, device, OptimAdpt):
    """
        Compute statistics for the model.
    """
    x, label = test_x.to(device), test_label.to(device)

    # -- predict
    y, logits = stateless.functional_call(model, params, x)

    # -- accuracy
    pred = F.softmax(logits, dim=1).argmax(dim=1)
    acc = torch.eq(pred, label).sum().item() / len(label)

    # -- loss
    loss = loss_func(logits, label.ravel())

    with torch.no_grad():

        # -- compute activations
        activation = [*y, F.softmax(logits, dim=1)]
        W = {k: v for k, v in params.items() if 'fd' in k}

        """ residual error """
        if False:
            log([((activation[i] - torch.matmul(activation[i+1], w)).norm(dim=1) ** 2).mean().cpu().item()
                 for i, w in enumerate(W.values())], f'{res_dir}/res_err.txt')

        """ Compute update magnitudes """
        if True:
            # -- error signal
            feedback = {k: v for k, v in params.items() if 'fk' in k}
            e = OptimAdpt.error_signal(logits, label, y, feedback, Beta)
        if True:
            dW_BP_norm, dW_oja_norm, dW_norm = [], [], []
            for i, w_ in enumerate(W.values()):
                dW_BP = torch.matmul(e[i + 1].T, activation[i])
                dW_oja = (torch.matmul(activation[i + 1].T, activation[i]) -
                          torch.matmul(torch.matmul(activation[i + 1].T, activation[i + 1]), w_))
                dW = - Theta[0] * dW_BP - Theta[2] * dW_oja

                dW_BP_norm.append(abs(Theta[0]) * torch.norm(dW_BP).item())
                dW_oja_norm.append(abs(Theta[2]) * torch.norm(dW_oja).item())
                dW_norm.append(torch.norm(dW).item())

            log(dW_BP_norm, f'{res_dir}/dW_BP_norm.txt')
            log(dW_oja_norm, f'{res_dir}/dW_oja_norm.txt')
            log(dW_norm, f'{res_dir}/dW_norm.txt')

        """ signal norms """
        if False:
            log([y_.norm(dim=1).mean().item() for y_ in activation], f'{res_dir}/y_norm.txt')
        if False:
            log([e_.norm(dim=1).mean().item() for e_ in e], f'{res_dir}/e_norm.txt')

        # -- compute and store activation EVs
        if save_dist:
            # -- reconstruct digits from the ninth hidden layer
            if model.L == 9 and x.shape[1:] == (1, 28, 28):
                for rec_mode in ('R', 'W'):
                    store_reconstructions_layer9(activation, x, W, res_dir, bc_idx, rec_mode)

            EVs = {}
            for i, y_ in enumerate(activation[1:-1], start=1):
                EVs = compute_EVs(EVs, y_, i)
                log(EVs[f'layer{i}'], f'{res_dir}/EVs_{i}.txt')

            """ compute reconstructed activation EVs """
            R_stars = {}
            for j in range(len(activation) - 1):
                # Compute the closed-form solution:
                # R_star = (H_j^T H_{j+1}) (H_{j+1}^T H_{j+1})^{-1}
                R_star = torch.matmul(
                    torch.matmul(activation[j].T, activation[j + 1]),
                    torch.linalg.inv(torch.matmul(activation[j + 1].T, activation[j + 1]))
                )
                R_stars[j] = R_star

            EVs_rec = {}
            for i in range(len(activation)-2):
                # Start with the activations at layer -2.
                rec = activation[-2].clone()
                for j in range(len(activation) - 2, i, -1):
                    rec = torch.matmul(rec, R_stars[j-1].T)

                EVs_rec = compute_EVs(EVs_rec, rec, j-1)
                log(EVs_rec[f'layer{j-1}'], f'{res_dir}/EVs_rec_{j-1}.txt')

    return loss, acc
