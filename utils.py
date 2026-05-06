import os
import torch

import numpy as np
import sys
# from torchviz import make_dot
from torch.nn import functional as F
from torch.nn.utils import stateless
from contextlib import contextmanager


def log(data, filename, mode='a'):
    """
        Log numeric values.

    :param data: (array-like) Values to write on one line.
    :param filename: (str) Path to the log file.
    :param mode: (str) File mode. Defaults to append ('a').
    """
    with open(filename, mode) as f:
        np.savetxt(f, np.array(data), newline=' ', fmt='%0.6f')
        f.writelines('\n')


def graph_visualizer(logits, params, res_dir, name):
    """
        Save the computation graph.

    Requires make_dot from torchviz. Exits after saving the PDF.

    :param logits: (torch.Tensor) Model outputs before softmax.
    :param params: (dict) Named model parameters.
    :param res_dir: (str) Output directory.
    :param name: (str) Suffix for the graph filename.
    """
    # -- render computation graph
    make_dot(logits, params=params).render(f'{res_dir}/comp_grph_{name}', format='pdf')

    # -- exit the program
    sys.exit()


@contextmanager
def my_profiler(function_name='.', quit_code=True):
    """
        Profile a code block.

    :param function_name: (str) Label for the profiling output.
    :param quit_code: (bool) Exit after printing results. Defaults to True.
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


def store_reconstructions_layer9(activation, x, W, res_dir, bc_idx, rec_mode='R'):
    """
        Save layer 9 reconstructions.

    Save selected inputs and reconstructions as PNG and NumPy files.

    :param activation: (list) Layer activations, starting with the input.
    :param x: (torch.Tensor) Images of shape (batch, 1, 28, 28).
    :param W: (dict) Forward weights in layer order, including the classifier.
    :param res_dir: (str) Output directory.
    :param bc_idx: (int) Batch index used in filenames.
    :param rec_mode: (str) Use optimal linear maps ('R', default) or
        transposed forward weights ('W').
    """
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
        Compute explained variance ratios.

    :param EVs: (dict) Layerwise ratios to update in place.
    :param obs: (torch.Tensor) Observations of shape (samples, features).
    :param i: (int) Layer index.
    :return: dict: The updated EVs dictionary with each covariance
        eigenvalue divided by the total variance.
    """
    # -- compute covariance matrix
    cov = torch.cov(obs.T)

    # -- compute explained variance
    eigs = torch.linalg.eigvalsh(cov)
    total_var = sum(eigs)
    EVs[f'layer{i}'] = [(eig / total_var).item() for eig in reversed(list(eigs))]

    return EVs


def stats(test_x, test_label, model, loss_func, res_dir, params, Beta, bc_idx,
          Theta, save_dist, device, OptimAdpt, log_stats=True):
    """
        Compute test loss and accuracy.

    Log additional statistics and reconstructions when log_stats is enabled.

    :param test_x: (torch.Tensor) Fixed batch of test images.
    :param test_label: (torch.Tensor) Class labels for the test images.
    :param model: (nn.Module) Feedforward model to evaluate.
    :param loss_func: (callable) Classification loss function.
    :param res_dir: (str) Directory for statistics and reconstructions.
    :param params: (dict) Current forward and feedback weights.
    :param Beta: (float) Softplus parameter used to compute error signals.
    :param bc_idx: (int) Current training batch index.
    :param Theta: (list) Plasticity coefficients for the update norms.
    :param save_dist: (bool) Save explained variance ratios for hidden
        activations and their reconstructions. Also save reconstructed
        images for nine hidden layers and 28 x 28 grayscale inputs.
    :param device: (torch.device) Device for evaluation.
    :param OptimAdpt: (MyOptimizer) Optimizer that computes error signals.
    :param log_stats: (bool) Log residual errors, update norms and signal
        norms. If False, skip all extra statistics and reconstructions.
    :return: tuple: Test loss (torch.Tensor) and accuracy (float).
    """
    x, label = test_x.to(device), test_label.to(device)

    # -- predict
    y, logits = stateless.functional_call(model, params, x)

    # -- accuracy
    pred = F.softmax(logits, dim=1).argmax(dim=1)
    acc = torch.eq(pred, label).sum().item() / len(label)

    # -- loss
    loss = loss_func(logits, label.ravel())
    if not log_stats:
        return loss, acc

    with torch.no_grad():

        # -- fetch activations
        activation = [*y, F.softmax(logits, dim=1)]
        W = {k: v for k, v in params.items() if 'fd' in k}

        # -- residual error
        log([((activation[i] - torch.matmul(activation[i+1], w)).norm(dim=1) ** 2).mean().cpu().item()
             for i, w in enumerate(W.values())], f'{res_dir}/res_err.txt')

        # -- error signal
        feedback = {k: v for k, v in params.items() if 'fk' in k}
        e = OptimAdpt.error_signal(logits, label, y, feedback, Beta)

        # -- compute update magnitudes
        oja_coeff = Theta[2] if len(Theta) > 2 else 0.0
        dW_BP_norm, dW_oja_norm, dW_norm = [], [], []
        for i, w_ in enumerate(W.values()):
            dW_BP = torch.matmul(e[i + 1].T, activation[i])
            dW_oja = (torch.matmul(activation[i + 1].T, activation[i]) -
                      torch.matmul(torch.matmul(activation[i + 1].T, activation[i + 1]), w_))
            dW = - Theta[0] * dW_BP - oja_coeff * dW_oja

            dW_BP_norm.append(abs(Theta[0]) * torch.norm(dW_BP).item())
            dW_oja_norm.append(abs(oja_coeff) * torch.norm(dW_oja).item())
            dW_norm.append(torch.norm(dW).item())

        log(dW_BP_norm, f'{res_dir}/dW_BP_norm.txt')
        log(dW_oja_norm, f'{res_dir}/dW_oja_norm.txt')
        log(dW_norm, f'{res_dir}/dW_norm.txt')

        # -- signal norms
        log([y_.norm(dim=1).mean().item() for y_ in activation], f'{res_dir}/y_norm.txt')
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

            # -- compute reconstructed activation EVs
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
            for i in range(len(activation) - 2):
                # Start with the activations at layer -2.
                rec = activation[-2].clone()
                for j in range(len(activation) - 2, i, -1):
                    rec = torch.matmul(rec, R_stars[j-1].T)

                EVs_rec = compute_EVs(EVs_rec, rec, j - 1)
                log(EVs_rec[f'layer{j-1}'], f'{res_dir}/EVs_rec_{j-1}.txt')

    return loss, acc
