import os
import re
import torch

import numpy as np
import matplotlib.pyplot as plt
import sys
# from torchviz import make_dot
from torch.nn import functional as F
from torch.nn.utils import _stateless
# from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import kurtosis, skew
from contextlib import contextmanager


def log(data, filename):
    with open(filename, 'a') as f:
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


def stats(test_loader, model, loss_func, res_dir, params, Beta, bc_idx, Theta, vec, dw_old, W0):
    for x, label in test_loader:

        # -- predict
        y, logits = _stateless.functional_call(model, params, x)

        # graph_visualizer(logits, params, res_dir, 'eHebb')

        # -- accuracy
        pred = F.softmax(logits, dim=1).argmax(dim=1)
        acc = torch.eq(pred, label).sum().item() / len(label)

        # -- loss
        loss = loss_func(logits, label.ravel())

        """
            project w on stiefel manifold

        Projects w on stiefel manifold and computes the new activations and logits.
        """
        # -- project w on stiefel manifold using SVD. Note: This is for BP only.
        # params_proj = {k: torch.svd(v.clone())[2].T for k, v in params.items()}
        # params_proj = {k: torch.matmul(torch.svd(v.clone())[0], torch.svd(v.clone())[2].T) for k, v in params.items()}

        # params_proj = {}
        # for k, v in params.items():
        #     U_, Sigma_, V_ = torch.linalg.svd(v.clone())
        #
        #     # -- initialize a matrix with same size as v
        #     v_proj = torch.zeros_like(v)
        #
        #     for i in range(len(Sigma_)):
        #         v_proj += torch.matmul(U_[:, i].unsqueeze(1), V_[i, :].unsqueeze(0))
        #     params_proj[k] = v_proj

        # -- predict
        # y_proj, logits_proj = _stateless.functional_call(model, params_proj, x)

        # -- compute distance ||w - w_proj||
        # log([torch.linalg.norm(w - w_proj) for (k, w), (_, w_proj) in zip(params.items(), params_proj.items())
        #      if 'fd' in k], f'{res_dir}/w_dist.txt')

        # -- compute ||w_proj w_proj.T-I||
        # orth_err = []
        # for k, w in params_proj.items():
        #     if 'fd' in k:
        #         orth_err.append((torch.matmul(w, w.T) - torch.eye(w.shape[0])).norm())
        # log(orth_err, f'{res_dir}/orth_err_proj.txt')

        with torch.no_grad():
            # """
            #     Modulatory signal stats
            #
            # Computes and stores statistics of the modulatory signal (errors)
            # distribution, such as mean, variance, skewness, and kurtosis. It also
            # calculates the mean over standard deviation and the mean of the norm over
            # the mini-batch. Additionally, it saves error signals at iterations 5 and
            # 5005.
            #
            # Furthermore, it computes the angle between the modulatory signal (error)
            # in the test and its corresponding backproped counterpart. Moreover, it
            # calculates the ratio between the norm of the error and its backproped
            # analog.
            # """
            # -- compute modulatory signals
            feedback = {k: v for k, v in params.items() if 'fk' in k}
            e = [F.softmax(logits) - F.one_hot(label, num_classes=logits.shape[1])]
            for y_, i in zip(reversed(y), reversed(list(feedback))):
                e.insert(0, torch.matmul(e[0], feedback[i]) * (1 - torch.exp(-Beta * y_)))
            #
            # # -- compute backprop modulatory signals
            # e_sym = [e[-1]]
            W = {k: v for k, v in params.items() if 'fd' in k}
            # todo: compute SVDs
            # sigma_4 = 1
            # sigma_1_vec, sigma_2_vec, sigma_3_vec, sigma_4_vec = [], [], [], []
            # sv_W_var, sv_W_mean, sv_dSig_var, sv_dSig_mean = [], [], [], []
            # sv_J_max, sv_J_mean, sv_J_var = [], [], []
            # for y_, i in zip(reversed(y), reversed(list(W))):
            #     if torch.cuda.is_available():
            #         device = 'cuda'
            #     else:
            #         device = 'cpu'

            #     # Spectral norm of the nonlinear operator gradient (Mean of maximum singular values over 100 test data)
            #     SV_dSig = torch.linalg.svdvals(torch.diag_embed((1 - torch.exp(-Beta * y_.to(device)))))
            #     sigma_1 = torch.mean(torch.max(SV_dSig, dim=1).values).to('cpu')
            #     sigma_1_vec.append(sigma_1.item())

            #     sv_dSig_var.append(torch.var(SV_dSig).item())
            #     sv_dSig_mean.append(torch.mean(SV_dSig).item())

            #     # -- Spectral norm of the linear operator
            #     SV_W = torch.linalg.svdvals(W[i].to(device))
            #     sigma_2 = torch.max(SV_W).to('cpu')
            #     sigma_2_vec.append(sigma_2.item())

            #     sv_W_var.append(torch.var(SV_W).item())
            #     sv_W_mean.append(torch.mean(SV_W).item())

            #     # -- Jacobian SV
            #     Jacobian = torch.matmul(torch.diag_embed(1 - torch.exp(-Beta * y_)), W[i].T)
            #     SV_J = torch.linalg.svdvals(Jacobian.to(device))

            #     sv_J_max.append(torch.mean(torch.max(SV_J, dim=1).values).item())
            #     sv_J_mean.append(torch.mean(SV_J).item())
            #     sv_J_var.append(torch.var(SV_J).item())

            #     # -- Bound for spectral norm of Jacobian
            #     sigma_3 = sigma_1 * sigma_2
            #     sigma_3_vec.append(sigma_3.item())

            #     # -- Bound for spectral norm of gradient
            #     sigma_4 *= sigma_3
            #     sigma_4_vec.append(sigma_4.item())

            # log(sigma_1_vec, f'{res_dir}/sigma_1_vec.txt')
            # log(sigma_2_vec, f'{res_dir}/sigma_2_vec.txt')
            # log(sigma_3_vec, f'{res_dir}/sigma_3_vec.txt')
            # log(sigma_4_vec, f'{res_dir}/sigma_4_vec.txt')
            # log(sv_W_var, f'{res_dir}/sv_W_var.txt')
            # log(sv_W_mean, f'{res_dir}/sv_W_mean.txt')

            # log(sv_dSig_var, f'{res_dir}/sv_dSig_var.txt')
            # log(sv_dSig_mean, f'{res_dir}/sv_dSig_mean.txt')

            # log(sv_J_max, f'{res_dir}/sv_J_max.txt')
            # log(sv_J_mean, f'{res_dir}/sv_J_mean.txt')
            # log(sv_J_var, f'{res_dir}/sv_J_var.txt')

            # for y_, i in zip(reversed(y), reversed(list(W))):
            #     e_sym.insert(0, torch.matmul(e_sym[0], W[i]) * (1 - torch.exp(-Beta * y_)))
            #
            # log([measure_angle(e_FA.mean(dim=0), e_BP.mean(dim=0)) for e_FA, e_BP in zip(e, e_sym)],
            #     f'{res_dir}/e_ang.txt')
            #
            # # -- Compute Modulatory Signal for projected weights
            # feedback_proj = {k: v for k, v in params_proj.items() if 'fk' in k}
            # e_proj = [F.softmax(logits_proj) - F.one_hot(label, num_classes=logits_proj.shape[1])]
            # for y_, i in zip(reversed(y_proj), reversed(list(feedback_proj))):
            #     e_proj.insert(0, torch.matmul(e_proj[0], feedback_proj[i]) * (1 - torch.exp(-Beta * y_)))
            #
            """
                Weight update stats
            
            Computes the mean, variance, standard deviation, and norm of the
            pseudo-gradient update term.
            
            Then, we look at the statistics of the weight updates. We compute the
            weight updates for all layers based on the plasticity rule and log
            the mean, standard deviation, and variance of the weight updates to
            files.
            """
            if torch.cuda.is_available():
                device = 'cuda'
            else:
                device = 'cpu'

            # -- compute and store pseudo-gradient term
            pseudo_grad = [torch.matmul(e_post.T, y_pre) for y_pre, e_post in zip(y, e[1:])]
            # log([abs(Theta[0]) * torch.linalg.norm(g) for g in pseudo_grad], f'{res_dir}/pseudo_norm.txt')
            
            # -- compute and store Oja's Subspace term
            if '9' in vec:
                Oja = [torch.matmul(y_post.T, y_pre) - torch.matmul(torch.matmul(y_post.T, y_post), w)
                       for y_pre, y_post, w in zip(y, [*y[1:], F.softmax(logits, dim=1)], W.values())]
                # log([abs(Theta[2]) * torch.linalg.norm(Oja_) for Oja_ in Oja], f'{res_dir}/Oja_norm.txt')
            
            # # -- compute the angle between the Oja's rule and the line connecting W to W_proj
            # ww_proj_oja_angle = []
            # for w, w_proj, oja_ in zip(params.values(), params_proj.values(), Oja):
            #     ww_proj = w_proj - w
            #     ww_proj_oja_angle.append(measure_angle(ww_proj.flatten(), oja_.flatten()))
            #
            # log(ww_proj_oja_angle, f'{res_dir}/ww_proj_oja_angle.txt')
            #
            # -- compute and store aggregated update term
            dw = []
            sv_PG_max, sv_PG_mean, sv_PG_var = [], [], []
            sv_Oja_max, sv_Oja_mean, sv_Oja_var = [], [], []
            for i, g in enumerate(pseudo_grad):
                dw.append(-Theta[0] * g)
                SV_PG = torch.linalg.svdvals(g.to(device))
                sv_PG_max.append(torch.max(SV_PG).item())
                sv_PG_mean.append(torch.mean(SV_PG).item())
                sv_PG_var.append(torch.var(SV_PG).item())
                if '9' in vec:
                    dw[i] -= Theta[2] * Oja[i]
                    SV_Oja = torch.linalg.svdvals(Oja[i].to(device))
                    sv_Oja_max.append(torch.max(SV_Oja).item())
                    sv_Oja_mean.append(torch.mean(SV_Oja).item())
                    sv_Oja_var.append(torch.var(SV_Oja).item())

            log(sv_PG_max, f'{res_dir}/sv_PG_max.txt')
            log(sv_PG_mean, f'{res_dir}/sv_PG_mean.txt')
            log(sv_PG_var, f'{res_dir}/sv_PG_var.txt')
            
            log(sv_Oja_max, f'{res_dir}/sv_Oja_max.txt')
            log(sv_Oja_mean, f'{res_dir}/sv_Oja_mean.txt')
            log(sv_Oja_var, f'{res_dir}/sv_Oja_var.txt')
            # -- compute SVD of dW

            # log([torch.linalg.norm(dw_) for dw_ in dw], f'{res_dir}/dw_norm.txt')
            #
            # # -- compute angle between pseudo-gradient and Oja's Subspace term
            # log([measure_angle(-Theta[0] * v1.flatten(), -Theta[2] * v2.flatten()) for v1, v2 in zip(pseudo_grad, Oja)],
            #     f'{res_dir}/pseudo_Oja_angle.txt')
            #
            # # -- compute angle between pseudo-gradient and the overall update term
            # log([measure_angle(-Theta[0] * v1.flatten(), v2.flatten()) for v1, v2 in zip(pseudo_grad, dw)],
            #     f'{res_dir}/pseudo_dw_angle.txt')
            #
            # # -- compute angle between Oja's Subspace term and the overall update term
            # log([measure_angle(-Theta[2] * v1.flatten(), v2.flatten()) for v1, v2 in zip(Oja, dw)],
            #     f'{res_dir}/Oja_dw_angle.txt')
            #
            # """
            #     Compute projected update terms
            #
            # Computes the projected update terms on the tangent space of the Stiefel
            # manifold for all layers. Then, we compute the angle between the projected
            # update terms and the original term.
            # """
            # pseudo_proj, Oja_proj, dw_proj = [], [], []
            # for i, (pseudo_grad_, w) in enumerate(zip(pseudo_grad, W.values())):
            #     # -- project pseudo-gradient on the tangent space of the Stiefel manifold
            #     A = torch.matmul(w.T, -Theta[0] * pseudo_grad_)
            #     pseudo_proj.append(-Theta[0] * pseudo_grad_ - torch.matmul(w, 0.5 * (A + A.T)))
            #
            #     # -- project Oja on the tangent space of the Stiefel manifold
            #     if '9' in vec:
            #         A = torch.matmul(w.T, -Theta[2] * Oja[i])
            #         Oja_proj.append(-Theta[2] * Oja[i] - torch.matmul(w, 0.5 * (A + A.T)))
            #
            #     # -- project aggregated update on the tangent space of the Stiefel manifold
            #     A = torch.matmul(w.T, dw[i])
            #     dw_proj.append(dw[i] - torch.matmul(w, 0.5 * (A + A.T)))
            #
            # # -- compute angle between update rules and their projected term
            # log([measure_angle(v1.flatten(), -Theta[0] * v2.flatten()) for v1, v2 in zip(pseudo_proj, pseudo_grad)],
            #     f'{res_dir}/pseudo_proj_angle.txt')
            # log([measure_angle(v1.flatten(), -Theta[2] * v2.flatten()) for v1, v2 in zip(Oja_proj, Oja)],
            #     f'{res_dir}/Oja_proj_angle.txt')
            # log([measure_angle(v1.flatten(), v2.flatten()) for v1, v2 in zip(dw_proj, dw)],
            #     f'{res_dir}/dw_proj_angle.txt')
            #
            # # -- compute angle between projected terms
            # log([measure_angle(v1.flatten(), v2.flatten()) for v1, v2 in zip(Oja_proj, dw_proj)],
            #     f'{res_dir}/Oja_dw_proj_angle.txt')
            # log([measure_angle(v1.flatten(), v2.flatten()) for v1, v2 in zip(pseudo_proj, dw_proj)],
            #     f'{res_dir}/pseudo_dw_proj_angle.txt')
            # log([measure_angle(v1.flatten(), v2.flatten()) for v1, v2 in zip(pseudo_proj, Oja_proj)],
            #     f'{res_dir}/pseudo_Oja_proj_angle.txt')
            #
            # # -- compute norm of the projected terms
            # log([torch.linalg.norm(v) for v in pseudo_proj], f'{res_dir}/pseudo_grad_proj_norm.txt')
            # log([torch.linalg.norm(v) for v in Oja_proj], f'{res_dir}/Oja_proj_norm.txt')
            # log([torch.linalg.norm(v) for v in dw_proj], f'{res_dir}/dw_proj_norm.txt')
            #
            # # -- compute the angle between F_Oja and pseudo_proj
            # log([measure_angle(v1.flatten(), v2.flatten()) for v1, v2 in zip(dw, pseudo_proj)],
            #     f'{res_dir}/Riemann_grad_F_Oja_angle.txt')
            #
            # """
            #     Compute projected update terms at W_proj
            #
            # Computes the projected update terms on the tangent space of the Stiefel
            # manifold computed using W_proj for all layers. Then, we compute the angle
            # between the projected update terms and the original term.
            # """
            # # -- compute pseudo-gradient at W_proj
            # pseudo_grad_W_proj = [torch.matmul(e_post.T, y_pre) for y_pre, e_post in zip(y_proj, e_proj[1:])]
            #
            # pseudo_proj_W_proj, Oja_proj_W_proj, dw_proj_W_proj = [], [], []
            # for i, (pseudo_grad_, w) in enumerate(zip(pseudo_grad_W_proj, params_proj.values())):
            #     # -- project pseudo-gradient computed at W_proj on the tangent space of the Stiefel manifold at W_proj
            #     A = torch.matmul(w.T, - pseudo_grad_)
            #     pseudo_proj_W_proj.append(- pseudo_grad_ - torch.matmul(w, 0.5 * (A + A.T)))
            #
            #     # -- project Oja on the tangent space of the Stiefel manifold at W_proj
            #     if '9' in vec:
            #         A = torch.matmul(w.T, -Theta[2] * Oja[i])
            #         Oja_proj_W_proj.append(-Theta[2] * Oja[i] - torch.matmul(w, 0.5 * (A + A.T)))
            #
            #     # -- project aggregated update on the tangent space of the Stiefel manifold at W_proj
            #     A = torch.matmul(w.T, dw[i])
            #     dw_proj_W_proj.append(dw[i] - torch.matmul(w, 0.5 * (A + A.T)))
            #
            # # -- compute angle between update rules and their projected term
            # log([measure_angle(v1.flatten(), -Theta[0] * v2.flatten()) for v1, v2 in zip(pseudo_proj_W_proj, pseudo_grad)],
            #     f'{res_dir}/pseudo_proj_W_proj_angle.txt')
            # log([measure_angle(v1.flatten(), -Theta[2] * v2.flatten()) for v1, v2 in zip(Oja_proj_W_proj, Oja)],
            #     f'{res_dir}/Oja_proj_W_proj_angle.txt')
            # log([measure_angle(v1.flatten(), v2.flatten()) for v1, v2 in zip(dw_proj_W_proj, dw)],
            #     f'{res_dir}/dw_proj_W_proj_angle.txt')
            #
            # # -- compute the angle between F_Oja and Riemannian gradient at W_proj
            # log([measure_angle(v1.flatten(), v2.flatten()) for v1, v2 in zip(dw, pseudo_proj_W_proj)],
            #     f'{res_dir}/Riemann_grad_F_Oja_W_proj_angle.txt')

            """
                orthonormality error 

            Measure the orthonormality error ||wwT-I|| for the weight matrices of all
            layers.
            """
            orth_err = []
            for w in W.values():
                orth_err.append((torch.matmul(w, w.T) - torch.eye(w.shape[0])).norm())
            log(orth_err, f'{res_dir}/orth_err.txt')

            """ 
                Oja's error

            Measure deviation from the stable solution of the Oja's rule.
            """
            log([(y[i] - torch.matmul(torch.matmul(y[i], w.T), w)).norm(dim=1).mean() ** 2
                 for i, w in enumerate(W.values())], f'{res_dir}/ort.txt')

    return loss, acc, dw_old  # fixme: return dw


class Plot:
    def __init__(self, res_dir):
        self.res_dir = res_dir
        # self.colors = ['lightcoral', 'lightsalmon', 'lightyellow', 'lightgreen', 'lightblue', 'lightteal']
        # self.edgecolors = ['red', 'orange', 'yellow', 'green', 'blue', 'teal']
        self.colors = ['lightcoral', 'lightsalmon', 'lightyellow', 'lightgreen', 'lightblue', 'lightteal', 'lightpink',
                       'lightorange', 'lightviolet', 'lightgray']
        self.edgecolors = ['red', 'orange', 'yellow', 'green', 'blue', 'teal', 'pink', 'gold', 'lime', 'navy']

    @staticmethod
    def comp_moving_avg(vector, period):
        """
            Compute moving average.
        """
        ret = np.cumsum(vector, dtype=float)
        ret[period:] = ret[period:] - ret[:-period]

        return ret[period - 1:] / period

    def compute_yrange(self, z):
        # -- Compute the 25th and 75th percentiles
        q25, q75 = np.percentile(z, [25, 98])

        # -- Compute the inter-quartile range
        iqr = q75 - q25

        # -- Compute the upper and lower bounds
        upper_bound = q75 + (1.5 * iqr)
        lower_bound = -0.1

        return [lower_bound, upper_bound]

    def loss(self):
        """
            Plot the loss
        """
        # -- load data
        loss = np.loadtxt(f'{self.res_dir}/loss.txt')

        # -- plot
        plt.plot(range(len(loss)), loss)
        plt.title('Loss')
        plt.savefig(f'{self.res_dir}/loss', bbox_inches='tight')
        plt.close()

    def cond_no(self):
        """
            Plot condition number of Hessian for layer W_{3,4}
        """
        # -- load data
        loss = np.loadtxt(f'{self.res_dir}/cond_no.txt')

        per = 11
        z = self.comp_moving_avg(loss, period=per)
        plt.plot(np.array(range(len(z))) + int((per - 1) / 2), z)

        # -- plot
        # plt.plot(range(len(loss)), loss)
        plt.ylim([0.2e9, 1.2e9])
        plt.title('Condition number')
        plt.savefig(f'{self.res_dir}/cond_no', bbox_inches='tight')
        plt.close()

    def accuracy(self):
        """
            Plot the accuracy
        """
        # -- load data
        acc = np.loadtxt(f'{self.res_dir}/acc.txt')

        # -- plot
        plt.plot(range(len(acc)), acc)
        plt.ylim([0, 1])
        plt.title('Accuracy')
        plt.savefig(f'{self.res_dir}/acc', bbox_inches='tight')
        plt.close()

    def plot_stats(self, filename, label_func, title, cols=None, ylim='auto'):
        """
            Plot per weight and per layer statistics
        """
        # -- load data
        z = np.loadtxt(f'{self.res_dir}/{filename}.txt')

        # -- plot
        if cols is None:
            cols = range(len(z[0]))
        else:
            pass
        for i in cols:
            plt.plot(range(len(z)), z[:, i], color=self.edgecolors[i], label=label_func(i))

        # -- store
        plt.legend()
        if ylim is 'auto':
            plt.ylim(self.compute_yrange(z))
        elif ylim is None:
            pass
        else:
            plt.ylim(ylim)
        plt.title(title)
        plt.savefig(f'{self.res_dir}/{filename}', bbox_inches='tight')
        plt.close()

    def plot_dist(self, variable, idx, xlabel, xlim, label_func):
        """
            Plot the distribution of the gradients and activations for each layer
        """
        # Read in the data from the file
        with open(f'{self.res_dir}/{variable}_{idx}.txt', 'r') as f:
            data = [[float(num) for num in line.split()] for line in f]

        # Create a figure and axis object
        fig, ax = plt.subplots()

        # Loop through each row and plot the distribution
        for i, row in enumerate(data):
            n, bins = np.histogram(row, bins=500, density=True)

            # Compute bin centers
            bin_centers = (bins[:-1] + bins[1:]) / 2

            # Plot bin center vs bin frequency

            # define label as a function of the variable and index
            ax.plot(bin_centers, n, color=self.edgecolors[i], label=label_func(variable, i))

        # Set axis labels and legend
        ax.set_xlabel(xlabel)
        ax.set_ylabel('Frequency')
        ax.legend()

        plt.xlim(xlim)
        plt.ylim([0, 50])

        # Show the plot
        plt.savefig(f'{self.res_dir}/dist_{variable}_{idx}', bbox_inches='tight')
        plt.close()

    def __call__(self, *args, **kwargs):

        # -- performance
        self.loss()
        self.accuracy()

        label_func = lambda x: r'$y_{}$'.format(x)
        # label_func_e = lambda x: r'$e_{}$'.format(x)

        # -- Plot orthonormality and Oja's error
        label_func_w = lambda x: r'$w_{{{},{}}}$'.format(x, x + 1)
        # self.plot_stats('orth_err_proj', label_func_w, 'orth_err_proj', ylim=[0, 15])
        # self.plot_stats('w_dist', label_func_w, 'w_dist', ylim=[0, 15])

        # -- plot singular value
        # self.plot_stats('sigma_1_vec', label_func, 'sigma_1_vec', ylim=[0.95, 1.01])
        # self.plot_stats('sigma_2_vec', label_func_w, 'sigma_2_vec', ylim=[1, 4])
        # self.plot_stats('sigma_3_vec', label_func, 'sigma_3_vec', ylim=[1, 4])
        # self.plot_stats('sigma_4_vec', label_func_w, 'sigma_4_vec', ylim=[1, 1000])
        # self.plot_stats('sv_W_var', label_func_w, 'sv_W_var', ylim=[0.0, 0.3])
        # self.plot_stats('sv_W_mean', label_func_w, 'sv_W_mean', ylim=[0.8, 1.5])

        # self.plot_stats('sv_dSig_var', label_func, 'sv_dSig_var')
        # self.plot_stats('sv_dSig_mean', label_func, 'sv_dSig_mean')

        # self.plot_stats('sv_j_var', label_func_w, 'sv_j_var')
        # self.plot_stats('sv_j_mean', label_func_w, 'sv_j_mean')
        # self.plot_stats('sv_j_max', label_func_w, 'sv_j_max')
        #
        self.plot_stats('sv_PG_var', label_func_w, 'sv_PG_var')
        self.plot_stats('sv_PG_mean', label_func_w, 'sv_PG_mean')
        self.plot_stats('sv_PG_max', label_func_w, 'sv_PG_max')

        self.plot_stats('sv_Oja_var', label_func_w, 'sv_Oja_var')
        self.plot_stats('sv_Oja_mean', label_func_w, 'sv_Oja_mean')
        self.plot_stats('sv_Oja_max', label_func_w, 'sv_Oja_max')
        # # -- Plot norm of update rules Oja's Subspace term
        # self.plot_stats('Oja_norm', label_func_w, 'Oja_norm')
        # self.plot_stats('pseudo_norm', label_func_w, 'pseudo_norm')
        # self.plot_stats('dw_norm', label_func_w, 'dw_norm')
        #
        # # -- Plot angle between update rules and the line connecting weights to their projections
        # self.plot_stats('ww_proj_oja_angle', label_func_w, 'ww_proj_oja_angle', ylim=[0, 110])
        #
        # # -- Plot angle between update rules
        # self.plot_stats('pseudo_Oja_angle', label_func_w, 'pseudo_Oja_angle', ylim=[0, 110])
        # self.plot_stats('pseudo_dw_angle', label_func_w, 'pseudo_dw_angle', ylim=[0, 110])
        # self.plot_stats('Oja_dw_angle', label_func_w, 'Oja_dw_angle', ylim=[0, 110])
        #
        # # -- Plot angle between update rules and their projections
        # self.plot_stats('pseudo_proj_angle', label_func_w, 'pseudo_proj_angle', ylim=[0, 110])
        # self.plot_stats('Oja_proj_angle', label_func_w, 'Oja_proj_angle', ylim=[0, 110])
        # self.plot_stats('dw_proj_angle', label_func_w, 'dw_proj_angle', ylim=[0, 110])
        #
        # # -- Plot angle between projections
        # self.plot_stats('Oja_dw_proj_angle', label_func_w, 'Oja_dw_proj_angle', ylim=[0, 110])
        # self.plot_stats('pseudo_dw_proj_angle', label_func_w, 'pseudo_dw_proj_angle', ylim=[0, 110])
        # self.plot_stats('pseudo_Oja_proj_angle', label_func_w, 'pseudo_Oja_proj_angle', ylim=[0, 110])
        #
        # # -- Plot norm of the projected terms
        # self.plot_stats('pseudo_grad_proj_norm', label_func_w, 'pseudo_grad_proj_norm')
        # self.plot_stats('Oja_proj_norm', label_func_w, 'Oja_proj_norm')
        # self.plot_stats('dw_proj_norm', label_func_w, 'dw_proj_norm')
        #
        # # -- Plot angle between F_Oja and Riemannian gradient
        # self.plot_stats('Riemann_grad_F_Oja_angle', label_func_w, r'angle between $F^{Oja}$ and Riemannian gradient',
        #                 ylim=[0, 110])
        #
        # # -- compute the angle between F_Oja and pseudo_proj
        # self.plot_stats('Riemann_grad_F_Oja_angle', label_func_w, 'Riemann_grad_F_Oja_angle', ylim=[0, 110])
        #
        # # -- compute angle between update rules and their projected term at W_proj
        # self.plot_stats('pseudo_proj_W_proj_angle', label_func_w, 'pseudo_proj_W_proj_angle', ylim=[0, 110])
        # self.plot_stats('Oja_proj_W_proj_angle', label_func_w, 'Oja_proj_W_proj_angle', ylim=[0, 110])
        # self.plot_stats('dw_proj_W_proj_angle', label_func_w, 'dw_proj_W_proj_angle', ylim=[0, 110])
        #
        # # -- compute the angle between F_Oja and Riemannian gradient at W_proj
        # self.plot_stats('Riemann_grad_F_Oja_W_proj_angle', label_func_w, 'Riemann_grad_F_Oja_W_proj_angle',
        #                 ylim=[0, 110])
        self.plot_stats('oja_err', label_func_w, f'Distance from Oja,s solution', ylim=[0, 100])
        self.plot_stats('orth_err', label_func_w, f'Orthonormality error of weight matrices', ylim=[0, 15])


def main(res_dir):
    plot = Plot(res_dir)
    plot()


if __name__ == '__main__':
    res_dir = '/Users/nshervt/Private/Research/PostDoc/MetaPlasticity/Codes/MetaPlasticity/results/figures/results'

    tests = []

    # tests.append('Stiefel/2023-08-07_17-57-01_39')
    # tests.append('Stiefel/2023-08-07_17-57-07_7')
    tests.append('Stiefel/2023-08-07_18-29-01_2')

    for test_dir in tests:
        main(f'{res_dir}/{test_dir}')
