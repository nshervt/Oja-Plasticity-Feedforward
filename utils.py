import os
import re
import torch

import numpy as np
import matplotlib.pyplot as plt
import sys
# from torchviz import make_dot
from torch.nn import functional as F
from torch.nn.utils import _stateless
from sklearn.metrics.pairwise import cosine_similarity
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
           compute Hessian

        *** *** *** *** 
        """
        # for param in [v for k, v in params.items() if 'fd4' in k]:
        #     Hessian = []
        #     grad = torch.autograd.grad(loss, param, retain_graph=True, create_graph=True, allow_unused=True)[0].reshape(-1)
        #     n_params = grad.shape[0]
        #     for j in range(n_params):
        #         hess = torch.autograd.grad(grad[j], param, retain_graph=True, allow_unused=True)[0].reshape(-1)
        #         Hessian.append(hess)
        #
        #     Hessian = torch.stack(Hessian)
        #     cond_no = torch.linalg.cond(Hessian).item()
        #     # print(Hessian.shape, cond_no)
        cond_no = 0
        log([cond_no], f'{res_dir}/cond_no.txt')

        if True: # fixme: fix for conv2D layers
            """ 
                Activation stats

            Computes and stores the activation distribution statistics, including 
            the mean, variance, skewness, and kurtosis. Additionally, it calculates 
            the mean standard deviation and mean norm over the mini-batch. Moreover, 
            it saves activations at iterations 5 and 5005.
            """
            log([y_.mean().item() for y_ in [*y, F.softmax(logits, dim=1)]], f'{res_dir}/y_mean.txt')
            log([torch.var(y_) for y_ in [*y, F.softmax(logits, dim=1)]], f'{res_dir}/y_var.txt')
            log([skew(y_, axis=None) for y_ in [*y, F.softmax(logits, dim=1)]], f'{res_dir}/y_skew.txt')
            log([kurtosis(y_, axis=None) for y_ in [*y, F.softmax(logits, dim=1)]], f'{res_dir}/y_kurt.txt')
            log([y_.norm(dim=1).mean().item() for y_ in [*y, F.softmax(logits, dim=1)]], f'{res_dir}/y_norm.txt')
            log([y_.std(dim=1).mean().item() for y_ in [*y, F.softmax(logits, dim=1)]], f'{res_dir}/y_std.txt')

            if bc_idx % 5000 == 5:
                for y_ in [*y, F.softmax(logits, dim=1)]:
                    log(y_, f'{res_dir}/y_{bc_idx}.txt')

            """ 
                Modulatory signal stats
                
            Computes and stores statistics of the modulatory signal (errors) 
            distribution, such as mean, variance, skewness, and kurtosis. It also 
            calculates the mean over standard deviation and the mean of the norm over 
            the mini-batch. Additionally, it saves error signals at iterations 5 and 
            5005.

            Furthermore, it computes the angle between the modulatory signal (error) 
            in the test and its corresponding backproped counterpart. Moreover, it 
            calculates the ratio between the norm of the error and its backproped 
            analog.
            """
            # -- compute modulatory signals
            feedback = {k: v for k, v in params.items() if 'fk' in k}
            e = [F.softmax(logits) - F.one_hot(label, num_classes=logits.shape[1])]
            for y_, i in zip(reversed(y), reversed(list(feedback))):
                e.insert(0, torch.matmul(e[0], feedback[i]) * (1 - torch.exp(-Beta * y_)))

            log([e_.mean().item() for e_ in e], f'{res_dir}/e_mean.txt')
            log([torch.var(e_) for e_ in e], f'{res_dir}/e_var.txt')
            log([skew(e_, axis=None) for e_ in e], f'{res_dir}/e_skew.txt')
            log([kurtosis(e_, axis=None) for e_ in e], f'{res_dir}/e_kurt.txt')
            log([e_.norm(dim=1).mean().item() for e_ in e], f'{res_dir}/e_norm.txt')
            log([e_.std(dim=1).mean().item() for e_ in e], f'{res_dir}/e_std.txt')

            if bc_idx % 5000 == 5:
                for e_ in e:
                    log(e_, f'{res_dir}/e_{bc_idx}.txt')

            # -- compute backprop modulatory signals
            e_sym = [e[-1]]
            W = {k: v for k, v in params.items() if 'fd' in k}
            for y_, i in zip(reversed(y), reversed(list(W))):
                e_sym.insert(0, torch.matmul(e_sym[0], W[i]) * (1 - torch.exp(-Beta * y_)))

            log([measure_angle(e_FA.mean(dim=0), e_BP.mean(dim=0)) for e_FA, e_BP in zip(e, e_sym)],
                f'{res_dir}/e_ang.txt')
            log([e_FA.norm(dim=1).mean().item() / e_BP.norm(dim=1).mean().item() for e_FA, e_BP in zip(e, e_sym)],
                f'{res_dir}/e_ratio.txt')

            """ 
                Weight stats

            Computes and stores the weight distribution statistics, including the 
            mean, variance, skewness, and kurtosis. Additionally, it calculates 
            the mean standard deviation and mean norm over the mini-batch. Moreover, 
            it saves weight matrices at iterations 5 and 5005.
            """
            log([v.mean().item() for k, v in W.items()], f'{res_dir}/w_mean.txt')
            log([torch.var(v) for k, v in W.items()], f'{res_dir}/w_var.txt')
            log([skew(v, axis=None) for k, v in W.items()], f'{res_dir}/w_skew.txt')
            log([kurtosis(v, axis=None) for k, v in W.items()], f'{res_dir}/w_kurt.txt')
            log([torch.linalg.norm(v) for k, v in W.items()], f'{res_dir}/w_norm.txt')
            log([torch.std(v) for k, v in W.items()], f'{res_dir}/w_std.txt')

            """ 
                Weight update stats
                
            Computes the mean, variance, standard deviation, and norm of the 
            pseudo-gradient update term.
            
            Then, we look at the statistics of the weight updates. We compute the
            weight updates for all layers based on the plasticity rule and log
            the mean, standard deviation, and variance of the weight updates to
            files.        
            """
            # -- compute pseudo-gradient term
            pseudo_grad = [torch.matmul(e_post.T, y_pre) for y_pre, e_post in zip(y, e[1:])]

            log([torch.mean(g) for g in pseudo_grad], f'{res_dir}/pseudo_mean.txt')
            log([torch.var(g) for g in pseudo_grad], f'{res_dir}/pseudo_var.txt')
            log([torch.linalg.norm(g) for g in pseudo_grad], f'{res_dir}/pseudo_norm.txt')
            log([torch.std(g) for g in pseudo_grad], f'{res_dir}/pseudo_std.txt')

            if bc_idx % 5000 == 5:
                for g in pseudo_grad:
                    log(g, f'{res_dir}/pseudo_{bc_idx}.txt')

            # -- compute eHebb term
            if '2' in vec:
                eHebb = [torch.matmul(e_post.T, e_pre) for e_pre, e_post in zip(e[:-1], e[1:])]

                log([torch.mean(eHebb_) for eHebb_ in eHebb], f'{res_dir}/eHebb_mean.txt')
                log([torch.var(eHebb_) for eHebb_ in eHebb], f'{res_dir}/eHebb_var.txt')
                log([torch.linalg.norm(eHebb_) for eHebb_ in eHebb], f'{res_dir}/eHebb_norm.txt')
                log([torch.std(eHebb_) for eHebb_ in eHebb], f'{res_dir}/eHebb_std.txt')

            # -- compute Oja's Subspace term
            if '9' in vec:
                Oja = [torch.matmul(y_post.T, y_pre) - torch.matmul(torch.matmul(y_post.T, y_post), w)
                       for y_pre, y_post, w in zip(y, [*y[1:], F.softmax(logits, dim=1)], W.values())]

                log([torch.mean(Oja_) for Oja_ in Oja], f'{res_dir}/Oja_mean.txt')
                log([torch.var(Oja_) for Oja_ in Oja], f'{res_dir}/Oja_var.txt')
                log([torch.linalg.norm(Oja_) for Oja_ in Oja], f'{res_dir}/Oja_norm.txt')
                log([torch.std(Oja_) for Oja_ in Oja], f'{res_dir}/Oja_std.txt')

            # -- compute aggregated update term
            dw = []
            for i, g in enumerate(pseudo_grad):
                dw.append(Theta[0] * g)
                if '2' in vec:
                    dw[i] += Theta[1] * eHebb[i]
                if '9' in vec:
                    dw[i] += Theta[2] * Oja[i]

            log([torch.mean(dw_) for dw_ in dw], f'{res_dir}/dw_mean.txt')
            log([torch.var(dw_) for dw_ in dw], f'{res_dir}/dw_var.txt')
            log([torch.linalg.norm(dw_) for dw_ in dw], f'{res_dir}/dw_norm.txt')
            log([torch.std(dw_) for dw_ in dw], f'{res_dir}/dw_std.txt')

            # -- compute cosine similarity between two consecutive weight updates
            log([cosine_similarity(v1.view(1, -1), v2.view(1, -1))[0, 0] for v1, v2 in zip(dw, dw_old)],
                f'{res_dir}/dWtdWt1_cosim.txt')

            # -- compute cosine similarity between updated weights and W0 and their distance
            log([cosine_similarity(wt.view(1, -1), w0.view(1, -1))[0, 0] for wt, w0 in zip([w for w in W.values()], W0)],
                f'{res_dir}/WtW0_cosim.txt')
            log([torch.linalg.norm(wt - w0) for wt, w0 in zip([w for w in W.values()], W0)], f'{res_dir}/WtW0_dist.txt')

            """
                Update confusion
                
            We measure the weight update confusion by computing the cosine similarity
            between the weight updates computed by two different mini-batches. 
            """
            # -- compute pseudo-gradient
            ps1 = [torch.matmul(e_post[:50].T, y_pre[:50]) for y_pre, e_post in zip(y, e[1:])]
            ps2 = [torch.matmul(e_post[50:].T, y_pre[50:]) for y_pre, e_post in zip(y, e[1:])]

            # -- compute cosine similarity between weight gradients based on two different mini-batches
            log([cosine_similarity(b1.view(1, -1), b2.view(1, -1))[0, 0] for b1, b2 in zip(ps1, ps2)],
                f'{res_dir}/pseudo_confusion.txt')

            # -- compute eHebb term
            if '2' in vec:
                eH1 = [torch.matmul(e_post[:50].T, e_pre[:50]) for e_pre, e_post in zip(e[:-1], e[1:])]
                eH2 = [torch.matmul(e_post[50:].T, e_pre[50:]) for e_pre, e_post in zip(e[:-1], e[1:])]

                # -- compute cosine similarity between eHebb direction based on two different mini-batches
                log([cosine_similarity(b1.view(1, -1), b2.view(1, -1))[0, 0] for b1, b2 in zip(eH1, eH2)],
                    f'{res_dir}/eHebb_confusion.txt')

            # -- compute Oja's Subspace rule
            if '9' in vec:
                Oj1 = [torch.matmul(y_post[:50].T, y_pre[:50]) -
                       torch.matmul(torch.matmul(y_post[:50].T, y_post[:50]), w)
                       for y_pre, y_post, w in zip(y, [*y[1:], F.softmax(logits, dim=1)], W.values())]
                Oj2 = [torch.matmul(y_post[50:].T, y_pre[50:]) -
                       torch.matmul(torch.matmul(y_post[50:].T, y_post[50:]), w)
                       for y_pre, y_post, w in zip(y, [*y[1:], F.softmax(logits, dim=1)], W.values())]

                # -- compute cosine similarity between Oja direction based on two different mini-batches
                log([cosine_similarity(b1.view(1, -1), b2.view(1, -1))[0, 0] for b1, b2 in zip(Oj1, Oj2)],
                    f'{res_dir}/Oja_confusion.txt')

            # -- compute aggregated update term
            dw_b1, dw_b2 = [], []
            for i, g in enumerate(zip(ps1, ps2)):
                dw_b1.append(Theta[0] * g[0])
                dw_b2.append(Theta[0] * g[1])
                if '2' in vec:
                    dw_b1[i] += Theta[1] * eH1[i]
                    dw_b2[i] += Theta[1] * eH2[i]
                if '9' in vec:
                    dw_b1[i] += Theta[2] * Oj1[i]
                    dw_b2[i] += Theta[2] * Oj2[i]

            # -- compute cosine similarity between the aggregated weight updates based on two different mini-batches
            log([cosine_similarity(b1.view(1, -1), b2.view(1, -1))[0, 0] for b1, b2 in zip(dw_b1, dw_b2)],
                f'{res_dir}/dw_confusion.txt')
            """
            Compare angle between gradian projection into stiefel manifold and Foja
            dw_Foj: Foja
            PGrad: BP gradian
            pstifl: BP projection into stiefel manifold 
            check when e come from ojas update
            """
            # Foja
            ps_ = [torch.matmul(e_post[:100].T, y_pre[:100]) for y_pre, e_post in zip(y, e[1:])]

            Oj_ = [torch.matmul(y_post[:100].T, y_pre[:100]) -
                   torch.matmul(torch.matmul(y_post[:100].T, y_post[:100]), w)
                   for y_pre, y_post, w in zip(y, [*y[1:], F.softmax(logits, dim=1)], W.values())]

            dw_b = []
            for i, g in enumerate(zip(ps_)):
                dw_b.append(Theta[0] * g[0])
                dw_b[i] += Theta[2] * Oj_[i]

            # projection
            PGrad = [torch.matmul(e_post.T, y_pre) for y_pre, e_post in zip(y, e_sym[1:])]

            ang1, ang2, ang3= [], [], []
            for pgrad, w, t in zip(PGrad, W.values(), range(0, 100)):
                #print(t, type(Oj_[t]))
                A = torch.matmul(w.T, pgrad)
                pstifl = pgrad - 0.5 * torch.matmul(w, (A + A.T))
                ang1.append(measure_angle(pstifl.flatten(), pgrad.flatten()))
                ang2.append(measure_angle(pstifl.flatten(), dw_b[t].flatten()))
                ang3.append(measure_angle(dw_b[t].flatten(), pgrad.flatten()))
            log(ang1, f'{res_dir}/ang1.txt')
            log(ang2, f'{res_dir}/ang2.txt')
            log(ang3, f'{res_dir}/ang3.txt')

            """ 
                orthonormality
                
            Compute orthonormality error for the weight matrices.
            """
            log([(y[i] - torch.matmul(torch.matmul(y[i], w.T), w)).norm(dim=1).mean() ** 2
                 for i, w in enumerate(W.values())], f'{res_dir}/ort.txt')

            """ 
                compute ||B||/||W|| for all layers
            
            Navid: The ratio between the norm of the feedback connections and the norm 
            of the feedforward connections is computed for all layers and logged to a 
            file. I found that when using the feedback alignment (F_FA), this ratio is 
            very close to 1 for all layers, which means that there are no signs of 
            vanishing gradients.

            Keeping it for further studies.
            """
            norm_ratio = []
            W = (v for k, v in params.items() if 'fd' in k)  # fixme: change to fd later
            B = (v for k, v in params.items() if 'fk' in k)
            for w, b in zip(W, B):
                norm_ratio.append(torch.linalg.norm(b).item() / torch.linalg.norm(w).item())
            log(norm_ratio, f'{res_dir}/norm_ratio.txt')

            # -- compute ratio e_BP/e_FA
            mod_ratio = []
            for i in range(len(norm_ratio)):
                product = 1
                for j in range(i, len(norm_ratio)):
                    product *= norm_ratio[j]
                mod_ratio.append(product)

            log(mod_ratio, f'{res_dir}/mod_ratio.txt')

    return loss, acc, dw_old # fixme: return dw


class Plot:
    def __init__(self, res_dir):
        self.res_dir = res_dir
        self.colors = ['lightcoral', 'lightsalmon', 'lightyellow', 'lightgreen', 'lightblue', 'lightteal']
        self.edgecolors = ['red', 'orange', 'yellow', 'green', 'blue', 'teal']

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

        for stat in ['mean', 'var', 'skew', 'kurt', 'norm', 'std']:
            # -- activation stats
            label_func = lambda x: r'$y_{}$'.format(x)
            self.plot_stats(f'y_{stat}', label_func, f'{stat} of activations')

            # -- weight stats
            label_func_w = lambda x: r'$w_{{{},{}}}$'.format(x, x+1)
            self.plot_stats(f'w_{stat}', label_func_w, f'{stat} of weights')

            # -- error stats
            label_func_e = lambda x: r'$e_{}$'.format(x)
            self.plot_stats(f'e_{stat}', label_func_e, f'{stat} of error signals')

        for stat in ['ang', 'ratio']:
            self.plot_stats(f'e_{stat}', label_func_e, f'{stat} of error signals and backprop analogs')

        for stat in ['mean', 'var', 'norm', 'std', 'confusion']:
            # -- weight update stats and confusion
            self.plot_stats(f'dw_{stat}', label_func_w, f'{stat} of aggregated update term')
            self.plot_stats(f'pseudo_{stat}', label_func_w, f'{stat} of pseudo-grad update term')
            for rule in ['eHebb', 'Oja']:
                try:
                    self.plot_stats(f'{rule}_{stat}', label_func_w, f'{stat} of {rule} update term')
                except:
                    pass

        # -- orthonormality
        self.plot_stats('ort', label_func_w, f'Orthonormality error of weight matrices')

        # -- ratios
        self.plot_stats('mod_ratio', label_func_e, r'Ratio $\|e_{FA}\|/\|e_{BP}\|$')
        self.plot_stats('norm_ratio', label_func_w, r'Ratio $\|B\|/\|W\|$')

        # -- cosine similarity b/w two consecutive weight updates
        self.plot_stats('dWtdWt1_cosim', label_func_w, 'Cosine similarity b/w two consecutive weight updates')

        # -- distance between updated weights and W0 and their cosine similarity
        self.plot_stats('WtW0_dist', label_func_w, 'Distance between updated weights and W0')
        self.plot_stats('WtW0_cosim', label_func_w, 'Cosine similarity between updated weights and W0')
        # plot projection angles
        self.plot_stats('ang1', label_func_w, 'ang1')
        self.plot_stats('ang2', label_func_w, 'ang2')
        self.plot_stats('ang3', label_func_w, 'ang3')

        # -- distributions
        for i in range(5, 5006, 5000):
            # activations y
            label_func = lambda x, y: r'${}_{}$'.format(x, y)
            self.plot_dist('y', i, 'activations', [-1e-2, 2e-1], label_func)

            # backward gradients e = dL/dz
            self.plot_dist('e', i, 'error', [-1e-1, 1e-1], label_func)

            # weight gradients dL/dw
            label_func = lambda x, y: r'${}_{{{},{}}}$'.format(x, y, y+1)
            self.plot_dist('pseudo', i, 'pseudo-gradient', [-2e-1, 2e-1], label_func)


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
