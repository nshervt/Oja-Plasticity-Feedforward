import os
import re
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


class Plots:
    def __init__(self, res_dir, show=True):
        self.res_dir = res_dir
        self.show = show

    def comp_moving_avg(self, vector, period):
        """
            Compute moving average.
        :param vector: input data
        :param period: window size
        :return:
        """
        ret = np.cumsum(vector, dtype=float)
        ret[period:] = ret[period:] - ret[:-period]

        return ret[period - 1:] / period

    def vis(self, save_dir, test_name, legend=False, ncol=None, loc=None, ylim=None, xlim=[0, 600], plot_name='{}'):
        """
            Visualize plots.
        :param save_dir: saving directory
        :param test_name: test name (is combined with plot_name)
        :param legend: display legends (Boolean)
        :param ncol: number of columns in legends
        :param loc: location of legends
        :param ylim: y-axis limits
        :param xlim: x-axis limits
        :param plot_name: saving file name (is combined with test_name)
        :return:
        """
        # sns.set(context='paper', style='white', font_scale=1.75, rc={"lines.linewidth": 2.5})
        # sns.set_palette('muted')

        # -- display legends
        if legend:
            plt.legend(ncol=int(ncol or 1), loc=loc, framealpha=0.7)

        # -- plot limits
        if ylim is not None:
            plt.ylim(ylim)
        plt.xlim(xlim)

        # -- plot settings
        # sns.despine()
        # plt.tight_layout()

        # # -- display or store
        # if self.show:
        #     plt.show()
        # else:
        #     plt.savefig(os.path.join(save_dir, plot_name.format(test_name)), bbox_inches='tight')
        # plt.close()

    def plot(self, moving_avg, vector, label=None, color=None, linestyle=None, period=11):
        """
            Plot data.
        :param moving_avg: use moving average for plotting (Boolean)
        :param vector: input data
        :param label: data labels
        :param period: moving average window size
        :return:
        """
        if moving_avg:
            # -- compute moving average
            z = self.comp_moving_avg(vector, period)

            # -- plot
            plt.plot(np.array(range(len(z))) + int((period - 1) / 2), z, label=label, color=color, linestyle=linestyle)
        else:
            # -- plot
            plt.plot(range(len(vector)), vector, label=label, alpha=0.5, color=color, linestyle=linestyle)

    def meta_ang(self, test, save_dir, test_name, labels, verbose=False, color=[None], moving_avg=True, xlim=[0, 600], ylim=[0, 110]):
        """
            plot alignment angles
        :param test: name of the test data's storing folder
        :param save_dir: saving directory
        :param test_name: test name for saving plots
        :param labels: data labels
        :param verbose: only return the angle values (Boolean)
        :param moving_avg: use moving average for plotting (Boolean)
        :param xlim: x-axis limits
        :param ylim: y-axis limits
        :return:
        """
        for folder in [folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test))][0]:
            path = os.path.join(self.res_dir, test, folder)

            # try:
            # -- read angles
            y = np.nan_to_num(np.loadtxt(os.path.join(path, 'e_ang_meta.txt'))).T[:-1]

            if not verbose:
                # -- plot
                for i in range(1, len(y)):
                    self.plot(moving_avg, y[i], label=labels[i-1])

                # -- visualize
                self.vis(save_dir, test_name, legend=True, loc='lower left', ylim=ylim, xlim=xlim,
                         plot_name='{}_alignment')

                self.plot(moving_avg, 90 * np.ones(len(y[i])), color='lightgray', linestyle='dashed', label=None)
            else:
                # -- return averaged angles after a burn-in period
                burn_in = 100
                print(folder, end=':\t')
                for label, ang in zip(labels, y[:, burn_in:].mean(axis=1)):
                    print(label, np.round(ang, decimals=2), sep=': ', end=',\t')
                print()
            # except FileNotFoundError:
            #     pass

    def meta_acc(self, test, save_dir, test_name, legend=False, label=[None], color=[None], moving_avg=True, xlim=[0, 600],
                 ylim=[0, 1], vis=True):
        """
            plot accuracy
        :param test: name of the test data's storing folder
        :param save_dir: saving directory
        :param test_name: test name for saving plots
        :param legend: display legends (Boolean)
        :param labels: data labels
        :param moving_avg: use moving average for plotting (Boolean)
        :param xlim: x-axis limits
        :param ylim: y-axis limits
        :param vis: visualize the plots (Boolean)
        :return:
        """
        for idx, folder in enumerate([folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test))][0]):
            path = os.path.join(self.res_dir, test, folder)

            # -- read accuracy
            y = np.nan_to_num(np.loadtxt(os.path.join(path, 'acc_meta.txt')))

            # -- plot
            self.plot(moving_avg, y, label[idx], color[idx])

        # -- visualize
        if vis:
            self.vis(save_dir, test_name, legend=legend, ylim=ylim, xlim=xlim, plot_name='{}_accuracy')
        else:
            pass

    def meta_loss(self, test, save_dir, test_name, legend=False, label=None, color=[None], moving_avg=True, xlim=[0, 600],
                  ylim=[0, 3], vis=True):
        """
            plot loss
        :param test: name of the test data's storing folder
        :param save_dir: saving directory
        :param test_name: test name for saving plots
        :param legend: display legends (Boolean)
        :param labels: data labels
        :param moving_avg: use moving average for plotting (Boolean)
        :param xlim: x-axis limits
        :param ylim: y-axis limits
        :param vis: visualize the plots (Boolean)
        :return:
        """

        for idx, folder in enumerate([folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test))][0]):
            path = os.path.join(self.res_dir, test, folder)

            # -- read loss
            y = np.nan_to_num(np.loadtxt(os.path.join(path, 'loss_meta.txt')))

            # -- plot

            self.plot(moving_avg, y, label, color[idx])

        # -- visualize
        if vis:
            self.vis(save_dir, test_name, legend=legend, ylim=ylim, xlim=xlim, plot_name='{}_loss')
        else:
            pass

    def meta_param(self, test, vec, meta_idx, save_dir, test_name, label=r'$\theta_{0}$', color=None, xlim=[0, 600],
                   ncol=3, loc=None, ylim=None, vis=True, legend=True):
        """
            plot meta-parameters
        :param test: name of the test data's storing folder
        :param vec: non-zero meta-parameter indices
        :param save_dir: saving directory
        :param test_name: test name for saving plots
        :param label: data labels
        :param color: Theta[0] plot color
        :param xlim: x-axis limits
        :param ylim: y-axis limits
        :return:
        """

        for folder in [folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test))][0]:
            path = os.path.join(self.res_dir, test, folder)

            # -- read meta params
            with open(os.path.join(path, 'params.txt'), 'r') as f:
                strings = re.findall(r'(-?\d+\.\d+|nan|-inf)', f.read())

            y = np.nan_to_num(np.asarray([float(i) for i in strings])).reshape(-1, 12)

            # -- pseudo-grad meta-parameter
            plt.plot(range(len(y)), y[:, 2], label=label, color=color)

            # -- other meta-parameters
            for i, idx in enumerate(vec):
                if meta_idx[i] == 9:  # in response to reviewer #1
                    plt.plot(range(len(y)), -y[:, 2+idx], label=r'$\theta_{{{}}}$'.format(meta_idx[i]))
                else:
                    plt.plot(range(len(y)), y[:, 2+idx], label=r'$\theta_{{{}}}$'.format(meta_idx[i]))

        # -- visualize
        if vis:
            self.vis(save_dir, test_name, legend=legend, ncol=ncol, loc=loc, ylim=ylim, xlim=xlim, plot_name='{}_param')
        else:
            pass

    def meta_orth_err(self, test, labels, save_dir, test_name, moving_avg=True, xlim=[0, 600], ylim=[0, 45000]):
        """
            plot othonormality error
        :param test: name of the test data's storing folder
        :param labels: data labels
        :param save_dir: saving directory
        :param test_name: test name for saving plots
        :param moving_avg: use moving average for plotting (Boolean)
        :param xlim: x-axis limits
        :param ylim: y-axis limits
        :return:
        """

        for folder in [folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test))][0]:
            path = os.path.join(self.res_dir, test, folder)

            # -- read error value
            y = np.nan_to_num(np.loadtxt(os.path.join(path, 'E1_meta.txt'))).T[:-1]

            # -- plot
            for i in range(len(y)):
                self.plot(moving_avg, y[i], label=labels[i])

        # -- visualize
        self.vis(save_dir, test_name, legend=True, ncol=2, loc='upper right', ylim=ylim, xlim=xlim,
                 plot_name='{}_orthonormality')


my_plot = Plots(res_dir='./results', show=False)

sns.set(context='paper', style='white', font_scale=1.85, rc={"lines.linewidth": 2.5})
sns.set_palette('muted')

# -- Fig 1: Benchmarks
plt.subplots(figsize=(14.1, 4.37))

plt.subplot(1, 2, 1)
my_plot.meta_acc('benchmark', './fig_benchmarks', 'fig_benchmarks', legend=True, label=['BP', 'FA', 'bio'],
                 color=['k', 'lightgray', 'r'], vis=True, xlim=[0, 5000])
plt.xlabel('No. training data')
plt.ylabel('Accuracy')
plt.yticks([0, .2, .4, .6, .8, 1])
plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
plt.legend()

plt.subplot(1, 2, 2)
my_plot.meta_ang('benchmark_ang', './fig_benchmarks', 'fig_benchmarks',
                 [r'$\alpha_1$', r'$\alpha_2$', r'$\alpha_3$', r'$\alpha_4$'], xlim=[0, 5000])
plt.xlabel('No. training data')
plt.ylabel('Angle')
plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)

sns.despine()
plt.tight_layout()
plt.savefig('./benchmarks.pdf', bbox_inches='tight')
plt.close()

# -- Fig 3: F_pseudo performance
plt.subplots(figsize=(14.1, 8.5))

plt.subplot(2, 2, 1)
my_plot.meta_acc('F_BP', None, 'F_BP', vis=False, color=['k'])
my_plot.meta_acc('F_pseudo', './fig_F_pseudo_performance', 'F_pseudo', legend=False, vis=True, color=['lightgray'])
plt.xlabel('Episodes')
plt.ylabel('Meta-accuracy')
plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)

plt.subplot(2, 2, 2)
my_plot.meta_loss('F_BP', None, 'F_BP', label='BP', vis=False, color=['k'])
my_plot.meta_loss('F_pseudo', './fig_F_pseudo_performance', 'F_pseudo', legend=True, label='FA', vis=True, color=['lightgray'])
plt.xlabel('Episodes')
plt.ylabel('Meta-loss')
plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)

plt.subplot(2, 2, 3)
my_plot.meta_param('F_BP', [], [], './fig_F_pseudo_convergence', 'F_BP', label='BP', color='k', ncol=1, vis=False)
my_plot.meta_param('F_pseudo', [], [], './fig_F_pseudo_convergence', 'F_pseudo', label='FA', color='lightgray', ylim=[0, 0.024], ncol=1)
plt.xlabel('Episodes')
plt.ylabel('Meta-parameter')
plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)

plt.subplot(2, 2, 4)
my_plot.meta_ang('F_pseudo', './fig_F_pseudo_alignment', 'F_pseudo',
                 [r'$\alpha_1$', r'$\alpha_2$', r'$\alpha_3$', r'$\alpha_4$'])
plt.xlabel('Episodes')
plt.ylabel('Angle')
plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)

sns.despine()
plt.tight_layout()
plt.savefig('./F_pseudo.pdf', bbox_inches='tight')
plt.close()

# -- Figs 4, 5, S2, 7: Performance tests for F_pool, F_eHebb, F_bio, and F_Oja
save_dirs = ['./fig_F_pool', './fig_F_eHebb', './fig_F_bio', './fig_F_Oja']
vec = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [2], [2, 9], [9]]
meta_idx = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [2], [2, 9], [9]]
save_vec = ['./F_pool.pdf', './F_eHebb.pdf', './F_bio.pdf', './F_Oja.pdf']
ncol_vec = [3, 1, 1, 1]
loc_vec = ['lower left', 'center right', 'center right', 'center right']
label_vec = ['pool', 'eHebb', 'bio', 'Oja']

for idx, save_dir in enumerate(save_dirs):
    plt.subplots(figsize=(14.1, 8.5))

    plt.subplot(2, 2, 1)
    my_plot.meta_acc('F_BP', None, 'F_BP', vis=False, color=['k'])
    my_plot.meta_acc('F_pseudo', './fig_F_pseudo_performance', 'F_pseudo', legend=False, vis=True, color=['lightgray'])
    my_plot.meta_acc(save_dir[6:], save_dir, save_dir[6:], color=['r'])
    plt.xlabel('Episodes')
    plt.ylabel('Meta-accuracy')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)

    plt.subplot(2, 2, 2)
    my_plot.meta_loss('F_BP', None, 'F_BP', label='BP', vis=False, color=['k'])
    my_plot.meta_loss('F_pseudo', './fig_F_pseudo_performance', 'F_pseudo', legend=True, label='FA', vis=True,
                      color=['lightgray'])
    my_plot.meta_loss(save_dir[6:], save_dir, save_dir[6:], label=label_vec[idx], legend=True,  color=['r'])
    plt.xlabel('Episodes')
    plt.ylabel('Meta-loss')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)

    plt.subplot(2, 2, 3)
    my_plot.meta_ang(save_dir[6:], save_dir, save_dir[6:], [r'$\alpha_1$', r'$\alpha_2$', r'$\alpha_3$', r'$\alpha_4$'])
    plt.xlabel('Episodes')
    plt.ylabel('Angle')
    plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)

    plt.subplot(2, 2, 4)
    my_plot.meta_param(save_dir[6:], vec[idx], meta_idx[idx], save_dir, save_dir[6:], ncol=ncol_vec[idx], loc=loc_vec[idx])
    plt.xlabel('Episodes')
    plt.ylabel('Meta-parameter')
    plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)

    sns.despine()
    plt.tight_layout()
    plt.savefig(save_vec[idx], bbox_inches='tight')

    plt.close()

# -- Fig 8: Orthonormality error
plt.subplots(figsize=(14.1, 8.5))
titles = [r'$\mathbf{a}$', r'$\mathbf{b}$', r'$\mathbf{c}$', r'$\mathbf{d}$']
name_vec = ['FA', r'$\mathcal{F}^{\ eHebb}$', r'$\mathcal{F}^{\ Oja}$', 'BP']
for idx, name in enumerate(['F_pseudo', 'F_eHebb', 'F_Oja', 'F_BP']):
    plt.subplot(2, 2, idx+1)
    my_plot.meta_orth_err(name, [r'$W_{0,1}$', r'$W_{1,2}$', r'$W_{2,3}$', r'$W_{3,4}$'], './fig_orth', name)
    plt.xlabel('Episodes')
    plt.ylabel('Error')
    plt.title(titles[idx], x=-.22, fontsize=21)
    plt.text(100, 34000, name_vec[idx], fontsize=21)

sns.despine()
plt.tight_layout()
plt.savefig('./orth.pdf', bbox_inches='tight')
plt.close()

# -- Tab 1: alignment angles for F_eHebb
my_plot.meta_ang('./F_eHebb_angles', None, None, ['a_0', 'a_1', 'a_2'], verbose=True)

# -- Fig reviewer 2 response:
plt.subplots(figsize=(14.1, 12.5))
my_plot.meta_acc('F_bio', None, 'F_bio', label=['bio'], vis=False, color=['k'])
my_plot.meta_acc('F_Oja', './fig_rev2', 'F_Oja', label=['Oja'], legend=True, vis=True, color=['r'])

plt.xlabel('Episodes')
plt.ylabel('Meta-accuracy')
plt.yticks([0, .2, .4, .6, .7, .8, 1])

sns.despine()
plt.tight_layout()
plt.savefig('./F_bio_vs_Oja.pdf', bbox_inches='tight')
plt.close()

# -- Fig S1: Benchmarks MNIST
plt.subplots(figsize=(14.1, 4.37))

plt.subplot(1, 2, 1)
my_plot.meta_acc('benchmark_Supp', './fig_benchmarks', 'fig_benchmarks', legend=True,
                 label=['BP', 'FA', 'bio', 'DFA'], color=['k', 'lightgray', 'r', 'b'], vis=True, xlim=[0, 5000])
plt.xlabel('No. training data')
plt.ylabel('Accuracy')
plt.yticks([0, .2, .4, .6, .8, 1])
plt.legend()

sns.despine()
plt.tight_layout()
plt.savefig('./benchmarks_Supp.pdf', bbox_inches='tight')
plt.close()

# -- Fig S4: Benchmarks FashionMNIST
plt.subplots(figsize=(14.1, 4.37))

plt.subplot(1, 2, 1)
my_plot.meta_acc('benchmark_FashionMNIST', './', 'benchmark_FashionMNIST', legend=True,
                 label=['BP', 'Oja', 'FA'], color=['k', 'r', 'lightgray'], vis=True, xlim=[0, 5000])
plt.xlabel('No. training data')
plt.ylabel('Accuracy')
plt.yticks([0, .2, .4, .6, .8, 1])
plt.legend()

sns.despine()
plt.tight_layout()
plt.savefig('./benchmarks_FashionMNIST.pdf', bbox_inches='tight')
plt.close()

# -- Fig S5: L2 and no regularization
plt.subplots(figsize=(14.1, 4.37))

plt.subplot(1, 2, 1)
my_plot.meta_param('F_pool_lam0', [1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9], './fig_penalization',
                   'penalization', ylim=[-0.02, 0.015], legend=False)
plt.xlabel('Episodes')
plt.ylabel('Meta-parameter')
plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)

plt.subplot(1, 2, 2)
my_plot.meta_param('F_pool_L2', [1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 5, 6, 7, 8, 9], './fig_penalization',
                   'penalization', ncol=4, loc='lower right', ylim=[-0.02, 0.015])
plt.xlabel('Episodes')
plt.ylabel('Meta-parameter')
plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)

sns.despine()
plt.tight_layout()
plt.savefig('./penalization.pdf', bbox_inches='tight')
plt.close()
