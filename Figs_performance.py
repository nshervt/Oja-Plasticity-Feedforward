import os
import re
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt


class Plots:
    def __init__(self, res_dir, save_dirs, show=True):
        self.res_dir = res_dir
        self.show = show

        # -- generate storing directories
        for dir in save_dirs:
            if not os.path.exists(dir):
                os.mkdir(dir)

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

    def vis(self, save_dir, test_name, legend=False, ncol=None, loc=None, ylim=None, xlim=[0, 500], plot_name='{}'):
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
        sns.set(context='paper', style='white', font_scale=1.75, rc={"lines.linewidth": 2.5})
        sns.set_palette('muted')

        # -- display legends
        if legend:
            plt.legend(ncol=int(ncol or 1), loc=loc)

        # -- plot limits
        if ylim is not None:
            plt.ylim(ylim)
        plt.xlim(xlim)

        # -- plot settings
        sns.despine()
        plt.tight_layout()

        # -- display or store
        if self.show:
            plt.show()
        else:
            plt.savefig(os.path.join(save_dir, plot_name.format(test_name)), bbox_inches='tight')
        plt.close()

    def plot(self, moving_avg, vector, label=None, period=11):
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
            plt.plot(np.array(range(len(z))) + int((period - 1) / 2), z, label=label)
        else:
            # -- plot
            plt.plot(range(len(vector)), vector, label=label, alpha=0.5)

    def meta_ang(self, test, save_dir, test_name, labels, verbose=False, moving_avg=True, xlim=[0, 500], ylim=[0, 120]):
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

            try:
                # -- read angles
                y = np.nan_to_num(np.loadtxt(os.path.join(path, 'e_ang_meta.txt'))).T[:-1]

                if not verbose:
                    # -- plot
                    for i in range(1, len(y)):
                        self.plot(moving_avg, y[i], label=labels[i-1])

                    # -- visualize
                    self.vis(save_dir, test_name, legend=True, loc='lower left', ylim=ylim, xlim=xlim,
                             plot_name='{}_alignment')
                else:
                    # -- return averaged angles after a burn-in period
                    burn_in = 100
                    print(folder, end=':\t')
                    for label, ang in zip(labels, y[:, burn_in:].mean(axis=1)):
                        print(label, np.round(ang, decimals=2), sep=': ', end=',\t')
                    print()
            except FileNotFoundError:
                pass

    def meta_acc(self, test, save_dir, test_name, legend=False, label=[None], moving_avg=True, xlim=[0, 500],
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
            self.plot(moving_avg, y, label[idx])

        # -- visualize
        if vis:
            self.vis(save_dir, test_name, legend=legend, ylim=ylim, xlim=xlim, plot_name='{}_accuracy')
        else:
            pass

    def meta_loss(self, test, save_dir, test_name, legend=False, label=None, moving_avg=True, xlim=[0, 500],
                  ylim=[0, 4], vis=True):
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

        for folder in [folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test))][0]:
            path = os.path.join(self.res_dir, test, folder)

            # -- read loss
            y = np.nan_to_num(np.loadtxt(os.path.join(path, 'loss_meta.txt')))

            # -- plot
            self.plot(moving_avg, y, label)

        # -- visualize
        if vis:
            self.vis(save_dir, test_name, legend=legend, ylim=ylim, xlim=xlim, plot_name='{}_loss')
        else:
            pass

    def meta_param(self, test, vec, save_dir, test_name, label=r'$\theta_{1}$', xlim=[0, 500], ylim=None):
        """
            plot meta-parameters
        :param test: name of the test data's storing folder
        :param vec: non-zero meta-parameter indices
        :param save_dir: saving directory
        :param test_name: test name for saving plots
        :param label: data labels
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
            plt.plot(range(len(y)), y[:, 2], label=label)

            # -- other meta-parameters
            for idx in vec:
                plt.plot(range(len(y)), y[:, 2+idx], label=r'$\theta_{{{}}}$'.format(idx+1))

        # -- visualize
        self.vis(save_dir, test_name, legend=True, ncol=3, ylim=ylim, xlim=xlim, plot_name='{}_param')

    def meta_orth_err(self, test, labels, save_dir, test_name, moving_avg=True, xlim=[0, 500], ylim=[0, 40000]):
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

    def __call__(self, test_cases, save_dir, save_name, vec):
        self.meta_loss(test_cases, save_dir, save_name)
        self.meta_acc(test_cases, save_dir, save_name)
        self.meta_ang(test_cases, save_dir, save_name, [r'$\alpha_1$', r'$\alpha_2$', r'$\alpha_3$', r'$\alpha_4$'])
        self.meta_param(test_cases, vec, save_dir, save_name)


save_dirs = ['./fig_F_pool', './fig_F_eHebb', './fig_F_bio', './fig_F_Oja']
my_plot = Plots(res_dir='./results',
                save_dirs=[*save_dirs, './fig_F_pseudo_performance', './fig_F_pseudo_convergence',
                           './fig_F_pseudo_alignment', './fig_benchmarks', './fig_orth'], show=False)

# -- Fig 1: Benchmarks
my_plot.meta_acc('benchmark', './fig_benchmarks', 'fig_benchmarks', legend=True,
                 label=['BP', 'FA', 'DFA'], vis=True, xlim=[0, 5000])
my_plot.meta_ang('benchmark', './fig_benchmarks', 'fig_benchmarks',
                 [r'$\alpha_1$', r'$\alpha_2$', r'$\alpha_3$', r'$\alpha_4$'], xlim=[0, 5000])

# -- Fig 3: F_pseudo performance
my_plot.meta_loss('F_BP', None, 'F_BP', label=['BP'], vis=False)
my_plot.meta_loss('F_pseudo', './fig_F_pseudo_performance', 'F_pseudo', legend=True, label='pseudo', vis=True)

my_plot.meta_acc('F_BP', None, 'F_BP', label=['BP'], vis=False)
my_plot.meta_acc('F_pseudo', './fig_F_pseudo_performance', 'F_pseudo', legend=True, label='pseudo', vis=True)

# -- Fig 4: F_pseudo convergence
my_plot.meta_param('F_BP', [], './fig_F_pseudo_convergence', 'F_BP', label='BP', ylim=[0, 0.03])
my_plot.meta_param('F_pseudo', [], './fig_F_pseudo_convergence', 'F_pseudo', label='pseudo', ylim=[0, 0.03])

# -- Fig 5: F_pseudo alignment
my_plot.meta_ang('F_pseudo', './fig_F_pseudo_alignment', 'F_pseudo',
                 [r'$\alpha_1$', r'$\alpha_2$', r'$\alpha_3$', r'$\alpha_4$'])

# -- Figs 6, 7, 9, 11: F_bio, F_eHebb, F_Oja, and F_pool performances
vec = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1], [1, 2], [1]]
for idx, save_dir in enumerate(save_dirs):
    my_plot(test_cases=save_dir[6:], save_dir=save_dir, save_name=save_dir[6:], vec=vec[idx])

# -- Fig 10: Orthonormality error
for name in ['F_pseudo', 'F_eHebb', 'F_Oja', 'F_BP']:
    my_plot.meta_orth_err(name, [r'$W_{0,1}$', r'$W_{1,2}$', r'$W_{2,3}$', r'$W_{3,4}$'], './fig_orth', name)

# -- Tab 1: alignment angles for F_eHebb
my_plot.meta_ang('./F_eHebb_angles', None, None, ['a_0', 'a_1', 'a_2'], verbose=True)
