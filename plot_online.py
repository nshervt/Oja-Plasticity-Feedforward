import os

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

import matplotlib as mpl
mpl.rcParams['pdf.fonttype'] = 42

np.random.seed(3)


class Plot:
    def __init__(self, res_dir, data_dir='./plot data'):

        self.res_dir = res_dir
        self.data_dir = data_dir

    def load_data(self, test_dir, key, verbose=False):

        # -- load data
        res = {}
        for idx, folder in enumerate([folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test_dir))][0][:20]):

            path = os.path.join(self.res_dir, test_dir, folder)

            if idx == 0:
                res = [np.nan_to_num(np.loadtxt(os.path.join(path, f'{key}.txt')))]
            else:
                res.append(np.nan_to_num(np.loadtxt(os.path.join(path, f'{key}.txt'))))

        return np.array(res)

    def get_quants(self, res, n_boot=500):

        # -- bootstrap sampling
        stat = None
        for i in range(n_boot):
            idx = np.random.choice(range(len(res)), len(res))
            if stat is None:
                np.mean(res[idx], axis=0)
                stat = [np.mean(res[idx], axis=0)]
            else:
                stat.append(np.mean(res[idx], axis=0))

        # -- compute quantiles
        stat = np.array(stat)

        quants = np.quantile(stat, [0.01, 0.5, 0.99], axis=0)
        quants[1] = np.mean(res, axis=0)

        return quants

    def plot_performance(self, test_dirs, fig_name, label=None, color=None, color_bar=None, edgecolor_bar=None, save=True):

        plt.subplots(figsize=(16.7, 4.37))

        # -- plot accuracy
        plt.subplot(1, 2, 1)
        for i, dir_ in enumerate(test_dirs):

            # -- load data
            res = self.load_data(dir_, key='acc')

            # -- get quantiles
            quants = self.get_quants(res)

            # -- plot
            plt.fill_between(range(len(res.transpose())), quants[0, :], quants[2, :], color=color_bar[i], edgecolor=edgecolor_bar[i], lw=0.1)
            plt.plot(range(len(res.transpose())), quants[1, :], color=color[i], label=label[i])

        plt.xlabel('No. training data')
        plt.ylabel('Accuracy')
        plt.yticks([0, .2, .4, .6, .8, 1])
        plt.xlim([-5, 5001])
        plt.ylim([0, 1])
        plt.legend(loc='lower right')

        sns.despine()
        plt.tight_layout()
        plt.savefig(f'./results/{fig_name}', bbox_inches='tight')
        plt.close()

    def plot_multi(self, test_dir, key, fig_name, label_func=None, figsize=(16.7, 4.37), xlabel='No. training data',
                   ylabel=None, xlim=[-5, 5001], ylim=None, legend_loc='lower right'):

        # -- load data
        res = self.load_data(test_dir, key=key)

        # -- get quantiles
        quants = self.get_quants(res)

        # -- plot accuracy
        plt.subplots(figsize=figsize)
        plt.subplot(1, 2, 1)
        colors = sns.color_palette('muted', n_colors=res.shape[2])
        for i in range(1, res.shape[2] - 1) if key in ['y_mean', 'y_std'] else range(res.shape[2] - 1):
            plt.plot(range(res.shape[1]), quants[1, :, i], color=colors[i], label=label_func(i))

        # -- plot setting
        plt.xlabel(xlabel)
        plt.ylabel(ylabel)

        plt.xlim(xlim)
        plt.ylim(ylim)
        plt.legend(loc=legend_loc)

        sns.despine()
        plt.tight_layout()
        plt.savefig(f'./results/{fig_name}', bbox_inches='tight')
        plt.close()

    def plot_dist(self, test_dir, fig_name, layers=5, label_func=None):
        plt.figure()
        for i in range(layers):
            # -- load data
            res = self.load_data(test_dir, key=f'conf_l{i + 1}')[:, -1, :].flatten()

            # -- plot distribution
            sns.kdeplot(res, shade=True, alpha=0.2, label=label_func(i), linewidth=3)

        # -- plot settings
        plt.xlabel('Confusion')
        plt.ylabel('Density')
        plt.ylim([-0.01, 12])
        plt.xlim([-1.2, 1.2])
        plt.legend()

        sns.despine()
        plt.tight_layout()
        plt.savefig(f'./results/{fig_name}', bbox_inches='tight')
        plt.close()


def main():
    # -- plot setting
    sns.set(context='paper', style='white', font_scale=1.85, rc={"lines.linewidth": 2.0})
    sns.set_palette('muted')

    my_plot = Plot('./results')
    dir_name = 'Confusion_dist_Naive_initialization'
    # 'Baseline_crc', 'Weight_transport_crc', 'Vanishing_gradients_crc', 'Naive_initialization_crc'
    test_name = dir_name[15:]

    """ MNIST: accuracy """
    my_plot.plot_performance([f'{dir_name}/Test_1', f'{dir_name}/Test_2'], label=['BP', 'BP+Oja'], color=['k', 'b'],
                             color_bar=[(0, 0, 0, 0.2), (0, 0, 1, 0.2)], edgecolor_bar=[(0, 0, 0, 0.2), (0, 0, 1, 0.2)],
                             fig_name=f'{test_name}_MNIST_acc.png')
    my_plot.plot_performance([f'{dir_name}/Test_3', f'{dir_name}/Test_4'], label=['BP', 'BP+Oja'], color=['k', 'b'],
                             color_bar=[(0, 0, 0, 0.2), (0, 0, 1, 0.2)], edgecolor_bar=[(0, 0, 0, 0.2), (0, 0, 1, 0.2)],
                             fig_name=f'{test_name}_FashionMNIST_acc.png')

    """ activation mean """
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_1', key='y_mean', fig_name=f'{test_name}_MNIST_BP_y_mean.png',
                       label_func=lambda x: r'$y_{}$'.format(x), ylabel='Activation mean', ylim=[0., 1.5])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_2', key='y_mean', fig_name=f'{test_name}_MNIST_BPOja_y_mean.png',
                       label_func=lambda x: r'$y_{}$'.format(x), ylabel='Activation mean', ylim=[0., 1.5])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_3', key='y_mean', fig_name=f'{test_name}_FashionMNIST_BP_y_mean.png',
                       label_func=lambda x: r'$y_{}$'.format(x), ylabel='Activation mean', ylim=[0., 1.5])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_4', key='y_mean', fig_name=f'{test_name}_FashionMNIST_BPOja_y_mean.png',
                       label_func=lambda x: r'$y_{}$'.format(x), ylabel='Activation mean', ylim=[0., 1.5])

    """ activation std """
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_1', key='y_std', fig_name=f'{test_name}_MNIST_BP_y_std.png',
                       label_func=lambda x: r'$y_{}$'.format(x), ylabel='Activation std', ylim=[0., 1.5])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_2', key='y_std', fig_name=f'{test_name}_MNIST_BPOja_y_std.png',
                       label_func=lambda x: r'$y_{}$'.format(x), ylabel='Activation std', ylim=[0., 1.5])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_3', key='y_std', fig_name=f'{test_name}_FashionMNIST_BP_y_std.png',
                       label_func=lambda x: r'$y_{}$'.format(x), ylabel='Activation std', ylim=[0., 2.])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_4', key='y_std', fig_name=f'{test_name}_FashionMNIST_BPOja_y_std.png',
                       label_func=lambda x: r'$y_{}$'.format(x), ylabel='Activation std', ylim=[0., 2.])

    """ Oja's error """
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_1', key='oja_err', fig_name=f'{test_name}_MNIST_BP_oja_err.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel="Oja's error", ylim=[0., 200])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_2', key='oja_err', fig_name=f'{test_name}_MNIST_BPOja_oja_err.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel="Oja's error", ylim=[0., 200])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_3', key='oja_err', fig_name=f'{test_name}_FashionMNIST_BP_oja_err.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel="Oja's error", ylim=[0., 300])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_4', key='oja_err', fig_name=f'{test_name}_FashionMNIST_BPOja_oja_err.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel="Oja's error", ylim=[0., 300])

    """ orthogonality error """
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_1', key='orth_err', fig_name=f'{test_name}_MNIST_BP_orth_err.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Orthogonality error', ylim=[0., 15])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_2', key='orth_err', fig_name=f'{test_name}_MNIST_BPOja_orth_err.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Orthogonality error', ylim=[0, 15])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_3', key='orth_err', fig_name=f'{test_name}_FashionMNIST_BP_orth_err.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Orthogonality error', ylim=[0., 15])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_4', key='orth_err', fig_name=f'{test_name}_FashionMNIST_BPOja_orth_err.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Orthogonality error', ylim=[0., 15])

    """ Confusion average """
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_1', key='conf_avg', fig_name=f'{test_name}_MNIST_BP_conf_avg.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Confusion average', ylim=[-1., 1.])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_2', key='conf_avg', fig_name=f'{test_name}_MNIST_BPOja_conf_avg.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Confusion average', ylim=[-1., 1.])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_3', key='conf_avg', fig_name=f'{test_name}_FashionMNIST_BP_conf_avg.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Confusion average', ylim=[-1., 1.])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_4', key='conf_avg', fig_name=f'{test_name}_FashionMNIST_BPOja_conf_avg.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Confusion average', ylim=[-1., 1.])

    """ Confusion minimum """
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_1', key='conf_min', fig_name=f'{test_name}_MNIST_BP_conf_min.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Confusion minimum', ylim=[-1., 1.])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_2', key='conf_min', fig_name=f'{test_name}_MNIST_BPOja_conf_min.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Confusion minimum', ylim=[-1., 1.])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_3', key='conf_min', fig_name=f'{test_name}_FashionMNIST_BP_conf_min.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Confusion minimum', ylim=[-1., 1.])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_4', key='conf_min', fig_name=f'{test_name}_FashionMNIST_BPOja_conf_min.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Confusion minimum', ylim=[-1., 1.])

    """ Weight update norm """
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_1', key='dw_norm', fig_name=f'{test_name}_MNIST_BP_dw_norm.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Weight update norm', ylim=[0., 7])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_2', key='dw_norm', fig_name=f'{test_name}_MNIST_BPOja_dw_norm.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Weight update norm', ylim=[0., 7])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_3', key='dw_norm', fig_name=f'{test_name}_FashionMNIST_BP_dw_norm.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Weight update norm', ylim=[0., 7])
    my_plot.plot_multi(test_dir=f'{dir_name}/Test_4', key='dw_norm', fig_name=f'{test_name}_FashionMNIST_BPOja_dw_norm.png',
                       label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1), ylabel='Weight update norm', ylim=[0., 7])

    """ Confusion distribution """
    my_plot.plot_dist(test_dir=f'{dir_name}/Test_1', fig_name=f'{test_name}_MNIST_BP_conf_dist.png', layers=5,
                      label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))
    my_plot.plot_dist(test_dir=f'{dir_name}/Test_2', fig_name=f'{test_name}_MNIST_BPOja_conf_dist.png', layers=5,
                      label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))
    my_plot.plot_dist(test_dir=f'{dir_name}/Test_3', fig_name=f'{test_name}_FashionMNIST_BP_conf_dist.png', layers=5,
                      label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))
    my_plot.plot_dist(test_dir=f'{dir_name}/Test_4', fig_name=f'{test_name}_FashionMNIST_BPOja_conf_dist.png', layers=5,
                      label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))


if __name__ == '__main__':
    main()
