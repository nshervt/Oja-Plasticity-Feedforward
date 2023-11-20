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

    def load_data(self, test_dir, verbose=False):

        # -- load data
        res = {}
        for idx, folder in enumerate([folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test_dir))][0][:20]):

            path = os.path.join(self.res_dir, test_dir, folder)

            if idx == 0:
                res['acc'] = [np.nan_to_num(np.loadtxt(os.path.join(path, 'acc.txt')))]
                res['y_mean'] = [np.nan_to_num(np.loadtxt(os.path.join(path, 'y_mean.txt')))]
                res['y_std'] = [np.nan_to_num(np.loadtxt(os.path.join(path, 'y_std.txt')))]
                res['oja_err'] = [np.nan_to_num(np.loadtxt(os.path.join(path, 'oja_err.txt')))]
                res['orth_err'] = [np.nan_to_num(np.loadtxt(os.path.join(path, 'orth_err.txt')))]
            else:
                res['acc'].append(np.nan_to_num(np.loadtxt(os.path.join(path, 'acc.txt'))))
                res['y_mean'].append(np.nan_to_num(np.loadtxt(os.path.join(path, 'y_mean.txt'))))
                res['y_std'].append(np.nan_to_num(np.loadtxt(os.path.join(path, 'y_std.txt'))))
                res['oja_err'].append(np.nan_to_num(np.loadtxt(os.path.join(path, 'oja_err.txt'))))
                res['orth_err'].append(np.nan_to_num(np.loadtxt(os.path.join(path, 'orth_err.txt'))))

        for key in res.keys():
            res[key] = np.array(res[key])

        return res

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

    def plot_performance(self, test_dir, label=None, color=None, color_bar=None, edgecolor_bar=None, save=True):

        # -- load data
        res = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(res['acc'])

        # -- plot
        plt.fill_between(range(len(res['acc'].transpose())), quants[0, :], quants[2, :], color=color_bar, edgecolor=edgecolor_bar, lw=0.1)
        plt.plot(range(len(res['acc'].transpose())), quants[1, :], color=color, label=label)

    def plot_multi(self, test_dir, key, label_func=None):

        # -- load data
        res = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(res[key])

        # -- plot
        colors = sns.color_palette('muted', n_colors=res[key].shape[2])
        for i in range(1, res[key].shape[2] - 1) if key in ['y_mean', 'y_std'] else range(res[key].shape[2] - 1):
            plt.plot(range(res[key].shape[1]), quants[1, :, i], color=colors[i], label=label_func(i))


def main():
    # -- plot setting
    sns.set(context='paper', style='white', font_scale=1.85, rc={"lines.linewidth": 2.0})
    sns.set_palette('muted')

    my_plot = Plot('./results')
    dir_name = 'Naive_initialization_crc'
    # 'Baseline_crc', 'Weight_transport_crc', 'Vanishing_gradients_crc', 'Naive_initialization_crc'
    test_name = dir_name[:-4]

    """ MNIST: accuracy """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_performance(f'{dir_name}/Test 1', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance(f'{dir_name}/Test 2', label='BP+Oja', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('No. training data')
    plt.ylabel('Accuracy')
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 1])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_acc.png', bbox_inches='tight')
    plt.close()

    """ MNIST: activation mean """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 1', key='y_mean', label_func=lambda x: r'$y_{}$'.format(x))

    plt.xlabel('No. training data')
    plt.ylabel('Activation mean')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 1.5])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_BP_y_mean.png', bbox_inches='tight')
    plt.close()

    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 2', key='y_mean', label_func=lambda x: r'$y_{}$'.format(x))

    plt.xlabel('No. training data')
    plt.ylabel('Activation mean')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 1.5])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_BPOja_y_mean.png', bbox_inches='tight')
    plt.close()

    """ MNIST: activation std """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 1', key='y_std', label_func=lambda x: r'$y_{}$'.format(x))

    plt.xlabel('No. training data')
    plt.ylabel('Activation std')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 1.5])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_BP_y_std.png', bbox_inches='tight')
    plt.close()

    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 2', key='y_std', label_func=lambda x: r'$y_{}$'.format(x))

    plt.xlabel('No. training data')
    plt.ylabel('Activation std')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 1.5])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_BPOja_y_std.png', bbox_inches='tight')
    plt.close()

    """ MNIST: Oja's error """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 1', key='oja_err', label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))

    plt.xlabel('No. training data')
    plt.ylabel("Oja's error")
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 200])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_BP_oja_err.png', bbox_inches='tight')
    plt.close()

    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 2', key='oja_err', label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))

    plt.xlabel('No. training data')
    plt.ylabel("Oja's error")
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 200])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_BPOja_oja_err.png', bbox_inches='tight')
    plt.close()

    """ MNIST: orthogonality error """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 1', key='orth_err', label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))

    plt.xlabel('No. training data')
    plt.ylabel('Orthogonality error')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 15])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_BP_orth_err.png', bbox_inches='tight')
    plt.close()

    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 2', key='orth_err', label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))

    plt.xlabel('No. training data')
    plt.ylabel('Orthogonality error')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 15])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_MNIST_BPOja_orth_err.png', bbox_inches='tight')
    plt.close()

    """ FashionMNIST: accuracy """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_performance(f'{dir_name}/Test 3', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance(f'{dir_name}/Test 4', label='BP+Oja', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('No. training data')
    plt.ylabel('Accuracy')
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 1])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_acc.png', bbox_inches='tight')
    plt.close()

    """ FashionMNIST: activation mean """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 3', key='y_mean', label_func=lambda x: r'$y_{}$'.format(x))

    plt.xlabel('No. training data')
    plt.ylabel('Activation mean')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 1.5])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_BP_y_mean.png', bbox_inches='tight')
    plt.close()

    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 4', key='y_mean', label_func=lambda x: r'$y_{}$'.format(x))

    plt.xlabel('No. training data')
    plt.ylabel('Activation mean')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 1.5])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_BPOja_y_mean.png', bbox_inches='tight')
    plt.close()

    """ FashionMNIST: activation std """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 3', key='y_std', label_func=lambda x: r'$y_{}$'.format(x))

    plt.xlabel('No. training data')
    plt.ylabel('Activation std')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 2.])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_BP_y_std.png', bbox_inches='tight')
    plt.close()

    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 4', key='y_std', label_func=lambda x: r'$y_{}$'.format(x))

    plt.xlabel('No. training data')
    plt.ylabel('Activation std')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0., 2.])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_BPOja_y_std.png', bbox_inches='tight')
    plt.close()

    """ FashionMNIST: Oja's error """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 3', key='oja_err', label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))

    plt.xlabel('No. training data')
    plt.ylabel("Oja's error")
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 300])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_BP_oja_err.png', bbox_inches='tight')
    plt.close()

    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 4', key='oja_err', label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))

    plt.xlabel('No. training data')
    plt.ylabel("Oja's error")
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 300])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_BPOja_oja_err.png', bbox_inches='tight')
    plt.close()

    """ FashionMNIST: orthogonality error """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 3', key='orth_err', label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))

    plt.xlabel('No. training data')
    plt.ylabel('Orthogonality error')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 15])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_BP_orth_err.png', bbox_inches='tight')
    plt.close()

    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_multi(f'{dir_name}/Test 4', key='orth_err', label_func=lambda x: r'$w_{{{},{}}}$'.format(x, x + 1))

    plt.xlabel('No. training data')
    plt.ylabel('Orthogonality error')
    # plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 15])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig(f'./results/{test_name}_FashionMNIST_BPOja_orth_err.png', bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()
