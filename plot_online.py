import os

import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

np.random.seed(3)


class Plot:
    def __init__(self, res_dir, data_dir='./plot data'):

        self.res_dir = res_dir
        self.data_dir = data_dir

    def load_data(self, test_dir, verbose=False):

        # -- load data
        for idx, folder in enumerate([folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test_dir))][0][:20]):

            path = os.path.join(self.res_dir, test_dir, folder)

            if idx == 0:
                acc = [np.nan_to_num(np.loadtxt(os.path.join(path, 'acc_meta.txt')))]
                ang = [np.nan_to_num(np.loadtxt(os.path.join(path, 'e_ang_meta.txt')))]
            else:
                acc.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'acc_meta.txt'))))
                ang.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'e_ang_meta.txt'))))

            if verbose:
                burn_in = 100
                print('{}'.format(folder), end='\t \t')
                for angle in ang[-1][burn_in:, :].mean(axis=0)[:-1]:
                    print('{:.2f}'.format(angle), end=' ')
                print()

                # -- store data
                np.savetxt(os.path.join(self.data_dir, 'data_tab_{}_ang.csv'.format(folder)), ang[-1][burn_in:, :-1], delimiter=',',
                           header='alpha_0, alpha_1, alpha_2', fmt='%s', comments='')

        return np.array(acc), np.array(ang)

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

        return np.quantile(stat, [0.01, 0.5, 0.99], axis=0)

    def plot_performance(self, test_dir, label=None, color=None, color_bar=None, edgecolor_bar=None, save=True):

        # -- load data
        prf, _ = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(prf)

        # -- plot
        plt.fill_between(range(len(prf.transpose())), quants[0, :], quants[2, :], color=color_bar, edgecolor=edgecolor_bar, lw=0.1)
        plt.plot(range(len(prf.transpose())), quants[1, :], color=color, label=label)
        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_acc.csv'.format(test_dir)), quants.T, delimiter=',', header='lower limit, mean, upper limit',
                       fmt='%s', comments='')

    def plot_angle(self, test_dir, color=None, color_bar=None, edgecolor_bar=None, save=True):

        # -- load data
        _, ang = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(ang)

        # -- plot
        colors = sns.color_palette('muted')
        labels = ''
        for i in range(1, ang.shape[2]-1):
            # plt.fill_between(range(ang.shape[1]), quants[0, :, i], quants[2, :, i], color=colors[i-1], edgecolor=edgecolor_bar, lw=0.1)
            plt.plot(range(ang.shape[1]), quants[1, :, i], color=colors[i-1], label=r'$\alpha_{}$'.format(i))
            labels += 'alpha_{}, '.format(i)
        plt.plot(range(ang.shape[1]), 90*np.ones(ang.shape[1]), color='lightgray', linestyle='dashed')

        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_ang.csv'.format(test_dir)), quants[1, :, range(1, ang.shape[2]-1)].T, delimiter=',',
                       header=labels, fmt='%s', comments='')


def main():
    # -- plot setting
    sns.set(context='paper', style='white', font_scale=1.85, rc={"lines.linewidth": 2.0})
    sns.set_palette('muted')

    my_plot = Plot('./results')

    """ Figure 1"""
    plt.subplots(figsize=(14.1, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_performance('online_BP', label='BP', color='k', color_bar=(0, 0, 0, 0.2), edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('online_bio', label='bio', color='r', color_bar=(1, 0, 0, 0.2), edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('online_FA', label='FA', color='b', color_bar=(0, 0, 1, 0.2), edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Accuracy')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 1])
    plt.legend()

    # -- plot alignment
    plt.subplot(1, 2, 2)
    my_plot.plot_angle('online_FA', color_bar=(0, 0, 0, 0.2), edgecolor_bar=(0, 0, 0, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Angle')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-5, 5001])
    plt.ylim([0, 110])
    plt.legend()

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online.pdf', bbox_inches='tight')
    plt.close()

    """ Figure S1 """
    plt.subplots(figsize=(14.1, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_performance('online_BP', label='BP', color='k', color_bar=(0, 0, 0, 0.2), edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('online_bio', label='bio', color='r', color_bar=(1, 0, 0, 0.2), edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('online_DFA', label='DFA', color='g', color_bar=(0, 1, 0, 0.2), edgecolor_bar=(0, 1, 0, 0.2))
    my_plot.plot_performance('online_FA', label='FA', color='b', color_bar=(0, 0, 1, 0.2), edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Accuracy')
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 1])
    plt.legend()

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online_DFA.pdf', bbox_inches='tight')
    plt.close()

    """ Figure S4 """
    plt.subplots(figsize=(14.1, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_performance('online_FashionMNIST_BP', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('online_FashionMNIST_Oja', label='Oja', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('online_FashionMNIST_FA', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Accuracy')
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 1])
    plt.legend()

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online_FashionMNIST.pdf', bbox_inches='tight')
    plt.close()

    """ Figure S6 """
    plt.subplots(figsize=(14.1, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_performance('online_normXavB_bio', label='bio', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('online_normXavB_FA', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Accuracy')
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 1])
    plt.legend()

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online_normXavB.pdf', bbox_inches='tight')
    plt.close()

    """ Table 1 """
    _, ang = my_plot.load_data('meta_eHebb_angles', verbose=True)


if __name__ == '__main__':
    main()
