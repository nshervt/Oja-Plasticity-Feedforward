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
        for idx, folder in enumerate([folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test_dir))][0][:20]):

            path = os.path.join(self.res_dir, test_dir, folder)

            if idx == 0:
                acc = [np.nan_to_num(np.loadtxt(os.path.join(path, 'acc.txt')))]
                ort = [np.nan_to_num(np.loadtxt(os.path.join(path, 'ort.txt')))]
                orth_err = [np.nan_to_num(np.loadtxt(os.path.join(path, 'orth_err.txt')))]
            else:
                acc.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'acc.txt'))))
                ort.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'ort.txt'))))
                orth_err.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'orth_err.txt'))))

            if verbose:
                burn_in = 100
                print('{}'.format(folder), end='\t \t')
                for angle in ang[-1][burn_in:, :-1].mean(axis=0):
                    print('{:.2f}'.format(angle), end=' ')
                print()

                # -- store data
                np.savetxt(os.path.join(self.data_dir, 'data_tab_{}_ang.csv'.format(folder)), ang[-1][burn_in:, :-1], delimiter=',',
                           header='alpha_0, alpha_1, alpha_2', fmt='%s', comments='')

        return np.array(acc), np.array(ort), np.array(orth_err)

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
        prf, _, _ = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(prf)

        # -- plot
        plt.fill_between(range(len(prf.transpose())), quants[0, :], quants[2, :], color=color_bar, edgecolor=edgecolor_bar, lw=0.1)
        plt.plot(range(len(prf.transpose())), quants[1, :], color=color, label=label)

        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_acc.csv'.format(test_dir)), quants.T, delimiter=',', header='lower limit, mean, upper limit',
                       fmt='%s', comments='')

    def plot_angle(self, test_dir, save=True):

        # -- load data
        _, ang = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(ang)

        # -- plot
        colors = sns.color_palette('muted')
        labels = ''
        for i in range(1, ang.shape[2]-1):
            plt.plot(range(ang.shape[1]), quants[1, :, i], color=colors[i-1], label=r'$\alpha_{}$'.format(i))  # todo: plot mean instead
            labels += 'alpha_{}, '.format(i)
        plt.plot(range(ang.shape[1]), 90*np.ones(ang.shape[1]), color='lightgray', linestyle='dashed')

        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_ang.csv'.format(test_dir)), quants[1, :, range(1, ang.shape[2]-1)].T, delimiter=',',
                       header=labels, fmt='%s', comments='')

    def plot_ort(self, test_dir, save=True):

        # -- load data
        _, ort, _ = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(ort)

        # -- plot
        colors = sns.color_palette('muted')
        labels = ''
        for i in range(0, ort.shape[2]-1):
            plt.plot(range(ort.shape[1]), quants[1, :, i], color=colors[i-1], label= r'$W_{{{},{}}}$'.format(i, i + 1))  # todo: plot mean instead
            labels += r'$w_{{{},{}}}$'.format(i, i + 1)

        # plt.plot(range(ort.shape[1]), 90*np.ones(ort.shape[1]), color='lightgray', linestyle='dashed')

        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_ang.csv'.format(test_dir)), quants[1, :, range(1, ort.shape[2]-1)].T, delimiter=',',
                       header=labels, fmt='%s', comments='')

    def plot_orth_error(self, test_dir, save=True):

        # -- load data
        _, _, orth_error = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(orth_error)

        # -- plot
        colors = sns.color_palette('muted')
        labels = ''
        for i in range(0, orth_error.shape[2]-1):
            plt.plot(range(orth_error.shape[1]), quants[1, :, i], color=colors[i-1], label= r'$W_{{{},{}}}$'.format(i, i + 1))  # todo: plot mean instead
            labels += r'$w_{{{},{}}}$'.format(i, i + 1)

        # plt.plot(range(ort.shape[1]), 90*np.ones(ort.shape[1]), color='lightgray', linestyle='dashed')

        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_ang.csv'.format(test_dir)), quants[1, :, range(1, orth_error.shape[2]-1)].T, delimiter=',',
                       header=labels, fmt='%s', comments='')


def main():
    # -- plot setting
    sns.set(context='paper', style='white', font_scale=1.85, rc={"lines.linewidth": 2.0})
    sns.set_palette('muted')

    my_plot = Plot('./results')

    """ plt accuracy """
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)
    my_plot.plot_performance('sec_vanish_grad_BP', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    # my_plot.plot_performance('online_FashionMNIST_bio', label='bio', color='r', color_bar=(1, 0, 0, 0.2),
    #                          edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('sec_vanish_grad_BP_Oja', label='BP+Oja', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('No. training data')
    plt.ylabel('Accuracy')
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 5001])
    plt.ylim([0, 1])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online_vanish_grad_BP_Oja.png', bbox_inches='tight')
    plt.close()

    quit()
    """ plt orthonormality """
    plt.subplots(figsize=(13.4, 4.37))

    # -- plot alignment
    plt.subplot(1, 2, 1)
    my_plot.plot_ort('Draft_Sec1_FA')

    plt.xlabel('No. training data')
    plt.ylabel('Orthonormality error')
    # plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-5, 5001])
    plt.ylim([-5, 2100])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online_FA_ort.png', bbox_inches='tight')
    plt.close()

    """ plt update """
    plt.subplots(figsize=(13.4, 4.37))

    # -- plot alignment
    plt.subplot(1, 2, 1)
    my_plot.plot_ort('Draft_Sec1_FA_Oja')

    plt.xlabel('No. training data')
    plt.ylabel('Orthonormality error')
    # plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-5, 5001])
    plt.ylim([-5, 2100])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online_FA_Oja_ort.png', bbox_inches='tight')
    plt.close()

    """ plt update """
    plt.subplots(figsize=(13.4, 4.37))

    # -- plot alignment
    plt.subplot(1, 2, 1)
    my_plot.plot_orth_error('Draft_Sec1_FA')

    plt.xlabel('No. training data')
    plt.ylabel('Distance from Stiefel')
    # plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-20, 5001])
    plt.ylim([-1, 15])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online_FA_orth_err.png', bbox_inches='tight')
    plt.close()

    """ plt update """
    plt.subplots(figsize=(13.4, 4.37))

    # -- plot alignment
    plt.subplot(1, 2, 1)
    my_plot.plot_orth_error('Draft_Sec1_FA_Oja')

    plt.xlabel('No. training data')
    plt.ylabel('Distance from Stiefel')
    # plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-20, 5001])
    plt.ylim([-1, 15])
    plt.legend(loc='lower right')

    sns.despine()
    plt.tight_layout()
    plt.savefig('./online_FA_Oja_orth_err.png', bbox_inches='tight')
    plt.close()

    quit()


if __name__ == '__main__':
    main()
