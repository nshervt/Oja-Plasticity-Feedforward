import os
import re
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

from scipy.stats import mannwhitneyu

np.random.seed(5)


class Plot:
    def __init__(self, res_dir, data_dir='./plot data'):

        self.res_dir = res_dir
        self.data_dir = data_dir

    def load_data(self, test_dir):

        # -- load data
        par = None
        for idx, folder in enumerate([folders for _, folders, _ in os.walk(os.path.join(self.res_dir, test_dir))][0][:20]):

            path = os.path.join(self.res_dir, test_dir, folder)
            with open(os.path.join(path, 'params.txt'), 'r') as f:
                strings = re.findall(r'(-?\d+\.\d+|nan|-inf)', f.read())

            if idx == 0:
                acc = [np.nan_to_num(np.loadtxt(os.path.join(path, 'acc_meta.txt')))]
                ang = [np.nan_to_num(np.loadtxt(os.path.join(path, 'e_ang_meta.txt')))]
                err = [np.nan_to_num(np.loadtxt(os.path.join(path, 'E1_meta.txt')))]
                los = [np.nan_to_num(np.loadtxt(os.path.join(path, 'loss_meta.txt')))]
                # par = [np.nan_to_num(np.asarray([float(i) for i in strings])).reshape(-1, 12)]
            else:
                acc.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'acc_meta.txt'))))
                ang.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'e_ang_meta.txt'))))
                err.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'E1_meta.txt'))))
                los.append(np.nan_to_num(np.loadtxt(os.path.join(path, 'loss_meta.txt'))))
                # par.append(np.nan_to_num(np.asarray([float(i) for i in strings])).reshape(-1, 12))

        return np.array(acc), np.array(los), np.array(ang), np.array(ang), np.array(err)

    def get_quants(self, res, n_boot=500):

        # -- bootstrap sampling
        stat = None
        for i in range(n_boot):
            idx = np.random.choice(range(len(res)), len(res))
            if stat is None:
                stat = [np.mean(res[idx], axis=0)]
            else:
                stat.append(np.mean(res[idx], axis=0))

        # -- compute quantiles
        stat = np.array(stat)

        quants = np.quantile(stat, [0.01, 0.5, 0.99], axis=0)
        quants[1] = np.mean(res, axis=0)

        return quants

    def plot_param(self, test_dir, param_idx, label=None, color=None, save=True):

        # -- load data
        _, _, _, par, _ = self.load_data(test_dir)

        # -- get quantiles
        par[:, :, 11] = -par[:, :, 11]
        quants = self.get_quants(par)

        # -- plot
        palette = sns.color_palette('muted')
        labels = ''
        for idx in param_idx:
            i = idx + 2
            if label is None:
                label_ = r'$\theta_{}$'.format(idx)
                for lim in ['lower limit', 'mean', 'upper limit']:
                    labels += 'theta_{} {}, '.format(idx, lim)
            else:
                label_ = label
                for lim in ['lower limit', 'mean', 'upper limit']:
                    labels += '{} {}, '.format(label, lim)

            if color is None:
                color_ = palette[idx]
            else:
                color_ = color

            plt.fill_between(range(par.shape[1]), quants[0, :, i], quants[2, :, i], color=(*color_, 0.2), edgecolor=(*color_, 0.2), lw=0.1)
            plt.plot(range(par.shape[1]), quants[1, :, i], color=color_, label=label_)

        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_param.csv'.format(test_dir)),
                       quants[:, :600, list(np.array(param_idx)+2)].transpose(2, 0, 1).reshape(-1, 600).T,
                       delimiter=',', header=labels, fmt='%s', comments='')

    def plot_performance(self, test_dir, type='acc', label=None, color=None, color_bar=None, edgecolor_bar=None, save=True):

        # -- load data
        if type == 'acc':
            prf, _, _, _, _ = self.load_data(test_dir)
        elif type == 'loss':
            _, prf, _, _, _ = self.load_data(test_dir)

        # -- get quantiles
        quants = self.get_quants(prf)

        # -- plot
        plt.fill_between(range(len(prf.transpose())), quants[0, :], quants[2, :], color=color_bar, edgecolor=edgecolor_bar, lw=0.1)
        plt.plot(range(len(prf.transpose())), quants[1, :], color=color, label=label)

        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_{}.csv'.format(test_dir, type)), quants.T, delimiter=','
                       , header='lower limit, mean, upper limit', fmt='%s', comments='')

    def plot_angle(self, test_dir, type='ang', save=True):

        # -- load data
        if type == 'ang':
            _, _, lst, _, _ = self.load_data(test_dir)
            strt = 1
        elif type == 'err':
            _, _, _, _, lst = self.load_data(test_dir)
            strt = 0

        # -- get quantiles
        quants = self.get_quants(lst)

        # -- plot
        colors = sns.color_palette('muted')

        labels = ''
        for i in range(strt, lst.shape[2]-1):
            if type == 'ang':
                label = r'$\alpha_{}$'.format(i)
                labels += 'alpha_{}, '.format(i)
            elif type == 'err':
                label = '$W_{{{}, {}}}$'.format(i, i+1)
                labels += 'W_{{{}_{}}}, '.format(i, i+1)
            plt.plot(range(lst.shape[1]), quants[1, :, i], color=colors[i-strt], label=label)  # todo: plot mean

        if type == 'ang':
            plt.plot(range(lst.shape[1]), 90*np.ones(lst.shape[1]), color='lightgray', linestyle='dashed')

        # -- store data
        if save:
            np.savetxt(os.path.join(self.data_dir, 'data_fig_{}_{}.csv'.format(test_dir, type)), quants[1, :, strt:-1],
                       delimiter=',', header=labels, fmt='%s', comments='')


def main():
    # -- plot setting
    sns.set(context='paper', style='white', font_scale=1.85, rc={"lines.linewidth": 2.0})
    sns.set_palette('muted')

    my_plot = Plot('./results')

    """ Figure 3"""
    plt.subplots(figsize=(16.7, 4.37))

    # -- plot accuracy
    plt.subplot(1, 2, 1)

    my_plot.plot_performance('sec_local_BP_20', type='acc', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('sec_local_BP_Oja_20', type='acc', label='BP+Oja', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))
    my_plot.plot_performance('sec_local_evl11_20', type='acc', label='Local', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-accuracy')
    # plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 481])
    plt.ylim([0, 1])
    plt.legend(loc='lower right')


    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_local_plasticity.png', bbox_inches='tight')
    plt.close()

    quit()

    # -- plot loss
    plt.subplot(2, 2, 2)
    my_plot.plot_performance('meta_BP', type='loss', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='loss', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-loss')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 4])
    plt.legend()

    # -- plot param
    plt.subplot(2, 2, 3)
    my_plot.plot_param('meta_BP', param_idx=[0], label='BP', color=(0, 0, 0))
    my_plot.plot_param('meta_FA', param_idx=[0], label='FA',
                       color=(0.2823529411764706, 0.47058823529411764, 0.8156862745098039))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-parameter')
    plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    # plt.ylim([0, 4])
    plt.legend()

    # -- plot alignment
    plt.subplot(2, 2, 4)
    my_plot.plot_angle('meta_FA')

    plt.xlabel('Episodes')
    plt.ylabel('Angle')
    plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 110])
    plt.legend()

    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_FA.pdf', bbox_inches='tight')
    plt.close()

    """ Figure 4"""
    plt.subplots(figsize=(14.1, 8.5))

    # -- plot accuracy
    plt.subplot(2, 2, 1)
    my_plot.plot_performance('meta_BP', type='acc', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_pool', type='acc', label='eHebb', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='acc', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-accuracy')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 601])
    plt.ylim([0, 1])

    # -- plot loss
    plt.subplot(2, 2, 2)
    my_plot.plot_performance('meta_BP', type='loss', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_pool', type='loss', label='eHebb', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='loss', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-loss')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 4])
    plt.legend()

    # -- plot alignment
    plt.subplot(2, 2, 3)
    my_plot.plot_angle('meta_pool')

    plt.xlabel('Episodes')
    plt.ylabel('Angle')
    plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 110])
    plt.legend()

    # -- plot param
    plt.subplot(2, 2, 4)
    my_plot.plot_param('meta_pool', param_idx=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

    plt.xlabel('Episodes')
    plt.ylabel('Meta-parameter')
    plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    # plt.ylim([0, 4])
    plt.legend(ncol=3)

    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_pool.pdf', bbox_inches='tight')
    plt.close()

    """ Figure 5"""
    plt.subplots(figsize=(14.1, 8.5))

    # -- plot accuracy
    plt.subplot(2, 2, 1)
    my_plot.plot_performance('meta_BP', type='acc', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_eHebb', type='acc', label='eHebb', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='acc', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-accuracy')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 601])
    plt.ylim([0, 1])

    # -- plot loss
    plt.subplot(2, 2, 2)
    my_plot.plot_performance('meta_BP', type='loss', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_eHebb', type='loss', label='eHebb', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='loss', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-loss')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 4])
    plt.legend()

    # -- plot alignment
    plt.subplot(2, 2, 3)
    my_plot.plot_angle('meta_eHebb')

    plt.xlabel('Episodes')
    plt.ylabel('Angle')
    plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 110])
    plt.legend()

    # -- plot param
    plt.subplot(2, 2, 4)
    my_plot.plot_param('meta_eHebb', param_idx=[0, 2])

    plt.xlabel('Episodes')
    plt.ylabel('Meta-parameter')
    plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    # plt.ylim([0, 4])
    plt.legend()

    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_eHebb.pdf', bbox_inches='tight')
    plt.close()

    """ Figure 7 """
    plt.subplots(figsize=(14.1, 8.5))

    # -- plot accuracy
    plt.subplot(2, 2, 1)
    my_plot.plot_performance('meta_BP', type='acc', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_Oja', type='acc', label='Oja', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='acc', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-accuracy')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 601])
    plt.ylim([0, 1])

    # -- plot loss
    plt.subplot(2, 2, 2)
    my_plot.plot_performance('meta_BP', type='loss', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_Oja', type='loss', label='Oja', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='loss', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-loss')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 4])
    plt.legend()

    # -- plot alignment
    plt.subplot(2, 2, 3)
    my_plot.plot_angle('meta_Oja')

    plt.xlabel('Episodes')
    plt.ylabel('Angle')
    plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 110])
    plt.legend()

    # -- plot param
    plt.subplot(2, 2, 4)
    my_plot.plot_param('meta_Oja', param_idx=[0, 9])

    plt.xlabel('Episodes')
    plt.ylabel('Meta-parameter')
    plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    # plt.ylim([0, 4])
    plt.legend()

    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_Oja.pdf', bbox_inches='tight')
    plt.close()

    """ Figure 8 """
    plt.subplots(figsize=(14.1, 8.5))

    # -- plot E1 FA
    plt.subplot(2, 2, 1)
    my_plot.plot_angle('meta_FA', type='err')

    plt.xlabel('Episodes')
    plt.ylabel('Error')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.text(100, 34000, 'FA', fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 40000])
    plt.legend(loc='upper right', ncol=int(2))

    # -- plot E1 eHebb
    plt.subplot(2, 2, 2)
    my_plot.plot_angle('meta_eHebb', type='err')

    plt.xlabel('Episodes')
    plt.ylabel('Error')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.text(100, 34000, r'$\mathcal{F}^{\ eHebb}$', fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 40000])
    plt.legend(loc='upper right', ncol=int(2))

    # -- plot E1 Oja
    plt.subplot(2, 2, 3)
    my_plot.plot_angle('meta_Oja', type='err')

    plt.xlabel('Episodes')
    plt.ylabel('Error')
    plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)
    plt.text(100, 34000, r'$\mathcal{F}^{\ Oja}$', fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 40000])
    plt.legend(loc='upper right', ncol=int(2))

    # -- plot E1 BP
    plt.subplot(2, 2, 4)
    my_plot.plot_angle('meta_BP', type='err')

    plt.xlabel('Episodes')
    plt.ylabel('Error')
    plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)
    plt.text(100, 34000, 'BP', fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 40000])
    plt.legend(loc='upper right', ncol=int(2))

    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_orth_err.pdf', bbox_inches='tight')
    plt.close()

    """ Figure S2 """
    plt.subplots(figsize=(14.1, 8.5))

    # -- plot accuracy
    plt.subplot(2, 2, 1)
    my_plot.plot_performance('meta_BP', type='acc', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_bio', type='acc', label='Oja', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='acc', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-accuracy')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.yticks([0, .2, .4, .6, .8, 1])
    plt.xlim([-5, 601])
    plt.ylim([0, 1])

    # -- plot loss
    plt.subplot(2, 2, 2)
    my_plot.plot_performance('meta_BP', type='loss', label='BP', color='k', color_bar=(0, 0, 0, 0.2),
                             edgecolor_bar=(0, 0, 0, 0.2))
    my_plot.plot_performance('meta_bio', type='loss', label='Oja', color='r', color_bar=(1, 0, 0, 0.2),
                             edgecolor_bar=(1, 0, 0, 0.2))
    my_plot.plot_performance('meta_FA', type='loss', label='FA', color='b', color_bar=(0, 0, 1, 0.2),
                             edgecolor_bar=(0, 0, 1, 0.2))

    plt.xlabel('Episodes')
    plt.ylabel('Meta-loss')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 4])
    plt.legend()

    # -- plot alignment
    plt.subplot(2, 2, 3)
    my_plot.plot_angle('meta_bio')

    plt.xlabel('Episodes')
    plt.ylabel('Angle')
    plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([0, 110])
    plt.legend()

    # -- plot param
    plt.subplot(2, 2, 4)
    my_plot.plot_param('meta_bio', param_idx=[0, 2, 9])

    plt.xlabel('Episodes')
    plt.ylabel('Meta-parameter')
    plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    # plt.ylim([0, 4])
    plt.legend()

    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_bio.pdf', bbox_inches='tight')
    plt.close()

    """ Figure S5 """
    plt.subplots(figsize=(14.1, 4.37))

    # -- No regularization
    plt.subplot(1, 2, 1)
    my_plot.plot_param('meta_pool_lam0', param_idx=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

    plt.xlabel('Episodes')
    plt.ylabel('Meta-parameter')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([-0.029354622750000007, 0.012803509749999997])
    # plt.ylim([0, 4])
    plt.legend(ncol=3)

    # -- L1 regularization
    plt.subplot(1, 2, 2)
    my_plot.plot_param('meta_pool_L2', param_idx=[0, 1, 2, 3, 4, 5, 6, 7, 8, 9])

    plt.xlabel('Episodes')
    plt.ylabel('Meta-parameter')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([-0.029354622750000007, 0.012803509749999997])
    # plt.ylim([0, 4])
    plt.legend(ncol=3)

    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_pool_reg.pdf', bbox_inches='tight')
    plt.close()

    """ Figure S7 """
    plt.subplots(figsize=(14.1, 8.5))

    meta_FA_acc, _, _, _, _ = my_plot.load_data('meta_FA')
    meta_eHebb_acc, _, _, _, _ = my_plot.load_data('meta_eHebb')
    meta_Oja_acc, _, _, _, _ = my_plot.load_data('meta_Oja')
    meta_bio_acc, _, _, _, _ = my_plot.load_data('meta_bio')
    meta_pool_acc, _, _, _, _ = my_plot.load_data('meta_pool')

    # -- plot p-value FA vs eHebb
    plt.subplot(2, 2, 1)

    _, p = mannwhitneyu(meta_FA_acc, meta_eHebb_acc, axis=0, alternative='less', method='asymptotic')

    plt.plot(range(len(p)), p)
    plt.plot(range(meta_FA_acc.shape[1]), 0.05 * np.ones(meta_FA_acc.shape[1]), color='lightgray', linestyle='dashed')
    plt.xlabel('Episodes')
    plt.ylabel('p-value')
    plt.title(r'$\mathbf{a}$', x=-.22, fontsize=21)
    plt.text(150, 0.042, r'$\mathcal{F}^{\ eHebb}$', fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([-0.0005, 0.055])

    # -- plot p-value FA vs Oja
    plt.subplot(2, 2, 2)

    _, p = mannwhitneyu(meta_FA_acc, meta_Oja_acc, axis=0, alternative='less', method='asymptotic')

    plt.plot(range(len(p)), p)
    plt.plot(range(meta_FA_acc.shape[1]), 0.05 * np.ones(meta_FA_acc.shape[1]), color='lightgray', linestyle='dashed')
    plt.xlabel('Episodes')
    plt.ylabel('p-value')
    plt.title(r'$\mathbf{b}$', x=-.22, fontsize=21)
    plt.text(150, 0.042, r'$\mathcal{F}^{\ Oja}$', fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([-0.0005, 0.055])

    # -- plot p-value FA vs bio
    plt.subplot(2, 2, 3)
    _, p = mannwhitneyu(meta_FA_acc, meta_bio_acc, axis=0, alternative='less', method='asymptotic')

    plt.plot(range(len(p)), p)
    plt.plot(range(meta_FA_acc.shape[1]), 0.05 * np.ones(meta_FA_acc.shape[1]), color='lightgray', linestyle='dashed')
    plt.xlabel('Episodes')
    plt.ylabel('p-value')
    plt.title(r'$\mathbf{c}$', x=-.22, fontsize=21)
    plt.text(150, 0.042, r'$\mathcal{F}^{\ bio}$', fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([-0.0005, 0.055])

    # -- plot p-value FA vs pool
    plt.subplot(2, 2, 4)

    _, p = mannwhitneyu(meta_FA_acc, meta_pool_acc, axis=0, alternative='less', method='asymptotic')

    plt.plot(range(len(p)), p)
    plt.plot(range(meta_FA_acc.shape[1]), 0.05 * np.ones(meta_FA_acc.shape[1]), color='lightgray', linestyle='dashed')
    plt.xlabel('Episodes')
    plt.ylabel('p-value')
    plt.title(r'$\mathbf{d}$', x=-.22, fontsize=21)
    plt.text(150, 0.042, r'$\mathcal{F}^{\ pool}$', fontsize=21)
    plt.xlim([-5, 601])
    plt.ylim([-0.0005, 0.055])

    sns.despine()
    plt.tight_layout()
    plt.savefig('./meta_MannWhitney.pdf', bbox_inches='tight')
    plt.close()


if __name__ == '__main__':
    main()
