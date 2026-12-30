Oja's Plasticity Rule Overcomes Challenges of Training Neural Networks Under Biological Constraints
======================================

![Python](https://img.shields.io/badge/Python-3.9.18-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.2.0-EE4C2C?logo=pytorch&logoColor=white)
[![License](https://img.shields.io/badge/License-CC%20BY%204.0-blue)](LICENSE)
[![arXiv](https://img.shields.io/badge/arXiv-2408.08408-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2408.08408)

This repository contains a PyTorch implementation of the feedforward neural network experiments described in our [paper](https://arxiv.org/abs/2408.08408). We study whether Oja's rule helps deep networks learn to classify images when gradients vanish or weights are poorly initialized.

We train networks using backpropagation (BP) or feedback alignment (FA), each with and without Oja's rule. In FA, the network propagates error signals through fixed random feedback connections.

The code for the recurrent neural network experiments is available in the [Oja-Plasticity-RNN repository](https://github.com/nshervt/Oja-Plasticity-RNN).

## Getting Started

### Dependencies

We used the following versions for the feedforward experiments.

* Python (3.9.18)
* PyTorch (2.2.0)
* TorchVision (0.17.0)
* NumPy (1.26.3)
* Matplotlib (3.8.0), only for saving reconstructed images

### Data

Use `--database` to select `MNIST`, `FashionMNIST`, or `CIFAR10` (default). On the first run, `main.py` downloads the selected dataset to `./data/`. Subsequent runs reuse the downloaded files.

To keep the original image size, use `--dim 28` for MNIST and FashionMNIST and `--dim 32` (default) for CIFAR-10.

## Run

Run the following commands from the repository root. Each example trains on 5,000 MNIST images, one image per update. After each update, the network is evaluated on the same 900 test images.

The BP examples use the 10-layer network (nine hidden layers) from Figure 1b. The FA examples use the 5-layer network (four hidden layers) with fixed random feedback.

**BP**

```bash
python3 main.py --database MNIST --dim 28 --hidden_dims 100 90 80 70 60 50 40 30 20 \
    --fbk sym --Theta 0.02 0.0 0.0 --test_name bp \
    --n_train 5000 --n_test 900 --seed 2 --gpu_mode 0
```

**BP + Oja**

```bash
python3 main.py --database MNIST --dim 28 --hidden_dims 100 90 80 70 60 50 40 30 20 \
    --fbk sym --vec 9 --Theta 0.003 0.0 -0.002 --test_name bp_oja \
    --n_train 5000 --n_test 900 --seed 2 --gpu_mode 0
```

**FA**

```bash
python3 main.py --database MNIST --dim 28 --hidden_dims 170 130 100 70 \
    --fbk fix --Theta 0.0035 0.0 0.0 --test_name fa \
    --n_train 5000 --n_test 900 --seed 2 --gpu_mode 0
```

**FA + Oja**

```bash
python3 main.py --database MNIST --dim 28 --hidden_dims 170 130 100 70 \
    --fbk fix --vec 9 --Theta 0.01 0.0 -0.004 --test_name fa_oja \
    --n_train 5000 --n_test 900 --seed 2 --gpu_mode 0
```

Use `--fbk sym` for BP and `--fbk fix` for FA. Adding `--vec 9` enables Oja's rule. The first value of `--Theta` sets the learning rate for the error-driven update. The Oja learning rate is the negative of the third value, so `-0.002` gives an Oja step size of `0.002`.

The following arguments control training and logging.

```text
  --hidden_dims    Units in each hidden layer (required)
  --database       MNIST, FashionMNIST, or CIFAR10 (default: CIFAR10)
  --dim            Image side length in pixels (default: 32)
  --init_method    Weight initialization, xavier or naive (default: xavier)
  --fbk            Symmetric (sym) or fixed random (fix) feedback (default: sym)
  --vec            Extra terms, 2 for eHebb and 9 for Oja (default: none)
  --Theta          Error-driven, eHebb, and Oja coefficients (default: 0.01)
  --epochs         Number of training epochs (default: 1)
  --batch_size     Training samples per update (default: 1)
  --n_train        Training subset size (default: 5110)
  --n_test         Fixed test batch size (default: 100)
  --seed           Random seed (default: 5)
  --gpu_mode       Use CUDA if available (1) or the CPU (0) (default: 1)
  --log_stats      Log extra statistics (1) or only loss and accuracy (0) (default: 1)
  --test_name      Experiment directory under results/ (default: empty)
  --test_sub_name  Optional subdirectory under the experiment directory (default: empty)
```

Each run creates a timestamped directory under `results/bp/`, `results/bp_oja/`, `results/fa/`, or `results/fa_oja/`.

* `args.txt` records the run settings.
* `loss.txt` and `acc.txt` record test loss and accuracy after each update.
* With `--log_stats 1`, the script also saves residual errors, signal norms, and weight update norms after each update. It saves explained variance ratios at the end of each epoch.
* With `--log_stats 1`, the 10-layer examples also save the original and reconstructed digits in `original_digits/` and `reconstructed_digits/`.

## Citation

If you use this code in your research, please cite our [preprint](https://arxiv.org/abs/2408.08408).

```bibtex
@article{shervani2024oja,
  title   = {{Oja's} plasticity rule overcomes challenges of training neural networks under biological constraints},
  author  = {Navid Shervani-Tabar and Marzieh Alireza Mirhoseini and Robert Rosenbaum},
  journal = {arXiv preprint arXiv:2408.08408},
  year    = {2024}
}
```

## Questions

For questions about the paper or the code, please [open an issue](https://github.com/nshervt/Oja-Plasticity-Feedforward/issues).
