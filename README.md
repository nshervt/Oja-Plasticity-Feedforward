Oja's Plasticity Rule Overcomes Challenges of Training Neural Networks Under Biological Constraints
======================================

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
