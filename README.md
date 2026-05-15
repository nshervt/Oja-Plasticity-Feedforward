Oja's Plasticity Rule Overcomes Challenges of Training Neural Networks Under Biological Constraints
======================================

This repository contains a PyTorch implementation of the feedforward neural network experiments described in our [paper](https://arxiv.org/abs/2408.08408). We study whether Oja's rule helps deep networks learn to classify images when gradients vanish or weights are poorly initialized.

We train networks using backpropagation (BP) or feedback alignment (FA), each with and without Oja's rule. In FA, the network propagates error signals through fixed random feedback connections.

The code for the recurrent neural network experiments is available in the [Oja-Plasticity-RNN repository](https://github.com/nshervt/Oja-Plasticity-RNN).
