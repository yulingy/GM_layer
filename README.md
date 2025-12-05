# Code for "Gaussian Mixture Layers for Neural Networks"
This repository contains the reference implementation for the paper:
> **Gaussian Mixture Layers for Neural Networks**  
> Sinho Chewi, Philippe Rigollet, Yuling Yan  
> Transactions on Machine Learning Research, 2025  
> [arXiv:2508.04883](https://arxiv.org/abs/2508.04883)

Code for each experiment in the paper:
1. Test Error: MNIST_GMM_test_error.py and Fashion_GMM_test_error.py 
2. Evolution of Gaussian components: MNIST_GMM_dynamic.py and Fashion_GMM_dynamic.py 
3. Mean field vs. “NTK” regime: MNIST_GMM_fix_beta.py and Fashion_GMM_fix_beta.py 
4. Monte Carlo reduction to fully connected layers: MNIST_subsample.py and Fashion_subsample.py 
5. Stacking multiple GM layers: MNIST_GMM_two_layers.py and Fashion_GMM_two_layers.py 
6. Experiments on CIFAR-10: CIFAR10_GMM.py and CIFAR10_NN.py 
7. Experiments on CIFAR-100: CIFAR100_GMM.py and CIFAR100_NN.py
