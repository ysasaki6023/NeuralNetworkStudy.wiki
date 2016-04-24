Chainer exampleの中のGPU exampleを走らせるのが目的。

一点、init関数をフレキシブルに書くよう変更。

### 構造
    class MnistMLPParallel(chainer.Chain):
        def __init__(self, n_in, n_units, n_out):
            super(MnistMLPParallel, self).__init__()
            self.add_link("first0" ,MnistMLP(n_in, n_units // 2, n_units).to_gpu(0))
            self.add_link("first1" ,MnistMLP(n_in, n_units // 2, n_units).to_gpu(1))
            self.add_link("second0",MnistMLP(n_units, n_units // 2, n_out).to_gpu(0))
            self.add_link("second1",MnistMLP(n_units, n_units // 2, n_out).to_gpu(1))

        def __call__(self, x):
            # assume x is on GPU 0
            x1 = F.copy(x, 1)

            z0 = self.first0(x)
            z1 = self.first1(x1)

            # sync
            h0 = z0 + F.copy(z1, 0)
            h1 = z1 + F.copy(z0, 1)

            y0 = self.second0(F.relu(h0))
            y1 = self.second1(F.relu(h1))

            # sync
            y = y0 + F.copy(y1, 0)
            return y

### 性能

    # GPU: 0
    # unit: 1000
    # Minibatch-size: 10000
    # epoch: 200
    # Network type: simple

60,000画像をトレーニングに使用。
評価データでも98%程度は達成している。

![figure](https://github.com/ysasaki6023/NeuralNetworkStudy/blob/master/mnist/figure_1.png)
