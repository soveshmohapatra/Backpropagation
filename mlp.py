"""
MLP Built on the Autograd Engine — Pure NumPy
==============================================
Mirrors the structure of neural_ode.py from the Neural ODE series:
  - Linear        : a single dense layer (weights + bias, both Tensors)
  - MyMLP         : multi-layer perceptron composed of Linears
  - TorchMLP      : identical architecture but using PyTorch's nn.Module,
                    so train.py can verify our gradients match torch's exactly.

The point of this file: prove our hand-written backward pass is equivalent
to PyTorch's autograd on a real model, not just toy scalar examples.
"""

import numpy as np
import torch
import torch.nn as nn

from autograd import Tensor


# ---------------------------------------------------------------------------
# 1. Parameter initialization
# ---------------------------------------------------------------------------
def init_linear(in_dim, out_dim, rng):
    """
    Kaiming-uniform init, matching torch.nn.Linear's default.
    Returns (W, b) as NumPy arrays so the same values can seed both
    the autograd Linear and the PyTorch Linear for an exact comparison.
    """
    bound = 1.0 / np.sqrt(in_dim)
    W = rng.uniform(-bound, bound, size=(in_dim, out_dim))
    b = rng.uniform(-bound, bound, size=(out_dim,))
    return W.astype(np.float64), b.astype(np.float64)


# ---------------------------------------------------------------------------
# 2. Linear layer (autograd-Tensor version)
# ---------------------------------------------------------------------------
class Linear:
    """y = x @ W + b  using the autograd Tensor."""

    def __init__(self, in_dim, out_dim, rng):
        W, b = init_linear(in_dim, out_dim, rng)
        self.W = Tensor(W)
        self.b = Tensor(b)

    def __call__(self, x):
        return x @ self.W + self.b

    def parameters(self):
        return [self.W, self.b]


# ---------------------------------------------------------------------------
# 3. MLP using our own autograd
# ---------------------------------------------------------------------------
class MyMLP:
    """
    in_dim -> hidden -> hidden -> out_dim  with tanh activations.

    Tanh is chosen (rather than ReLU) because it stresses the autograd engine:
    a non-monotonic gradient that NumPy implements through the (1-t^2) closure.
    Any error in our backward formula shows up immediately in the gradient check.
    """

    def __init__(self, in_dim, hidden, out_dim, rng):
        self.fc1 = Linear(in_dim, hidden, rng)
        self.fc2 = Linear(hidden, hidden, rng)
        self.fc3 = Linear(hidden, out_dim, rng)

    def __call__(self, x):
        h = self.fc1(x).tanh()
        h = self.fc2(h).tanh()
        return self.fc3(h)

    def parameters(self):
        return self.fc1.parameters() + self.fc2.parameters() + self.fc3.parameters()

    def zero_grad(self):
        for p in self.parameters():
            p.grad = np.zeros_like(p.data)


# ---------------------------------------------------------------------------
# 4. Identical MLP using PyTorch (for the cross-check)
# ---------------------------------------------------------------------------
class TorchMLP(nn.Module):
    """Same architecture as MyMLP, weights are explicitly copied in train.py."""

    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, out_dim)

    def forward(self, x):
        h = torch.tanh(self.fc1(x))
        h = torch.tanh(self.fc2(h))
        return self.fc3(h)


def copy_weights_to_torch(my: MyMLP, tm: TorchMLP):
    """Force the PyTorch model to use exactly the same parameter values as MyMLP."""
    pairs = [(my.fc1, tm.fc1), (my.fc2, tm.fc2), (my.fc3, tm.fc3)]
    with torch.no_grad():
        for my_lin, t_lin in pairs:
            # MyMLP stores W as (in, out); nn.Linear stores it as (out, in).
            t_lin.weight.copy_(torch.tensor(my_lin.W.data.T, dtype=torch.float64))
            t_lin.bias.copy_(torch.tensor(my_lin.b.data, dtype=torch.float64))
