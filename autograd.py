"""
Autograd Engine from Scratch — Pure NumPy
==========================================
A reverse-mode automatic differentiation engine built on top of NumPy arrays.

Core object: Tensor — wraps a numpy array and tracks the computation graph.
Each operation produces a new Tensor with:
  - data        : the forward value (numpy array)
  - grad        : the accumulated gradient (numpy array, same shape as data)
  - _parents    : the Tensors that produced this one
  - _backward() : closure that pushes grad from self back into its parents

Calling .backward() on a scalar Tensor:
  1. topologically orders the graph (parents before children)
  2. seeds the output grad to 1.0
  3. walks the order in reverse, invoking each node's _backward()

That is the entire algorithm. Everything else is just defining _backward
correctly for each operation.
"""

import numpy as np


class Tensor:
    """A node in a reverse-mode autograd graph."""

    def __init__(self, data, _parents=(), _op="", requires_grad=True):
        self.data = np.asarray(data, dtype=np.float64)
        self.grad = np.zeros_like(self.data)
        self.requires_grad = requires_grad
        self._parents = _parents
        self._op = _op
        self._backward = lambda: None  # no-op for leaves

    # ----- printing -----
    def __repr__(self):
        return f"Tensor(shape={self.data.shape}, op={self._op or 'leaf'})"

    # ----- helper: unbroadcast a gradient back to the parent's shape -----
    @staticmethod
    def _unbroadcast(grad, shape):
        """
        NumPy broadcasting expands tensors; the gradient must be summed
        along the broadcast axes to match the parent's original shape.
        """
        while grad.ndim > len(shape):
            grad = grad.sum(axis=0)
        for axis, dim in enumerate(shape):
            if dim == 1 and grad.shape[axis] != 1:
                grad = grad.sum(axis=axis, keepdims=True)
        return grad

    # ----- elementary ops -----
    def __add__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data + other.data, (self, other), "+")

        def _backward():
            self.grad = self.grad + Tensor._unbroadcast(out.grad, self.data.shape)
            other.grad = other.grad + Tensor._unbroadcast(out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __mul__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data * other.data, (self, other), "*")

        def _backward():
            self.grad = self.grad + Tensor._unbroadcast(other.data * out.grad, self.data.shape)
            other.grad = other.grad + Tensor._unbroadcast(self.data * out.grad, other.data.shape)
        out._backward = _backward
        return out

    def __matmul__(self, other):
        out = Tensor(self.data @ other.data, (self, other), "@")

        def _backward():
            self.grad = self.grad + out.grad @ other.data.T
            other.grad = other.grad + self.data.T @ out.grad
        out._backward = _backward
        return out

    def __neg__(self):
        return self * -1.0

    def __sub__(self, other):
        return self + (-other if isinstance(other, Tensor) else -other)

    def __truediv__(self, other):
        other = other if isinstance(other, Tensor) else Tensor(other, requires_grad=False)
        out = Tensor(self.data / other.data, (self, other), "/")

        def _backward():
            self.grad = self.grad + Tensor._unbroadcast(out.grad / other.data, self.data.shape)
            other.grad = other.grad + Tensor._unbroadcast(
                -self.data / (other.data ** 2) * out.grad, other.data.shape
            )
        out._backward = _backward
        return out

    def __pow__(self, p):
        assert isinstance(p, (int, float))
        out = Tensor(self.data ** p, (self,), f"**{p}")

        def _backward():
            self.grad = self.grad + p * (self.data ** (p - 1)) * out.grad
        out._backward = _backward
        return out

    # ----- reductions -----
    def sum(self, axis=None, keepdims=False):
        out = Tensor(self.data.sum(axis=axis, keepdims=keepdims), (self,), "sum")

        def _backward():
            g = out.grad
            if axis is not None and not keepdims:
                g = np.expand_dims(g, axis=axis)
            self.grad = self.grad + np.broadcast_to(g, self.data.shape).copy()
        out._backward = _backward
        return out

    def mean(self, axis=None, keepdims=False):
        n = self.data.size if axis is None else self.data.shape[axis]
        return self.sum(axis=axis, keepdims=keepdims) / float(n)

    # ----- activations -----
    def relu(self):
        out = Tensor(np.maximum(0, self.data), (self,), "relu")

        def _backward():
            self.grad = self.grad + (self.data > 0).astype(self.data.dtype) * out.grad
        out._backward = _backward
        return out

    def tanh(self):
        t = np.tanh(self.data)
        out = Tensor(t, (self,), "tanh")

        def _backward():
            self.grad = self.grad + (1.0 - t ** 2) * out.grad
        out._backward = _backward
        return out

    def exp(self):
        e = np.exp(self.data)
        out = Tensor(e, (self,), "exp")

        def _backward():
            self.grad = self.grad + e * out.grad
        out._backward = _backward
        return out

    def log(self):
        out = Tensor(np.log(self.data), (self,), "log")

        def _backward():
            self.grad = self.grad + (1.0 / self.data) * out.grad
        out._backward = _backward
        return out

    # ----- losses -----
    def log_softmax(self, axis=-1):
        """Numerically stable log-softmax along *axis*."""
        m = self.data.max(axis=axis, keepdims=True)
        shifted = self.data - m
        lse = np.log(np.exp(shifted).sum(axis=axis, keepdims=True))
        log_probs = shifted - lse
        out = Tensor(log_probs, (self,), "log_softmax")

        def _backward():
            # gradient of log_softmax wrt input z:
            #   dL/dz_i = dL/dlog_p_i  -  softmax_i * sum_j dL/dlog_p_j
            probs = np.exp(log_probs)
            sum_grad = out.grad.sum(axis=axis, keepdims=True)
            self.grad = self.grad + (out.grad - probs * sum_grad)
        out._backward = _backward
        return out

    def cross_entropy(self, targets):
        """Mean cross-entropy loss given integer class targets (B,)."""
        log_probs = self.log_softmax(axis=-1)
        n = self.data.shape[0]
        picked = log_probs.data[np.arange(n), targets]
        out_val = -picked.mean()
        out = Tensor(out_val, (log_probs,), "cross_entropy")

        def _backward():
            g = np.zeros_like(log_probs.data)
            g[np.arange(n), targets] = -1.0 / n
            log_probs.grad = log_probs.grad + g * out.grad
        out._backward = _backward
        return out

    # ----- the entry point -----
    def backward(self):
        """
        Compute gradients for every Tensor reachable from this node.

        Algorithm (Karpathy/micrograd style):
          1. Build a topological order: parents before children.
          2. Seed self.grad = 1 (the leaf of the loss).
          3. Walk reversed(order); call each node's _backward(), which
             pushes its grad into its parents using the chain rule.

        This is reverse-mode autodiff in ~10 lines.
        """
        topo, visited = [], set()

        def build(v):
            if id(v) in visited:
                return
            visited.add(id(v))
            for p in v._parents:
                build(p)
            topo.append(v)

        build(self)
        self.grad = np.ones_like(self.data)
        for v in reversed(topo):
            v._backward()


# ---------------------------------------------------------------------------
# Helper: numerical gradient (for unit-testing the engine against finite diffs)
# ---------------------------------------------------------------------------
def numerical_grad(f, x, eps=1e-6):
    """
    Central-difference gradient of f wrt every entry of x (numpy array).
    Used in train.py to verify our analytic gradients match finite diffs.
    """
    x = x.astype(np.float64)
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + eps
        fp = f(x)
        x[idx] = old - eps
        fm = f(x)
        x[idx] = old
        grad[idx] = (fp - fm) / (2 * eps)
        it.iternext()
    return grad
