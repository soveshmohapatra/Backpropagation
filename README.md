# Backpropagation from Scratch

A 3-part "Build in Public" series implementing reverse-mode automatic differentiation from first principles in pure NumPy, then cross-checking it against PyTorch.

## Series Overview

1. **Part 1: The Math of Reverse-Mode Autodiff** -- the chain rule, computation graphs, why reverse mode is the only viable choice for deep learning, and the role of broadcasting.
2. **Part 2: Pure NumPy Implementation** -- a 245-line `Tensor` class with the operations needed to train an MLP, plus an MLP architecture mirroring a `torch.nn.Module` baseline.
3. **Part 3: Cross-Checking Against PyTorch** -- gradient verification to within machine epsilon, training comparison on the two-moons dataset, and an explanation of the surprising 4x speed advantage of NumPy on small models.

## Files

- `autograd.py` -- Tensor class, elementary ops, backward engine (pure NumPy)
- `mlp.py` -- Linear layer, MyMLP (autograd), TorchMLP (baseline), weight-copy helper
- `train.py` -- moons dataset, gradient cross-check, training loops, visualization

## Key Results

| Test | Result |
|------|--------|
| Max abs gradient diff vs PyTorch (any param) | 3.73e-17 |
| Max abs gradient diff vs finite differences  | 7.75e-11 |
| Final accuracy -- Our autograd               | 97.10%   |
| Final accuracy -- PyTorch                    | 96.90%   |
| Wall-clock training time -- Our autograd     | 0.4s     |
| Wall-clock training time -- PyTorch          | 1.6s     |

**Key insight:** The chain rule, applied to a topologically-sorted DAG, *is* the entire algorithm behind every modern deep-learning framework. PyTorch's value is not the algorithm -- it is everything around the algorithm: broadcasting infrastructure, GPU backends, distributed training, mixed precision, view semantics, and the engineering to keep all of it consistent.

## Architecture

```
Input (B, 2)
   |
Linear(2, 32)        [W, b are autograd Tensors]
   |
tanh                 [_backward closure: (1 - tanh^2) * grad]
   |
Linear(32, 32)
   |
tanh
   |
Linear(32, 2)        -> logits (B, 2)
   |
log_softmax + cross_entropy   -> scalar loss
   |
loss.backward()      [topo sort + reverse walk over the DAG]
```

## Requirements

- Python 3.10+
- numpy
- torch (used only as the cross-check reference; not in the autograd path)
- matplotlib

## Usage

```bash
python train.py
```

Outputs: `train.log`, `moons_data.png`, `gradient_check.png`, `decision_boundary_ours.png`, `decision_boundary_torch.png`, `training_curves.png`.
