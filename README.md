# pinnsight

A Python interface layer for planned training diagnostics of physics-informed neural networks (PINNs): a five-operation differentiation protocol and a helper that tells PyTorch models from JAX-style models.

[![CI](https://github.com/iamrezabarzegar/pinnsight/actions/workflows/ci.yml/badge.svg)](https://github.com/iamrezabarzegar/pinnsight/actions/workflows/ci.yml)

> **Status: pre-release, version 0.0.1.** The `Backend` protocol and `detect_backend()` are implemented and tested. The PyTorch and JAX adapters, the training recorder, the four diagnostics and the report generator are planned and do not exist in this version.

![Diagram of pinnsight 0.0.1: a model object goes into detect_backend(), which returns a label or raises an exception; below it, the Backend protocol with five boxes for grad, jacobian, hvp, flatten and to_numpy, none of them backed by a concrete adapter](docs/images/backend-detection-and-protocol.png)

*Figure 1. The two parts of version 0.0.1. `detect_backend()` maps a model object to a backend label or raises an exception, and the `Backend` protocol declares the five operations that future adapters must implement. The figure is taken from the project report.*

## What it does

A PINN minimizes a composite loss, for example a PDE residual term plus boundary and initial condition terms. The total can be small while the gradients of its terms differ by orders of magnitude [1], networks learn high-frequency components slowly [2], and time-dependent problems can be solved out of causal order [3]. I started pinnsight to diagnose these four failure modes (loss imbalance, gradient conflict, spectral bias and causality violation) in an existing training loop. Every diagnostic needs the same few quantities from the framework: gradients, Jacobians and curvature. So I first wrote one interface for those quantities, meant to sit between the diagnostics and PyTorch or JAX, so that each diagnostic would be written once.

Version 0.0.1 contains that interface and nothing that computes with it yet:

| Name | Kind | Behavior in 0.0.1 |
| --- | --- | --- |
| `Backend` | `typing.Protocol`, runtime checkable | Declares five methods. `isinstance(obj, Backend)` is true when `obj` has all five, whatever they return. |
| `detect_backend(model)` | function | Returns `"torch"` or `"jax"`, or raises `ValueError` (see the table below). |
| `__version__` | string | `"0.0.1"` |

## The backend protocol

The module docstring of `pinnsight/backends/base.py` sets the rule that every metric is written against this protocol and never against `torch.*` or `jax.*` directly. For a scalar loss $L$ and parameters $\theta$:

| Method | Signature | Intended result |
| --- | --- | --- |
| `grad` | `grad(scalar, params)` | $g = \nabla_\theta L$, flattened to one vector with the dtype of the parameters |
| `jacobian` | `jacobian(fn, x, params)` | $J_{ij} = \partial f(x_i;\theta) / \partial \theta_j$ for `fn(params, x)`, shape `[len(x), num_params]`, meant for the empirical neural tangent kernel |
| `hvp` | `hvp(scalar, params, v)` | Hessian-vector product $Hv = (\nabla_\theta^2 L)\ v$ |
| `flatten` | `flatten(params)` | all parameters as one 1-D vector |
| `to_numpy` | `to_numpy(x)` | a detached NumPy array, for either framework |

Each method body is `...`. The package contains no class that implements them.

## Backend detection

`detect_backend(model)` checks three things in order:

1. It tries to import PyTorch and returns `"torch"` if `model` is a `torch.nn.Module`.
2. If `importlib.util.find_spec("jax")` finds JAX and `model` is a tuple whose first element is callable, it returns `"jax"`. This is the `(apply_fn, params)` convention.
3. Otherwise it raises `ValueError`.

I ran it on these inputs on 9 December 2026 (Linux x86-64, CPU only). The middle column puts an empty package named `jax` on `PYTHONPATH`, which makes JAX discoverable without installing it, as in the project report.

| Input | Neither library installed (Python 3.12.3) | JAX discoverable, simulated (Python 3.12.3) | PyTorch 2.15.0 and JAX 0.10.2 installed (Python 3.11.18) |
| --- | --- | --- | --- |
| `torch.nn.Linear(2, 1)` | not run | not run | `torch` |
| `(apply_fn, params)` | `ValueError` | `jax` | `jax` |
| `(print,)`, a one-element callable tuple | `ValueError` | `jax` | `jax` |
| `()`, an empty tuple | `ValueError` | `IndexError` | `IndexError` |
| `(3, print)` | `ValueError` | `ValueError` | `ValueError` |
| `[apply_fn, params]`, a list | `ValueError` | `ValueError` | `ValueError` |
| `object()` | `ValueError` | `ValueError` | `ValueError` |
| a JAX parameter dict on its own | not run | not run | `ValueError` |
| a `torch.Tensor` or a JAX array | not run | not run | `ValueError` |

The one-element and empty tuples show that the JAX branch is a heuristic on the shape of the input. It does not check that the second element is a parameter tree.

## Usage

I ran both examples with the package installed from this repository in Python 3.11.18, PyTorch 2.15.0 (CPU build) and JAX 0.10.2. The printed output is shown in the comments.

```python
import pinnsight
from pinnsight import Backend, detect_backend

print(pinnsight.__version__)                      # 0.0.1

import torch

net = torch.nn.Sequential(torch.nn.Linear(2, 32), torch.nn.Tanh(), torch.nn.Linear(32, 1))
print(detect_backend(net))                        # torch

import jax.numpy as jnp


def apply_fn(params, x):
    return jnp.tanh(x @ params["w"])


params = {"w": jnp.ones((2, 1))}
print(detect_backend((apply_fn, params)))         # jax

try:
    detect_backend([apply_fn, params])
except ValueError as err:
    print(err)
# Cannot detect backend from model type. Pass backend='torch' or backend='jax' explicitly to Scope().
```

The error message already refers to `Scope()`, the planned entry point, which does not exist in 0.0.1.

The runtime check of the protocol looks only at method names:

```python
from pinnsight import Backend


class GradOnly:
    def grad(self, scalar, params): ...


class AllFive:
    def grad(self, scalar, params): ...
    def jacobian(self, fn, x, params): ...
    def hvp(self, scalar, params, v): ...
    def flatten(self, params): ...
    def to_numpy(self, x): ...


print(isinstance(GradOnly(), Backend))            # False
print(isinstance(AllFive(), Backend))             # True
print(AllFive().grad(0.0, None))                  # None
```

## Installation

pinnsight needs Python 3.10 or later. It is not on PyPI (there was no project of that name on 9 December 2026), so install it from GitHub:

```sh
python -m pip install "git+https://github.com/iamrezabarzegar/pinnsight.git"
python -c "import pinnsight; print(pinnsight.__version__)"
```

or from a clone, with the development tools:

```sh
git clone https://github.com/iamrezabarzegar/pinnsight.git
cd pinnsight
python -m pip install -e ".[dev]"
```

The core dependencies are NumPy and Matplotlib; the code imports only NumPy so far. The extras `torch`, `jax`, `viz` and `wandb` install those third-party packages and nothing else. No pinnsight code uses them yet.

## Tests and continuous integration

The workflow in `.github/workflows/ci.yml` runs on every push and pull request to `main`, on Ubuntu with Python 3.10, 3.11 and 3.12. It installs the package with the `dev` extras, runs the tests and runs the linter:

```sh
pip install -e ".[dev]"
pytest tests/ -v --tb=short
ruff check pinnsight/
```

The test suite has one smoke test, which checks the version string. The workflow had been failing at the lint step: ruff 0.17.6 reported three errors (an unsorted `__all__` in `pinnsight/__init__.py`, an unsorted import block and a nested `if` in `pinnsight/backends/base.py`). I fixed them on 9 December 2026 and ran the three steps in a fresh virtual environment for each Python version (Linux x86-64, pytest 9.2.0, ruff 0.17.6):

| Python | Install | Tests | Lint |
| --- | --- | --- | --- |
| 3.10.22 | succeeded | 1 passed | all checks passed |
| 3.11.18 | succeeded | 1 passed | all checks passed |
| 3.12.3 | succeeded | 1 passed | all checks passed |

The fix does not change behavior. The earlier and the fixed `detect_backend` gave the same result or exception for every input I could run in each environment (the rows marked "not run" need a library that environment did not have).

## Project layout

```text
pinnsight/
  __init__.py        version and public exports
  backends/
    base.py          Backend protocol and detect_backend()
tests/
  test_smoke.py      version check
docs/
  pinnsight - Project Report.pdf
  pinnsight - Project Report.docx
  images/            README figure
.github/workflows/ci.yml
CITATION.cff
pyproject.toml
```

## Limitations

- The source names `TorchBackend`, `JaxBackend`, `Scope`, `RunHistory` and `Diagnosis`, which do not exist in 0.0.1.
- No differentiation is implemented. A class passes the `Backend` check as long as it defines the five method names.
- JAX detection depends on the shape of a tuple and on whether JAX can be found. A JAX parameter dict, a JAX array or a `torch.Tensor` on its own raises `ValueError`, and an empty tuple raises `IndexError` instead of `ValueError` when JAX is discoverable.
- The tests cover only the version string. The detection results above come from my own runs, not from the test suite.
- There is no release tag and no PyPI release.

## Project report

The project report covers the motivation, the source, the verification and the limits of version 0.0.1:
[PDF](docs/pinnsight%20-%20Project%20Report.pdf) | [Word](docs/pinnsight%20-%20Project%20Report.docx)

## Citation

The repository has a `CITATION.cff` file (Citation File Format 1.2.0), so GitHub shows a "Cite this repository" entry. The file validates with `cffconvert --validate`.

## License

Apache License 2.0. See [LICENSE](LICENSE).

## References

1. S. Wang, Y. Teng and P. Perdikaris, "Understanding and Mitigating Gradient Flow Pathologies in Physics-Informed Neural Networks," *SIAM Journal on Scientific Computing*, 2021.
2. S. Wang, H. Wang and P. Perdikaris, "On the eigenvector bias of Fourier feature networks: From regression to solving multi-scale PDEs with physics-informed neural networks," *Computer Methods in Applied Mechanics and Engineering*, 2021.
3. S. Wang, S. Sankaran and P. Perdikaris, "Respecting causality is all you need for training physics-informed neural networks," arXiv:2203.07404, 2022.

## Author

Reza Barzegar, B.Sc. student in Mechanical Engineering, Sharif University of Technology
