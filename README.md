# pinnsight

pinnsight is a Python source foundation for inspecting physics-informed neural network training. Version 0.0.1 provides a five-operation differentiation protocol and a backend detection helper.

## Current interface

- `Backend` declares `grad`, `jacobian`, `hvp`, `flatten`, and `to_numpy`. Concrete differentiation adapters, training hooks, diagnostics, and report generation are planned.
- `detect_backend(model)` returns `torch` for a PyTorch module. When JAX is discoverable, it returns `jax` for a tuple starting with a callable. The tuple test is a heuristic and does not check the remaining elements. Other inputs usually raise `ValueError`. An empty tuple raises `IndexError` when JAX is discoverable.

## Install from a source checkout

Use Python 3.10 or later. Run these commands from the repository root.

```sh
python -m pip install .
python -c "import pinnsight; print(pinnsight.__version__)"
```

The `torch` and `jax` extras install optional frameworks. The extras do not supply implementations for the five operations. To run the version smoke test, install the development extras and run `python -m pytest`.

The [project report](docs/pinnsight%20-%20Project%20Report.pdf) describes the source interface and verification. Cite the project using [CITATION.cff](CITATION.cff). The source is licensed under [Apache 2.0](LICENSE).
