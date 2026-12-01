# harmonic-bayesian

Statistical solutions to underdetermined Laplace’s equation

## Installation

```
conda env create -f env-harmonic-bayes.yml
# For torch support
pip install torch --index-url https://download.pytorch.org/whl/cu126
```

### From scratch with latest python

```
conda create -n harmonic-bayes python=3.14
conda activate harmonic-bayes
pip install -e .
pip install git+https://github.com/kstensbo/dgp.git@main
```

### Latex installation for scienceplots

https://github.com/garrettj403/SciencePlots/wiki/FAQ#installing-latex

## Adding curl-free kernel to dgp.kernels

```python
def curl_free(base_kernel: Callable | Sequence[Sequence[Callable]]) -> Callable:
    """
    Defines a curl-free (multi-output) covariance function for a vector field.
    """

    if callable(base_kernel):
        d2kdxdy = [
            [
                jax.jacfwd(jax.jacrev(base_kernel, argnums=0), argnums=1)
                for _ in range(3)
            ]
            for _ in range(3)
        ]

    else:
        d2kdxdy = [
            [
                jax.jacfwd(jax.jacrev(base_kernel[i][j], argnums=0), argnums=1)
                for j in range(3)
            ]
            for i in range(3)
        ]

    def k(x: Float[Array, "D"], y: Float[Array, "D"]) -> Float[Array, "D D"]:
        K = d2kdxdy[0][0](x, y)
        return K

    return k
```