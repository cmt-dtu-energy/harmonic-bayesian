from collections.abc import Callable

import jax
from jaxtyping import Array, Float, Scalar


def curl_free(base_kernel: Callable[..., Scalar]) -> Callable:
    """
    Defines a curl-free (multi-output) covariance function for a vector field.

    The kernel is the cross Hessian of a scalar base kernel,
    K(x, y) = d^2 k(x, y) / dx dy^T, which works in any dimension D.
    For the squared-exponential kernel this gives Eq. (28) of the paper.
    """
    d2kdxdy = jax.jacfwd(jax.jacrev(base_kernel, argnums=0), argnums=1)

    def k(x: Float[Array, "D"], y: Float[Array, "D"]) -> Float[Array, "D D"]:
        return d2kdxdy(x, y)

    return k
