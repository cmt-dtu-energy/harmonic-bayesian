from typing import ClassVar

import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import torch
from jaxtyping import PRNGKeyArray

from hb.utils.data_utils import Dataset
from hb.utils.gp_utils import (
    epgp_nlml,
    epgp_nlml_torch,
    fit_epgp,
    get_optimiser,
)

jax.config.update("jax_enable_x64", True)


def train(params, data, epoch_max=1000, lr=1e-2) -> None:
    opt = torch.optim.Adam(
        [params["c"], params["log_Sigma"], params["log_sigma_n"]], lr=lr
    )
    # sched = torch.optim.lr_scheduler.StepLR(opt, epoch_max, gamma=0.1)
    for epoch in range(epoch_max):
        nlml = epgp_nlml_torch(params, data)
        print(
            f"Epoch {epoch + 1}/{epoch_max}\tNLML {nlml.detach():.3f}",
            f"\tsigma0 {params['log_sigma_n'].exp():.5f}\tc std {params['c'].std():.3f}",
            # f"\tlr {sched.get_last_lr()[0]}",
            end="\r",
        )
        opt.zero_grad()
        nlml.backward()
        opt.step()
        # sched.step()


class TestNLML:
    # Define the parameters and data
    n = 100
    m = 8
    epochs = 1
    lr = 1e-2
    atol = 1e-4  # Works with 1e-2

    params: ClassVar[dict] = {
        "log_Sigma": jnp.full((2 * m,), -jnp.log(2 * m)),
        "log_sigma_n": jnp.log(1e-3),
        "c": jr.normal(jr.PRNGKey(42), shape=(2 * m,), dtype=jnp.complex128),
    }

    params_t: ClassVar[dict] = {
        "log_Sigma": torch.from_numpy(np.array(params["log_Sigma"])).requires_grad_(),
        "log_sigma_n": torch.from_numpy(
            np.array(params["log_sigma_n"])
        ).requires_grad_(),
        "c": torch.from_numpy(np.array(params["c"]))
        .to(torch.complex128)
        .requires_grad_(),
    }
    key: ClassVar[PRNGKeyArray] = jr.PRNGKey(0)
    x_key, y_key, u_key = jr.split(key, 3)

    data = Dataset(
        X=jnp.astype(jr.uniform(x_key, (n, 2)), jnp.complex128),
        Y=jnp.astype(jr.uniform(x_key, (n, 2)), jnp.complex128),
        U=jnp.astype(jr.uniform(u_key, (n)), jnp.complex128).reshape(-1, 1),
    )

    data_t = Dataset(
        X=torch.from_numpy(np.array(data.X)).to(torch.complex128),
        Y=torch.from_numpy(np.array(data.Y)).to(torch.complex128),
        U=torch.from_numpy(np.array(data.U)).to(torch.complex128).reshape(-1, 1),
    )

    def test_params(self, atol=1e-5) -> None:
        for key in self.params:
            assert np.allclose(
                np.array(self.params[key]),
                self.params_t[key].detach().numpy(),
                atol=atol,
            )

    def test_data(self) -> None:
        # Check if the two implementations are close
        assert np.allclose(
            np.array(self.data.X), self.data_t.X.detach().numpy(), atol=1e-5
        )
        assert np.allclose(
            np.array(self.data.Y), self.data_t.Y.detach().numpy(), atol=1e-5
        )
        assert np.allclose(
            np.array(self.data.U), self.data_t.U.detach().numpy(), atol=1e-5
        )

    def test_nlml(self) -> None:
        # Test the JAX implementation
        nlml_jax = epgp_nlml(self.params, self.data)
        # Test the PyTorch implementation
        nlml_torch = epgp_nlml_torch(self.params_t, self.data_t)

        # Check if the two implementations are close
        assert np.allclose(np.array(nlml_jax), nlml_torch.detach().numpy(), atol=1e-5)

    def test_grad(self) -> None:
        # jax
        loss_grad_fn = jax.value_and_grad(epgp_nlml)
        # https://github.com/jax-ml/jax/issues/15872
        # Other convention for grad of complex numbers
        nlml, grad = loss_grad_fn(self.params, self.data)
        grad["c"] = jnp.conjugate(grad["c"])

        # torch
        nlml = epgp_nlml_torch(self.params_t, self.data_t)
        nlml.backward()

        for key in self.params:
            assert np.allclose(
                np.array(grad[key]),
                self.params_t[key].grad.detach().numpy(),
                atol=1e-5,
            )

    def test_opt(self) -> None:
        # jax
        optimiser = get_optimiser("adam", self.lr)
        params, _ = fit_epgp(self.params, self.data, optimiser, self.epochs)
        self.params = params

        # torch
        train(self.params_t, self.data_t, self.epochs, self.lr)

        self.test_params(self.atol)
        # key = "c"
        # assert np.allclose(
        #     np.array(self.params[key]),
        #     self.params_t[key].detach().numpy(),
        #     atol=self.atol,
        # )
