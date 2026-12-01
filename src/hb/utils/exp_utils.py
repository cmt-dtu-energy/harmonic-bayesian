from pathlib import Path

import jax
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, PRNGKeyArray
from ml_collections import config_dict

from hb.configs.circ_gpr import get_config
from hb.models import load_model
from hb.train import train
from hb.utils.data_utils import (
    Dataset,
    get_data,
    get_data_from_db,
    get_path,
    get_polar_angle_2D,
    get_polar_field_2D,
)
from hb.utils.plot_utils import plt_bnd_obs, plt_field_obs, plt_obs

jax.config.update("jax_enable_x64", True)


def get_exp_data(
    key: PRNGKeyArray,
    percentage: float = 0.05,
    noise: float = 1e-2,
    size_seg: int = 20,
    data_type: str = "db",
    field_idx: int = -1,
    plotting: bool = True,
) -> tuple[
    config_dict.ConfigDict,
    Dataset,
    Dataset,
    Array,
    Array,
    Path,
    dict[str, Array],
]:
    """Get the experimental data."""
    cfg = get_config()
    cfg.data.from_db = "db" in data_type
    cfg.data.circular = "2d" not in data_type
    cfg.data.arbitrary = "2d" in data_type
    cfg.data.size_seg = size_seg
    cfg.data.field_idx = -1 if field_idx == "fn" else field_idx

    if cfg.data.from_db:
        # Potential at boundary from trained PINN with p=1
        cfg.data.percentage = 1
        cfg.data.noise = 0
        cfg.arch.setup = "msp-circ"

        if not (get_path(cfg) / "params.npy").exists():
            train(cfg)
        elif plotting:
            print("Loading pretrained model parameters...")

        params = jnp.load(get_path(cfg) / "params.npy")
        msp_predict = load_model(params, cfg.arch)
    else:
        # Scalar potential is solution function
        msp_predict = None

    cfg.data.percentage = percentage
    cfg.data.noise = noise
    cfg.data.mask_seed = int(jr.randint(key, (1,), 0, 1000)[0])
    data = get_data(cfg, msp_predict)

    field_name = "fn" if field_idx == -1 else field_idx
    fname = f"{field_name}_{percentage}_{size_seg}_{noise!s}_{cfg.data.mask_seed!s}"
    ffolder = Path(__file__).parent.resolve() / ".." / ".." / ".." / "figs" / fname
    if plotting and not Path(ffolder).exists():
        Path(ffolder).mkdir(parents=True, exist_ok=True)

    # Training set with negative magnetic field observations
    training_set = Dataset(
        X=data.c_obs,
        Y=data.f_obs,
        Y_polar=get_polar_field_2D(data.f_obs, data.c_obs),
        U=data.msp_obs,
    )

    if cfg.data.arbitrary:
        # Ground-truth
        ground_truth_set = Dataset(
            X=data.c_gt[cfg.data.circ_res :],
            Y=data.f_gt[cfg.data.circ_res :],
            Y_polar=get_polar_field_2D(
                data.f_gt[: cfg.data.circ_res], data.c_gt[: cfg.data.circ_res]
            ),
            U=data.msp_gt[cfg.data.circ_res :],
        )
        # Observed indices
        idx_obs = jnp.where(
            (data.c_gt[cfg.data.circ_res :] == data.c_obs[:, None]).all(2).any(0)
        )[0]

        if plotting:
            # Plotting ground-truth with observations
            if cfg.data.from_db:
                _, _, f_ij = get_data_from_db(cfg)
                plt_field_obs(
                    jnp.moveaxis(f_ij, 0, -1),
                    cfg.data.lim,
                    cfg.data.res,
                    dpts_obs=training_set.X,
                    dB_obs=training_set.Y,
                    dpts=data.c_gt[: cfg.data.circ_res],
                    dB=data.f_gt[: cfg.data.circ_res],
                    c="yellow",
                    cmap="berlin",
                    title=(r"$F_x(x,y)$", r"$F_y(x,y)$"),
                    colorbar=True,
                    cbar_label="[A/m]",
                    circular=True,
                    ffolder=ffolder,
                    fname="B_2d",
                )
            else:
                for i in range(2):
                    plt_obs(
                        ground_truth_set.X,
                        ground_truth_set.Y[:, i],
                        c_obs=training_set.X,
                        label=r"$F_{" + ["x", "y"][i] + "}(x,y)$",
                        ffolder=ffolder,
                        fname=f"B_{['x', 'y'][i]}_2d",
                    )
                    plt_obs(
                        training_set.X,
                        training_set.Y[:, i],
                        label=r"$F_{" + ["x", "y"][i] + "}(x,y)$",
                        ffolder=ffolder,
                        fname=f"B_{['x', 'y'][i]}_2d_obs",
                    )
    else:
        # Ground-truth
        ground_truth_set = Dataset(
            X=data.c_gt,
            Y=data.f_gt,
            Y_polar=get_polar_field_2D(data.f_gt, data.c_gt),
            U=data.msp_gt,
        )
        # Observed indices
        idx_obs = jnp.where((data.c_gt == data.c_obs[:, None]).all(2).any(0))[0]

        if plotting:
            # Plotting ground-truth with observations
            plt_bnd_obs(
                get_polar_angle_2D(training_set.X),
                training_set.Y_polar[0],
                get_polar_angle_2D(ground_truth_set.X),
                ground_truth_set.Y_polar[0],
                label=r"$F_r(\theta)$",
                ffolder=ffolder,
                fname="dB_r",
            )

    # Set config for pd.DataFrame
    results = {
        "noise": noise,
        "percentage": percentage,
        "size_seg": size_seg,
        "data": data_type,
        "field_idx": field_name,
    }

    return (
        cfg,
        training_set,
        ground_truth_set,
        data.c_gt,
        idx_obs,
        ffolder,
        results,
    )


def calc_res(
    y_pred: Array,
    y_obs: Array,
    y_true_obs: Array,
    y_polar: Array,
    cov_bins: int,
    res: dict[str, Array],
    suffix: str = "",
) -> dict[str, Array]:
    res["mse" + suffix] = jnp.mean(jnp.square(y_pred - y_true_obs), axis=(1, 2))
    res["mae_rel" + suffix] = jnp.mean(
        jnp.abs((y_pred - y_true_obs) / jnp.array(y_true_obs)),
        axis=(1, 2),
    )
    res["div" + suffix] = jnp.abs(jnp.sum(y_polar[:, 0], axis=1))
    res["curl" + suffix] = jnp.abs(jnp.sum(y_polar[:, 1], axis=1))

    coverage = []
    for conf in jnp.linspace(0.1, 0.9, cov_bins):
        # Calculate empirical lower and upper quantiles
        alpha = (1 - conf) / 2

        lower_quantile = jnp.quantile(y_pred, alpha, axis=0)
        upper_quantile = jnp.quantile(y_pred, 1 - alpha, axis=0)

        # Check if true values fall within the interval
        within_bounds = (y_obs >= lower_quantile) & (y_obs <= upper_quantile)
        coverage.append(float(jnp.mean(within_bounds)))

    res["cov" + suffix] = jnp.array(coverage)

    return res


def calc_res_eval(
    y_pred: Array,
    y_true: Array,
    y_polar: Array,
    y_polar_true: Array,
    cov_bins: int,
    res: dict[str, Array],
    suffix: str = "",
) -> dict[str, Array]:
    """Metrics against the noise-free field at held-out points.

    Args:
        y_pred (Array): Field samples at evaluation points of shape (S, N, 2)
        y_true (Array): Noise-free field at evaluation points of shape (N, 2)
        y_polar (Array): Polar field samples on the boundary of shape (S, 2, N_bnd)
        y_polar_true (Array): Noise-free polar field on the boundary of shape
            (2, N_bnd)
        cov_bins (int): Number of nominal coverage levels in [0.1, 0.9]
        res (dict): Results dictionary to update
        suffix (str): Suffix of the metric keys

    Returns:
        res (dict): Results dictionary
    """
    y_pred = jnp.asarray(y_pred)
    y_true = jnp.asarray(y_true)
    y_mean = jnp.mean(y_pred, axis=0)

    # Accuracy of the posterior mean
    res["rel_l2" + suffix] = jnp.linalg.norm(y_mean - y_true) / jnp.linalg.norm(
        y_true
    )
    res["mse" + suffix] = jnp.mean(jnp.square(y_mean - y_true))
    res["mae" + suffix] = jnp.mean(jnp.abs(y_mean - y_true))
    # Unstable where the field is close to zero, kept for comparison with Table 1
    res["mae_rel" + suffix] = jnp.mean(jnp.abs((y_mean - y_true) / y_true))

    # Net flux and circulation, absolute and relative to the total absolute
    # boundary flux of the ground truth
    flux_gt = jnp.sum(jnp.abs(y_polar_true[0]))
    res["flux_gt"] = flux_gt
    res["div" + suffix] = jnp.abs(jnp.sum(y_polar[:, 0], axis=1))
    res["curl" + suffix] = jnp.abs(jnp.sum(y_polar[:, 1], axis=1))
    res["div_rel" + suffix] = res["div" + suffix] / flux_gt
    res["curl_rel" + suffix] = res["curl" + suffix] / flux_gt

    # Coverage of central intervals of the latent field, pooled over both field
    # components and per component (_x, _y)
    levels = jnp.linspace(0.1, 0.9, cov_bins)
    within_bounds = []
    for conf in levels:
        alpha = (1 - conf) / 2
        lower_quantile = jnp.quantile(y_pred, alpha, axis=0)
        upper_quantile = jnp.quantile(y_pred, 1 - alpha, axis=0)
        within_bounds.append((y_true >= lower_quantile) & (y_true <= upper_quantile))
    # Coverage per level and component of shape (cov_bins, 2)
    coverage_comp = jnp.mean(jnp.stack(within_bounds), axis=1)

    # PIT values of shape (N, 2), uniform if calibrated
    pit = jnp.mean(y_pred <= y_true, axis=0)

    for comp, coverage, pit_comp in [
        ("", coverage_comp.mean(axis=1), pit),
        ("_x", coverage_comp[:, 0], pit[:, 0]),
        ("_y", coverage_comp[:, 1], pit[:, 1]),
    ]:
        res["cov" + comp + suffix] = coverage
        res["rmsce" + comp + suffix] = jnp.sqrt(jnp.mean(jnp.square(coverage - levels)))
        res["msd" + comp + suffix] = jnp.mean(coverage - levels)
        # Density over 20 bins in [0, 1]
        res["pit_hist" + comp + suffix] = jnp.histogram(
            pit_comp.ravel(), bins=20, range=(0, 1), density=True
        )[0]

    # Sharpness: mean width of the central 90% interval
    res["w90" + suffix] = jnp.mean(
        jnp.quantile(y_pred, 0.95, axis=0) - jnp.quantile(y_pred, 0.05, axis=0)
    )

    # Sample-based CRPS: E|X - y| - 0.5 E|X - X'|, via sorted samples
    n_samples = y_pred.shape[0]
    y_sorted = jnp.sort(y_pred, axis=0)
    weights = (2 * jnp.arange(1, n_samples + 1) - n_samples - 1).reshape(-1, 1, 1)
    spread = jnp.sum(weights * y_sorted, axis=0) / n_samples**2
    res["crps" + suffix] = jnp.mean(
        jnp.mean(jnp.abs(y_pred - y_true), axis=0) - spread
    )

    return res
