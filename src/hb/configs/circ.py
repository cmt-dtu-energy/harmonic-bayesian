from ml_collections import config_dict


def get_config(wandb=False) -> config_dict.ConfigDict:
    """Get the default hyperparameter configuration."""
    cfg = config_dict.ConfigDict()

    # Architecture
    cfg.arch = arch = config_dict.ConfigDict()
    arch.setup = "msp-circ"
    arch.seed = 0
    arch.width = 8
    arch.depth = 3
    arch.logvar = -7.0
    arch.num_samples = 10
    arch.activation = "tanh"
    arch.pretrained = False
    arch.params = "vi-8-5-f-16.npy"
    # arch.complex = False

    arch.fourier = fourier = config_dict.ConfigDict()
    fourier.enabled = False
    fourier.k_order = 16
    fourier.k_lim = [-0.75, 0.25]

    # Scalings
    cfg.scalings = scalings = config_dict.ConfigDict()
    scalings.setup = config_dict.placeholder(str)
    scalings.T = 0.1
    scalings.rho = 0.999
    scalings.alpha = 0.999
    scalings.momentum = 0.9
    scalings.update_every_steps = 100

    scalings.lambs = lambs = config_dict.ConfigDict()
    lambs.div = 1.0
    lambs.curl = 1.0
    lambs.mse = 1.0
    lambs.mse_r1 = 1.0
    lambs.mse_r2 = 1.0
    lambs.mse_r3 = 1.0
    lambs.alpha = 1.0
    lambs.beta = 0.001

    # Optim
    cfg.optim = optim = config_dict.ConfigDict()
    optim.learning_rate = 1e-2
    optim.decay_rate = 0.9
    optim.decay_steps = 2000

    # Data
    cfg.data = data = config_dict.ConfigDict()
    data.from_db = True
    data.function = "polynomial"
    data.circular = False
    data.arbitrary = True
    data.r = [0.5, 1.0]
    data.field_idx = 10
    data.percentage = 0.05
    data.res = 256
    data.circ_res = 2000
    data.lim = [-1, 1]
    data.n_eval = 200
    data.numerical = True
    data.size_seg = 20
    data.n_modes = 20
    data.mask_seed = 0
    data.gen_seed = 0

    # Training
    cfg.train = train = config_dict.ConfigDict()
    train.steps = 20000
    train.print_every = 5000
    train.log_lambs = False
    train.leapfrog_steps = 50
    train.lf_step_size = 1e-3
    train.burn_in = 10000
    train.hmc_seed = 0
    train.wandb = wandb
    train.wandb_project = "dmfp_bnd"

    return cfg
