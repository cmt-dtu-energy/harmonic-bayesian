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
    arch.num_samples = 10
    arch.activation = "tanh"
    arch.pretrained = True
    arch.params = "params.npy"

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
    lambs.alpha = 1.0
    lambs.beta = 0.001

    # Optim
    cfg.optim = optim = config_dict.ConfigDict()
    optim.optimizer = "adam"
    optim.learning_rate = 1e-3
    optim.decay_rate = 0.9
    optim.decay_steps = 2000
    optim.num_epochs = 5000

    # Data
    cfg.data = data = config_dict.ConfigDict()
    data.from_db = True
    data.function = "polynomial"
    data.circular = True
    data.arbitrary = False
    data.noise = 1e-2
    data.field_idx = 10
    data.percentage = 0.05
    data.res = 256
    data.circ_res = 2000
    data.circ_res_2d = 4000
    data.lim = [-1, 1]
    data.n_eval = 200
    data.numerical = True
    data.size_seg = 20
    data.n_modes = 20
    data.mask_seed = 0
    data.gen_seed = 0
    data.r = 1.0

    # Eval
    cfg.eval = eval_cfg = config_dict.ConfigDict()
    eval_cfg.res_s = 128
    eval_cfg.cov_bins = 10
    eval_cfg.n_ensemble = 10
    eval_cfg.n_samples_GP = 25

    # Training
    cfg.train = train = config_dict.ConfigDict()
    train.steps = 2000
    train.mcmc_steps = 300
    train.n_chains = 5
    train.print_every = 1000
    train.log_lambs = False
    train.leapfrog_steps = 50
    train.lf_step_size = 2e-3
    train.burn_in = 50
    train.hmc_seed = 0
    train.wandb = wandb
    train.wandb_project = "harmonic_bayesian"

    return cfg
