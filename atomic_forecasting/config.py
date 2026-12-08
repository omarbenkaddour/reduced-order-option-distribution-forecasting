"""Paper defaults and reduced workflow checks."""
from dataclasses import dataclass, replace

DT = 1.0 / 252.0

@dataclass
class Config:
    seed: int = 0

    # Displaced initial variance.
    v0: float = 0.09
    kappa_v: float = 6.0
    theta_v: float = 0.04
    sigma_v: float = 0.30
    rho: float = -0.70

    # Split by complete independent outer paths.
    n_train_paths: int = 10
    n_val_paths: int = 2
    n_test_paths: int = 6
    T_days: int = 120

    N_inner: int = 20000
    inner_seed: int = 12345
    crn: bool = True
    taus: tuple = (30, 60, 90)

    kappa_lo: float = 0.80
    kappa_hi: float = 1.20
    n_strikes: int = 13
    n_dense: int = 41
    dense_lo: float = 0.75
    dense_hi: float = 1.25

    J: int = 20
    J_hi: int = 64
    P: int = 4


    hidden: int = 48
    n_epochs: int = 4000
    lr: float = 3e-3
    mb_pairs: int = 192

    curriculum_k: tuple = (2, 5, 10, 15)

    # Gives the final h=15 phase 40% of training.
    curriculum_frac: tuple = (0.15, 0.20, 0.25, 0.40)

    lam_m: float = 1.0
    lam_c: float = 1.0
    ss_max: float = 0.25
    ss_start_frac: float = 0.30
    ss_end_frac: float = 0.80
    cosine_lr: bool = True
    clip: float = 5.0
    a_max: float = 0.6
    log_every: int = 500

    # Mode B stabilization.
    kernel_pretrain_epochs: int = 1000
    kernel_pretrain_lr: float = 1e-3

    # Common model-selection protocol.
    val_horizons: tuple = (1, 5, 10, 15)
    val_every: int = 100
    val_origins: int = 16
    val_start_frac: float = 0.65
    val_patience: int = 8
    val_min_delta: float = 1e-4

    eval_origins: tuple = (1, 10, 20, 29, 38, 48, 57, 67, 76, 85, 95, 104)
    H: int = 15
    proj_tol: float = 1e-8
    uzawa_iters: int = 20000

    # Numerical certification.
    tilt_tol: float = 1e-12
    cert_tol: float = 1e-9



def quick_config():
    """Small end-to-end execution; retains 20 atoms but is not the paper run."""
    return replace(Config(), n_train_paths=2, n_val_paths=1, n_test_paths=2,
        T_days=16, N_inner=400, taus=(3, 6, 9), n_epochs=8,
        kernel_pretrain_epochs=3, mb_pairs=4, hidden=8,
        curriculum_k=(1, 2), curriculum_frac=(0.5, 0.5), H=3,
        val_every=2, val_start_frac=0.5, val_patience=3, val_origins=2,
        val_horizons=(1, 3), eval_origins=(1, 6, 11), log_every=2)
