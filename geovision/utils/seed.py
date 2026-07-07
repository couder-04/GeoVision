import os
import random
import numpy as np
import torch


def set_seed(seed: int = 42, deterministic: bool = True) -> None:
    """
    Set random seed for reproducible experiments.

    Args:
        seed (int): Random seed.
        deterministic (bool): Enable deterministic behavior where supported.
    """

    # -----------------------------
    # Python & NumPy
    # -----------------------------
    os.environ["PYTHONHASHSEED"] = str(seed)

    random.seed(seed)
    np.random.seed(seed)

    # -----------------------------
    # PyTorch
    # -----------------------------
    torch.manual_seed(seed)

    # -----------------------------
    # CUDA
    # -----------------------------
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False

            # PyTorch >= 1.8
            torch.use_deterministic_algorithms(True, warn_only=True)
        else:
            torch.backends.cudnn.benchmark = True

    # -----------------------------
    # Apple Silicon (MPS)
    # -----------------------------
    elif torch.backends.mps.is_available():
        # MPS uses torch.manual_seed()
        # No CuDNN or deterministic backend controls exist.
        if deterministic:
            try:
                torch.use_deterministic_algorithms(True, warn_only=True)
            except Exception:
                pass

    print(f" Random seed set to {seed}")