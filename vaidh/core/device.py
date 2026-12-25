import os

import torch


def best_device() -> str:
    # VAIDH_DEVICE=cpu forces the CPU, e.g. to match numbers recorded on another machine.
    forced = os.environ.get("VAIDH_DEVICE")
    if forced:
        return forced
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"
