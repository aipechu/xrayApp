# download_pspnet_weights.py
import torch
import torchxrayvision as xrv
import os

print("TorchXRayVision cache dir:", xrv.utils.get_cache_dir())

# This will trigger the usual PSPNet download (once) and cache the weights
model = xrv.baseline_models.chestx_det.PSPNet()
model.eval()

print("PSPNet loaded. Check the above cache directory for the weights file.")