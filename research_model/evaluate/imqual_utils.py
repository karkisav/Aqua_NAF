"""
# > Utility functions for image quality assessment:
#     - SSIM (Structural Similarity) via skimage reference implementation
#     - PSNR (Peak Signal to Noise Ratio) via skimage reference implementation
# > Based on: Wang et al., "Image quality assessment: from error visibility 
#     to structural similarity", IEEE TIP 2004
"""
import numpy as np
from skimage.metrics import structural_similarity, peak_signal_noise_ratio


def getSSIM(X, Y):
    """
       Computes the mean structural similarity between two images.
       Uses skimage's reference implementation (Gaussian window, no Bessel's correction).
       Supports grayscale (H,W) and multichannel (H,W,C) images with uint8 [0,255] range.
    """
    assert X.shape == Y.shape, "Images provided have different dimensions"
    if X.ndim == 2:
        return structural_similarity(X, Y, data_range=255)
    else:
        return structural_similarity(X, Y, data_range=255, channel_axis=-1)


def getPSNR(X, Y):
    """
       Computes the peak signal-to-noise ratio between two images.
       Returns float('inf') for identical images (correct behavior).
    """
    return peak_signal_noise_ratio(np.array(X, dtype=np.float64),
                                   np.array(Y, dtype=np.float64),
                                   data_range=255)



