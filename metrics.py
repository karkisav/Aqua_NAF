"""
Image Quality Metrics for Underwater Images
- UIQM: Underwater Image Quality Measure (non-reference)
- UCIQE: Underwater Color Image Quality Evaluation (non-reference)
- PSNR: Peak Signal-to-Noise Ratio (reference-based)
- SSIM: Structural Similarity Index (reference-based)
"""

import numpy as np
import math
from skimage import color
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from scipy import ndimage


def uciqe(img):
    """Underwater Color Image Quality Evaluation"""
    if img.max() > 1.0:
        img = img.astype(np.float32) / 255.0
    
    lab = color.rgb2lab(img)
    c1, c2, c3 = 0.4680, 0.2745, 0.2576
    
    l, a, b = lab[:, :, 0], lab[:, :, 1], lab[:, :, 2]
    chroma = np.sqrt(a**2 + b**2)
    
    uc = np.mean(chroma) # average chroma
    sc = np.sqrt(np.mean((chroma - uc)**2)) # standard deviation of chroma
    
    top = int(np.round(0.01 * l.shape[0] * l.shape[1]))
    sl = np.sort(l, axis=None)
    conl = np.mean(sl[::-1][:top]) - np.mean(sl[:top])
    
    chroma_flat, l_flat = chroma.flatten(), l.flatten()
    satur = [chroma_flat[i] / l_flat[i] if chroma_flat[i] != 0 and l_flat[i] != 0 else 0 
             for i in range(len(l_flat))]   
    us = np.mean(satur) # Average saturation
    
    return c1 * sc + c2 * conl + c3 * us


def _mu_a(x, alpha_L=0.1, alpha_R=0.1):
    """Asymmetric alpha-trimmed mean (robust to outliers)"""
    x = sorted(x)
    K = len(x)
    T_a_L = math.ceil(alpha_L * K)
    T_a_R = math.floor(alpha_R * K)
    weight = 1.0 / (K - T_a_L - T_a_R)
    s = int(T_a_L + 1)
    e = int(K - T_a_R)
    return weight * sum(x[s:e])


def _s_a(x, mu):
    """Variance calculation for trimmed mean"""
    return sum((pixel - mu) ** 2 for pixel in x) / len(x)


def _uicm(img):
    """Underwater Image Colorfulness Measure (alpha-trimmed)"""
    R = img[:, :, 0].flatten()
    G = img[:, :, 1].flatten()
    B = img[:, :, 2].flatten()
    RG = R - G
    YB = ((R + G) / 2) - B
    
    mu_a_RG = _mu_a(RG)
    mu_a_YB = _mu_a(YB)
    s_a_RG = _s_a(RG, mu_a_RG)
    s_a_YB = _s_a(YB, mu_a_YB)
    
    l = math.sqrt(mu_a_RG**2 + mu_a_YB**2)
    r = math.sqrt(s_a_RG + s_a_YB)
    
    return -0.0268 * l + 0.1586 * r


def _sobel(x):
    """Sobel edge detection with normalization"""
    dx = ndimage.sobel(x, 0)
    dy = ndimage.sobel(x, 1)
    mag = np.hypot(dx, dy)
    mag *= 255.0 / np.max(mag) if np.max(mag) > 0 else 1.0
    return mag


def _eme(x, window_size):
    """Enhancement Measure Estimation"""
    k1 = int(x.shape[1] / window_size)
    k2 = int(x.shape[0] / window_size)
    w = 2.0 / (k1 * k2)
    
    x = x[:window_size * k2, :window_size * k1]
    
    val = 0
    for l in range(k1):
        for k in range(k2):
            block = x[k*window_size:(k+1)*window_size, l*window_size:(l+1)*window_size]
            max_ = np.max(block)
            min_ = np.min(block)
            if min_ > 0.0 and max_ > 0.0:
                val += math.log(max_ / min_)
    
    return w * val


def _uism(img):
    """Underwater Image Sharpness Measure (per-channel with edge multiplication)"""
    R = img[:, :, 0]
    G = img[:, :, 1]
    B = img[:, :, 2]
    
    # Apply Sobel to each channel
    Rs = _sobel(R)
    Gs = _sobel(G)
    Bs = _sobel(B)
    
    # Multiply edges by original channel (edge-weighted)
    R_edge_map = np.multiply(Rs, R)
    G_edge_map = np.multiply(Gs, G)
    B_edge_map = np.multiply(Bs, B)
    
    # EME for each channel
    r_eme = _eme(R_edge_map, 10)
    g_eme = _eme(G_edge_map, 10)
    b_eme = _eme(B_edge_map, 10)
    
    # Luminance coefficients
    lambda_r = 0.299
    lambda_g = 0.587
    lambda_b = 0.114
    
    return lambda_r * r_eme + lambda_g * g_eme + lambda_b * b_eme


def _uiconm(img, window_size=10):
    """Underwater Image Contrast Measure (logarithmic PLIP)"""
    k1 = int(img.shape[1] / window_size)
    k2 = int(img.shape[0] / window_size)
    w = -1.0 / (k1 * k2)
    
    img = img[:window_size * k2, :window_size * k1, :]
    
    alpha = 1
    val = 0
    for l in range(k1):
        for k in range(k2):
            block = img[k*window_size:(k+1)*window_size, l*window_size:(l+1)*window_size, :]
            max_ = np.max(block)
            min_ = np.min(block)
            top = max_ - min_
            bot = max_ + min_
            
            if not math.isnan(top) and not math.isnan(bot) and bot != 0.0 and top != 0.0:
                val += alpha * math.pow(top / bot, alpha) * math.log(top / bot)
    
    return w * val


def uiqm(img):
    """Underwater Image Quality Measure (IEEE paper implementation)"""
    img = img.astype(np.float32)
    if img.max() > 1.0:
        img = img / 255.0
    
    # Scale to [0, 255] range for UISM calculation
    img_scaled = img * 255.0 if img.max() <= 1.0 else img
    
    c1, c2, c3 = 0.0282, 0.2953, 3.5753
    
    uicm = _uicm(img)
    uism = _uism(img_scaled)
    uiconm = _uiconm(img, 10)
    
    return c1 * uicm + c2 * uism + c3 * uiconm


def psnr(img1, img2, data_range=None):
    """Peak Signal-to-Noise Ratio"""
    if img1.shape != img2.shape:
        raise ValueError(f"Images must have the same shape. Got {img1.shape} and {img2.shape}")
    
    if data_range is None:
        data_range = 1.0 if img1.max() <= 1.0 and img2.max() <= 1.0 else 255.0
    
    return peak_signal_noise_ratio(img1, img2, data_range=data_range)


def ssim(img1, img2, data_range=None, multichannel=None, channel_axis=None):
    """Structural Similarity Index"""
    if img1.shape != img2.shape:
        raise ValueError(f"Images must have the same shape. Got {img1.shape} and {img2.shape}")
    
    if data_range is None:
        data_range = 1.0 if img1.max() <= 1.0 and img2.max() <= 1.0 else 255.0
    
    is_multichannel = len(img1.shape) == 3 and img1.shape[2] in [3, 4]
    
    try:
        if is_multichannel:
            return structural_similarity(img1, img2, data_range=data_range, channel_axis=-1)
        else:
            return structural_similarity(img1, img2, data_range=data_range)
    except TypeError:
        return structural_similarity(img1, img2, data_range=data_range, multichannel=is_multichannel)


def calculate_metrics(img, reference=None):
    """Calculate image quality metrics"""
    results = {'UIQM': uiqm(img), 'UCIQE': uciqe(img)}
    if reference is not None:
        results['PSNR'] = psnr(reference, img)
        results['SSIM'] = ssim(reference, img)
    return results


if __name__ == "__main__":
    from skimage import data
    
    print("=" * 60)
    print("Image Quality Metrics Demo")
    print("=" * 60)
    
    img = data.astronaut()
    
    print("\n1. Non-reference metrics (no ground truth needed):")
    print("-" * 60)
    metrics = calculate_metrics(img)
    print(f"UIQM:  {metrics['UIQM']:.4f}  (Higher is better)")
    print(f"UCIQE: {metrics['UCIQE']:.4f} (Higher is better)")
    
    print("\n2. With reference image (all metrics):")
    print("-" * 60)
    reference = img.copy()
    noise = np.random.normal(0, 10, img.shape)
    test_img = np.clip(img.astype(float) + noise, 0, 255).astype(np.uint8)
    
    all_metrics = calculate_metrics(test_img, reference=reference)
    print(f"UIQM:  {all_metrics['UIQM']:.4f}  (Higher is better)")
    print(f"UCIQE: {all_metrics['UCIQE']:.4f} (Higher is better)")
    print(f"PSNR:  {all_metrics['PSNR']:.2f} dB (Higher is better, typically 20-50)")
    print(f"SSIM:  {all_metrics['SSIM']:.4f}  (Higher is better, range [-1, 1])")
    
    print("\n3. Individual metric calculations:")
    print("-" * 60)
    print(f"PSNR only: {psnr(reference, test_img):.2f} dB")
    print(f"SSIM only: {ssim(reference, test_img):.4f}")
    
    print("\n" + "=" * 60)
    print("Typical Value Ranges:")
    print("=" * 60)
    print("UIQM:  Typically 0-5 (higher = better quality)")
    print("UCIQE: Typically 0-1 (higher = better quality)")
    print("PSNR:  Typically 20-50 dB (higher = less noise)")
    print("       < 20 dB: Poor quality")
    print("       20-30 dB: Fair quality")
    print("       30-40 dB: Good quality")
    print("       > 40 dB: Excellent quality")
    print("SSIM:  Range [-1, 1] (1 = identical images)")
    print("       > 0.9: Excellent similarity")
    print("       0.7-0.9: Good similarity")
    print("       < 0.7: Poor similarity")
    print("=" * 60)
