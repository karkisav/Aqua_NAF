"""
# > Script for measuring quantitative performances in terms of
#    - Structural Similarity Metric (SSIM) 
#    - Peak Signal to Noise Ratio (PSNR)
# > Maintainer: https://github.com/xahidbuffon
"""
## python libs
import argparse
import numpy as np
from PIL import Image
from glob import glob
from tqdm import tqdm
from os.path import join
from ntpath import basename
## local libs
from imqual_utils import getSSIM, getPSNR


## compares avg ssim and psnr 
def SSIMs_PSNRs(gtr_dir, gen_dir, im_res=(256, 256), gtr_suffix="_inf", gen_suffix="_sr"):
    """
        - gtr_dir contain ground-truths (e.g., 100_inf.png)
        - gen_dir contain generated images (e.g., 100_sr.png)
        - gtr_suffix: filename suffix for ground-truth images (e.g., '_inf')
        - gen_suffix: filename suffix for generated images (e.g., '_sr')
    """
    gtr_paths = sorted(glob(join(gtr_dir, f"*{gtr_suffix}.*")))
    gen_paths = sorted(glob(join(gen_dir, f"*{gen_suffix}.*")))

    # Build dictionaries keyed by the common prefix (part before the suffix)
    gtr_dict = {}
    for p in gtr_paths:
        fname = basename(p).split('.')[0]  # e.g., '100_inf'
        prefix = fname.replace(gtr_suffix, '')  # e.g., '100'
        gtr_dict[prefix] = p

    gen_dict = {}
    for p in gen_paths:
        fname = basename(p).split('.')[0]  # e.g., '100_sr'
        prefix = fname.replace(gen_suffix, '')  # e.g., '100'
        gen_dict[prefix] = p

    common_keys = sorted(set(gtr_dict.keys()) & set(gen_dict.keys()))
    ssims, psnrs = [], []
    for key in tqdm(common_keys, desc="Computing SSIM & PSNR"):
        r_im = Image.open(gtr_dict[key]).resize(im_res)
        g_im = Image.open(gen_dict[key]).resize(im_res)
        # get ssim on RGB channels
        ssim = getSSIM(np.array(r_im), np.array(g_im))
        ssims.append(ssim)
        # get psnr on L channel (SOTA norm)
        r_im = r_im.convert("L"); g_im = g_im.convert("L")
        psnr = getPSNR(np.array(r_im), np.array(g_im))
        psnrs.append(psnr)
    return np.array(ssims), np.array(psnrs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Measure PSNR and SSIM")
    parser.add_argument("--gtr_dir", type=str, default="/home/iit-dharwad/Underwater/research_model/data_diff/inf/", help="Ground truth directory")
    parser.add_argument("--gen_dir", type=str, default="/home/iit-dharwad/Underwater/research_model/data_diff/hr/", help="Generated images directory")
    parser.add_argument("--gtr_suffix", type=str, default="_inf", help="Filename suffix for ground-truth images (e.g., '_inf')")
    parser.add_argument("--gen_suffix", type=str, default="_hr", help="Filename suffix for generated images (e.g., '_sr')")
    args = parser.parse_args()

    ### compute SSIM and PSNR
    SSIM_measures, PSNR_measures = SSIMs_PSNRs(args.gtr_dir, args.gen_dir, gtr_suffix=args.gtr_suffix, gen_suffix=args.gen_suffix)
    print("SSIM on {0} samples".format(len(SSIM_measures)))
    print("Mean: {0} std: {1}".format(np.mean(SSIM_measures), np.std(SSIM_measures)))

    print("PSNR on {0} samples".format(len(PSNR_measures)))
    print("Mean: {0} std: {1}".format(np.mean(PSNR_measures), np.std(PSNR_measures)))