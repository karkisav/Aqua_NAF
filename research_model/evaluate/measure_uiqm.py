"""
# > Script for measuring quantitative performances in terms of
#    - Structural Similarity Metric (SSIM) 
#    - Peak Signal to Noise Ratio (PSNR)
# > Maintainer: https://github.com/xahidbuffon
"""
## python libs
import numpy as np
from PIL import Image, ImageOps
from glob import glob
from tqdm import tqdm
from os.path import join
from ntpath import basename

## local libs
from uqim_utils import getUIQM

# TODO: Add tqdm for progress bar
def measure_UIQMs(dir_name, im_res=(256, 256)):
    paths = sorted(glob(join(dir_name, "*.*")))
    uqims = []
    for img_path in tqdm(paths, desc="Calculating UIQMs"):
        im = Image.open(img_path).resize(im_res)
        uiqm = getUIQM(np.array(im))
        uqims.append(uiqm)
    return np.array(uqims)

if __name__ == "__main__":
    """
    Get datasets from
    - http://irvlab.cs.umn.edu/resources/euvp-dataset
    - http://irvlab.cs.umn.edu/resources/ufo-120-dataset
    """
    # inp_dir = "/home/iit-dharwad/Underwater/DATASETS/EUVP/test_samples/Inp/"
    # inp_dir = "/home/iit-dharwad/Underwater/DATASETS/UFO-120/TEST/lrd/"
    inp_dir = "/home/iit-dharwad/Underwater/research_model/data_diff/sr/"
    # inp_dir = "/home/iit-dharwad/Underwater/research_model/enhanced/"
    ## UIQMs of the distorted input images 
    inp_uqims = measure_UIQMs(inp_dir)
    print ("Input UIQMs >> Mean: {0} std: {1}".format(np.mean(inp_uqims), np.std(inp_uqims)))

    ## UIQMs of the enhanceded output images
    #gen_dir = "eval_data/euvp_test/funie-gan/" 
    # gen_dir = "eval_data/ufo_test/deep-sesr/" 
    # gen_uqims = measure_UIQMs(gen_dir)
    # print ("Enhanced UIQMs >> Mean: {0} std: {1}".format(np.mean(gen_uqims), np.std(gen_uqims)))