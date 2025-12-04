import cv2
import os
import numpy as np
from tqdm import tqdm

# TODO: make a function that converts an image to grascale

def convert_to_black_and_white(image_path, output_path):
    # Load the image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError("Image not found or unable to load.")  
    gray_image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    cv2.imwrite(output_path, gray_image)
    return gray_image

# TODO: make a function that processes all images in a folder and saves them to another folder
def process_folder(input_folder, output_folder):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
    
    # First, collect all image files
    image_files = []
    for root, dirs, files in os.walk(input_folder):
        for file in files:
            if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tiff')):
                image_files.append((root, file))
    
    # Process with progress bar
    for root, file in tqdm(image_files, desc="Processing images", unit="image"):
        input_path = os.path.join(root, file)
        relative_path = os.path.relpath(root, input_folder)
        output_subfolder = os.path.join(output_folder, relative_path)
        
        if not os.path.exists(output_subfolder):
            os.makedirs(output_subfolder)
        
        output_path = os.path.join(output_subfolder, file)
        convert_to_black_and_white(input_path, output_path)

process_folder('EUVP_depth', 'EUVP_bw')