#!/usr/bin/env python3
"""
Image Organizer Script

Reorganizes images with suffixes (_inf, _hr, _sr) into category-based subfolders.

Usage:
    python organize.py <input_folder1> [input_folder2 ...] -o <output_folder>
"""

import shutil
import argparse
from pathlib import Path

# Default paths
# DEFAULT_INPUTS = [
#     '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_260101_034336/results',
#     '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_155559/results',
#     '/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_251230_154814/results'
# ]
DEFAULT_INPUTS = ["/home/iit-dharwad/Underwater/Diffusion/CLIP-UIE/experiments/CLIP_UIE_32_256_260302_163819/results"]
DEFAULT_OUTPUT = '/home/iit-dharwad/Underwater/research_model/data_diff'
CATEGORIES = ['inf', 'hr', 'sr']


def organize_images(input_folders, output_folder):
    """Organize images from input folders into categorized subfolders."""
    output_path = Path(output_folder)
    
    # Create output directories
    for category in CATEGORIES:
        (output_path / category).mkdir(parents=True, exist_ok=True)
    
    # Collect file groups (files with same base name across categories)
    file_groups = {}
    
    for input_folder in input_folders:
        input_path = Path(input_folder)
        
        if not input_path.is_dir():
            print(f"Warning: Skipping invalid path: {input_folder}")
            continue
        
        print(f"Scanning: {input_folder}")
        
        # Use parent folder name for uniqueness (e.g., experiment folder name)
        folder_id = input_path.parent.name if input_path.name == "results" else input_path.name
        
        for file_path in input_path.iterdir():
            if not file_path.is_file():
                continue
            
            filename = file_path.name
            
            for category in CATEGORIES:
                suffix = f"_{category}"
                name_part, ext = (filename.rsplit('.', 1) + [''])[:2]
                ext = f".{ext}" if ext else ""
                
                if name_part.endswith(suffix):
                    base_name = name_part[:-len(suffix)]
                    group_key = f"{folder_id}_{base_name}"
                    
                    if group_key not in file_groups:
                        file_groups[group_key] = {}
                    file_groups[group_key][category] = (file_path, ext)
                    break
    
    # Check for incomplete groups
    sorted_groups = sorted(file_groups.keys())
    incomplete = [(k, list(file_groups[k].keys())) for k in sorted_groups if len(file_groups[k]) != 3]
    
    if incomplete:
        print(f"\nWARNING: {len(incomplete)} incomplete groups found")
        for gk, cats in incomplete[:5]:
            print(f"  {gk}: {cats}")
        if len(incomplete) > 5:
            print(f"  ... and {len(incomplete) - 5} more")
    
    # Copy files with sequential numbering
    total_copied = {cat: 0 for cat in CATEGORIES}
    
    print(f"\nCopying {len(sorted_groups)} file groups...")
    
    for idx, group_key in enumerate(sorted_groups, start=1):
        group = file_groups[group_key]
        seq_num = f"{idx:04d}"
        
        for category in CATEGORIES:
            if category in group:
                file_path, ext = group[category]
                dest_path = output_path / category / f"{seq_num}_{category}{ext}"
                
                try:
                    shutil.copy2(file_path, dest_path)
                    total_copied[category] += 1
                except Exception as e:
                    print(f"Error copying {file_path.name}: {e}")
    
    # Summary
    print(f"\n{'='*40}")
    print("Summary:")
    for category in CATEGORIES:
        print(f"  {category}: {total_copied[category]} files")
    print(f"  Total: {sum(total_copied.values())} files")
    print(f"Output: {output_path.absolute()}")


def main():
    parser = argparse.ArgumentParser(description='Organize images by suffix into subfolders.')
    parser.add_argument('input_folders', nargs='*', default=DEFAULT_INPUTS,
                        help='Input folders containing images')
    parser.add_argument('-o', '--output', default=DEFAULT_OUTPUT,
                        help='Output folder path')
    
    args = parser.parse_args()
    organize_images(args.input_folders, args.output)


if __name__ == '__main__':
    main()