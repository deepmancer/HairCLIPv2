#!/usr/bin/env python
"""
balder.py - Generate bald versions of face images using HairCLIPv2's BaldProxy.

Usage:
    python balder.py <input_images_dir> <output_dir>

For each image file in input_images_dir, generates a bald version and saves it
to output_dir with the same filename but .png extension.
"""

import os
import sys
import argparse
import glob

import torch
import numpy as np
from PIL import Image
from torchvision import transforms

from scripts.Embedding import Embedding
from scripts.bald_proxy import BaldProxy
from utils.model_utils import load_base_models
from utils.options import Options
from utils.image_utils import process_display_input


def get_image_files(directory):
    """Get all image files from a directory."""
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.webp', '*.JPG', '*.JPEG', '*.PNG']
    image_files = []
    for ext in image_extensions:
        image_files.extend(glob.glob(os.path.join(directory, ext)))
    return sorted(image_files)


def process_image(image_path, opts, g_ema, mean_latent_code, seg, ii2s, bald_proxy, image_transform):
    """
    Process a single image to generate its bald version.
    
    Args:
        image_path: Path to the input image
        opts: Options object
        g_ema: StyleGAN generator
        mean_latent_code: Mean latent code
        seg: Segmentation model
        ii2s: Embedding model
        bald_proxy: BaldProxy model
        image_transform: Image transformation pipeline
    
    Returns:
        numpy array of the bald image (RGB, uint8)
    """
    # Get the base name without extension for latent caching
    src_name = os.path.splitext(os.path.basename(image_path))[0]
    
    # Create latent cache directory if needed
    latent_cache_dir = os.path.join(os.path.dirname(image_path), 'latent_cache')
    os.makedirs(latent_cache_dir, exist_ok=True)
    latent_path = os.path.join(latent_cache_dir, f'{src_name}.npz')
    
    # Invert image to latent space if not already cached
    if not os.path.isfile(latent_path):
        print(f"  Inverting image to latent space...")
        inverted_latent_w_plus, inverted_latent_F = ii2s.invert_image_in_FS(image_path=image_path)
        np.savez(latent_path,
                 latent_in=inverted_latent_w_plus.detach().cpu().numpy(),
                 latent_F=inverted_latent_F.detach().cpu().numpy())
    
    # Load latent codes
    latent_data = np.load(latent_path)
    src_latent = torch.from_numpy(latent_data['latent_in']).cuda()
    
    # Apply bald proxy
    with torch.no_grad():
        latent_bald, visual_bald_list = bald_proxy(src_latent)
    
    # visual_bald_list[1] contains the bald image
    bald_image = visual_bald_list[1]
    
    # Ensure it's a numpy array in the correct format
    if isinstance(bald_image, torch.Tensor):
        bald_image = process_display_input(bald_image)
    
    return bald_image


def main():
    parser = argparse.ArgumentParser(description='Generate bald versions of face images')
    parser.add_argument('--input_images_dir', type=str, help='Directory containing input images', default="/workspace/outputs/aligned_image")
    parser.add_argument('--output_dir', type=str, help='Directory to save bald images', default="/workspace/baselines_outputs/bald/hairclipv2")
    parser.add_argument('--gpu', type=int, default=0, help='GPU device ID (default: 0)')
    args = parser.parse_args()
    
    # Set GPU
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    
    # Validate input directory
    if not os.path.isdir(args.input_images_dir):
        print(f"Error: Input directory '{args.input_images_dir}' does not exist.")
        sys.exit(1)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Get image files
    image_files = get_image_files(args.input_images_dir)
    if not image_files:
        print(f"No image files found in '{args.input_images_dir}'")
        sys.exit(1)
    
    print(f"Found {len(image_files)} image(s) to process.")
    
    # Initialize models
    print("Loading models...")
    opts = Options().parse(jupyter=False)
    
    image_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    g_ema, mean_latent_code, seg = load_base_models(opts)
    ii2s = Embedding(opts, g_ema, mean_latent_code[0, 0])
    bald_proxy = BaldProxy(g_ema, opts.bald_path)
    
    print("Models loaded successfully.\n")
    
    # Process each image
    for i, image_path in enumerate(image_files):
        filename = os.path.basename(image_path)
        name_without_ext = os.path.splitext(filename)[0]
        output_filename = f"{name_without_ext}.png"
        output_path = os.path.join(args.output_dir, output_filename)
        
        print(f"[{i+1}/{len(image_files)}] Processing: {filename}")
        
        try:
            bald_image = process_image(
                image_path, opts, g_ema, mean_latent_code, seg, ii2s, bald_proxy, image_transform
            )
            
            # Save the bald image
            Image.fromarray(bald_image).save(output_path)
            print(f"  Saved: {output_path}")
            
        except Exception as e:
            print(f"  Error processing {filename}: {e}")
            continue
    
    print(f"\nDone! Processed {len(image_files)} image(s).")


if __name__ == '__main__':
    main()
