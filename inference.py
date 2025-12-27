import argparse
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms
from tqdm.auto import tqdm
import time
from scripts.Embedding import Embedding
from scripts.bald_proxy import BaldProxy
from scripts.ref_proxy import RefProxy
from scripts.feature_blending import hairstyle_feature_blending
from utils.image_utils import process_display_input
from utils.model_utils import load_base_models
from utils.options import Options


def tensor_to_pil(tensor_img):
    """Convert a tensor image to PIL Image."""
    if tensor_img.dim() == 4:
        tensor_img = tensor_img[0]
    # Denormalize from [-1, 1] to [0, 1]
    tensor_img = (tensor_img + 1) / 2
    tensor_img = tensor_img.clamp(0, 1)
    # Convert to numpy
    img_np = tensor_img.permute(1, 2, 0).cpu().numpy()
    img_np = (img_np * 255).astype(np.uint8)
    return Image.fromarray(img_np)


def main(args):
    """Main function for batch hair transfer using HairCLIPv2."""
    
    # Parse options with defaults
    opts = Options().parse(jupyter=True)
    
    # Override paths if needed
    data_dir = Path(args.data_dir)
    
    # Load pairs from CSV file
    pairs_csv_path = data_dir / 'pairs.csv'
    if not pairs_csv_path.exists():
        raise FileNotFoundError(f"pairs.csv not found in {data_dir}")
    
    df = pd.read_csv(pairs_csv_path)
    
    # Validate required columns
    if 'source_id' not in df.columns or 'target_id' not in df.columns:
        raise ValueError("pairs.csv must contain 'source_id' and 'target_id' columns")
    
    # Shuffle the pairs for consistent ordering with other methods
    df = df.sample(frac=1, random_state=int(time.time())).reset_index(drop=True)
    
    # Setup paths
    image_dir = data_dir / 'aligned_image'
    if not image_dir.exists():
        image_dir = data_dir / 'image'
        if not image_dir.exists():
            raise FileNotFoundError(f"Neither 'aligned_image' nor 'image' folder found in {data_dir}")
    
    # Create cache directories for latents
    cache_dir = data_dir / 'baselines' / 'hairclipv2' / '_cache'
    src_latent_cache = cache_dir / 'src_latents'
    ref_latent_cache = cache_dir / 'ref_latents'
    os.makedirs(src_latent_cache, exist_ok=True)
    os.makedirs(ref_latent_cache, exist_ok=True)
    
    # Update opts paths to use our cache directories
    opts.src_latent_dir = str(src_latent_cache)
    opts.ref_latent_dir = str(ref_latent_cache)
    opts.src_img_dir = str(image_dir)
    opts.ref_img_dir = str(image_dir)
    
    # Image transform
    image_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    ])
    
    print("Loading base models...")
    g_ema, mean_latent_code, seg = load_base_models(opts)
    
    print("Initializing embedding module...")
    ii2s = Embedding(opts, g_ema, mean_latent_code[0, 0])
    
    print("Initializing proxies...")
    bald_proxy = BaldProxy(g_ema, opts.bald_path)
    ref_proxy = RefProxy(opts, g_ema, seg, ii2s)
    
    print("Starting batch processing...")
    
    # Process each pair
    for _, row in tqdm(df.iterrows(), total=len(df), desc="Processing pairs"):
        source_id = str(row['source_id'])
        target_id = str(row['target_id'])
        
        # Construct image paths
        # source_id = face (identity to keep)
        # target_id = hair reference (hair style to transfer)
        source_path = None
        target_path = None
        
        for ext in ['.png', '.jpeg', '.jpg', '.webp']:
            if source_path is None:
                candidate = image_dir / f'{source_id}{ext}'
                if candidate.exists():
                    source_path = candidate
            
            if target_path is None:
                candidate = image_dir / f'{target_id}{ext}'
                if candidate.exists():
                    target_path = candidate
            
            if source_path and target_path:
                break
        
        # Set to default if not found (will be caught by exists check below)
        if source_path is None:
            source_path = image_dir / f'{source_id}.jpg'
        if target_path is None:
            target_path = image_dir / f'{target_id}.jpg'
            
        
        # Check if images exist
        if not source_path.exists():
            print(f"Warning: Source image not found: {source_path}")
            continue
        if not target_path.exists():
            print(f"Warning: Target image not found: {target_path}")
            continue
        
        # Output directory: {data_dir}/baselines/hairclipv2/{target_id}_to_{source_id}/
        sample_id = f'{target_id}_to_{source_id}'
        output_dir = data_dir / 'baselines' / 'hairclipv2' / sample_id
        
        # Output paths
        transferred_path = output_dir / 'transferred.png'
        bald_path = output_dir / 'source_bald.png'
        
        # Skip if already processed
        if transferred_path.exists() and bald_path.exists():
            continue
        
        os.makedirs(output_dir, exist_ok=True)
        
        try:
            # ============================================
            # Step 1: Load and invert source image
            # ============================================
            src_latent_path = src_latent_cache / f'{source_id}.npz'
            
            if not src_latent_path.exists():
                print(f"  Inverting source image: {source_id}")
                inverted_latent_w_plus, inverted_latent_F = ii2s.invert_image_in_FS(
                    image_path=str(source_path)
                )
                np.savez(
                    src_latent_path,
                    latent_in=inverted_latent_w_plus.detach().cpu().numpy(),
                    latent_F=inverted_latent_F.detach().cpu().numpy()
                )
            
            # Load source latents
            src_data = np.load(src_latent_path)
            src_latent = torch.from_numpy(src_data['latent_in']).cuda()
            src_feature = torch.from_numpy(src_data['latent_F']).cuda()
            
            # Load source image as tensor
            src_image = image_transform(
                Image.open(source_path).convert('RGB')
            ).unsqueeze(0).cuda()
            
            # Get input mask from segmentation
            input_mask = torch.argmax(seg(src_image)[1], dim=1).long().clone().detach()
            
            # ============================================
            # Step 2: Generate bald version of source
            # ============================================
            latent_bald, visual_bald_list = bald_proxy(src_latent)
            
            # Save bald image
            bald_img = visual_bald_list[1]  # Second image is the bald version
            if isinstance(bald_img, torch.Tensor):
                bald_img = tensor_to_pil(bald_img)
            elif isinstance(bald_img, np.ndarray):
                bald_img = Image.fromarray(bald_img)
            bald_img.save(bald_path)
            
            # ============================================
            # Step 3: Get hair style from reference image
            # ============================================
            # ref_proxy expects the filename relative to ref_img_dir
            ref_filename = f'{target_id}.png'
            
            latent_global, visual_global_list = ref_proxy(
                ref_filename, 
                src_image, 
                painted_mask=None
            )
            
            # ============================================
            # Step 4: Blend features for final transfer
            # ============================================
            src_feature_blended, edited_hairstyle_img = hairstyle_feature_blending(
                g_ema, 
                seg, 
                src_latent, 
                src_feature, 
                input_mask,
                latent_bald=latent_bald,
                latent_global=latent_global,
                latent_local=None,
                local_blending_mask=None
            )
            
            # Save transferred image
            transferred_img = tensor_to_pil(edited_hairstyle_img)
            transferred_img.save(transferred_path)
            
            print(f"  Saved: {sample_id}")
            
        except Exception as e:
            print(f"Error processing {sample_id}: {e}")
            import traceback

            traceback.print_exc()
            continue
    
    print("Processing complete!")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HairCLIPv2 batch inference')
    
    # Data directory argument
    parser.add_argument('--data_dir', type=str, default="/workspace/celeba_subset",
                        help='Directory containing pairs.csv and image/ folder')
    
    args = parser.parse_args()
    main(args)
