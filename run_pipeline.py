"""Orchestrator script to run the entire pipeline end-to-end.

Steps:
 1) generate images (test_case_generator.py) into <output_root>/images
 2) extract features into <output_root>/artifacts/features.npz
 3) dimensionality reduction (PCA 2D) -> <output_root>/artifacts/reduced_pca.npz + plot
 4) clustering and grouping -> <output_root>/artifacts/cluster_assignments.npz + clustered_images/ with plots

Run:
    python run_pipeline.py --output_root ./output_run --num_images 1000

Note: this script runs the helper scripts via subprocess to avoid import-time GPU/torch downloads in the orchestrator.
"""

import argparse
from pathlib import Path
import subprocess
import sys
from datetime import datetime
import uuid

PY = sys.executable


def run_cmd(cmd, explanation=None):
    if explanation:
        print(explanation)
    print('>',' '.join(cmd))
    subprocess.check_call(cmd)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output_root', type=str, default='output_run')
    parser.add_argument('--num_images', type=int, default=1000)
    parser.add_argument('--num_colors', type=int, default=8)
    parser.add_argument('--image_size', type=int, default=224)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--device', type=str, default='auto')
    parser.add_argument('--num_workers', type=int, default=0)
    parser.add_argument('--amp', action='store_true')
    parser.add_argument('--min_k', type=int, default=2)
    parser.add_argument('--max_k', type=int, default=10)
    args = parser.parse_args()

    base = Path(args.output_root)
    # create a unique run folder under the base (timestamp + short uuid)
    run_id = datetime.now().strftime('%Y%m%d_%H%M%S')
    run_dir = base / run_id
    imgs_dir = run_dir / 'images'
    artifacts = run_dir / 'artifacts'
    clustered = run_dir / 'clustered_images'
    imgs_dir.mkdir(parents=True, exist_ok=True)
    artifacts.mkdir(parents=True, exist_ok=True)
    clustered.mkdir(parents=True, exist_ok=True)

    # 1) generate images
    run_cmd([PY, 'test_case_generator.py', '--num_images', str(args.num_images), '--num_colors', str(args.num_colors), '--output_dir', str(imgs_dir), '--image_size', str(args.image_size)], 'Generating synthetic images')

    # 2) extract features
    feat_file = artifacts / 'features.npz'
    run_cmd([PY, 'feature_extractor.py', '--input_dir', str(imgs_dir), '--output_file', str(feat_file), '--batch_size', str(args.batch_size), '--device', args.device, '--num_workers', str(args.num_workers)] + (['--amp'] if args.amp else []), 'Extracting features with ResNet-152')

    # 3) dimensionality reduction (PCA to 2D)
    reduced_file = artifacts / 'reduced_pca.npz'
    reduced_png = artifacts / 'reduced_pca.png'
    run_cmd([PY, 'dimensionality_reduction.py', '--input', str(feat_file), '--method', 'pca', '--n_components', '2', '--output', str(reduced_file), '--plot', str(reduced_png)], 'Running PCA -> 2D and plotting')

    # 4) clustering and grouping (uses features and images)
    run_cmd([PY, 'cluster_and_group.py', '--features', str(feat_file), '--input_dir', str(imgs_dir), '--out_dir', str(clustered), '--min_k', str(args.min_k), '--max_k', str(args.max_k)], 'Clustering features and grouping images')

    print('\nPipeline finished.\n')
    print('Run folder:', run_dir)
    print('Artifacts in:', artifacts)
    print('Clustered output in:', clustered)

if __name__ == '__main__':
    main()
