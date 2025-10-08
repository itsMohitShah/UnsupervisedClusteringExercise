"""Cluster extracted features with KMeans and group images into cluster folders.

Usage:
  python cluster_and_group.py --features features.npz --input_dir output_shapes --out_dir clustered_images --min_k 2 --max_k 10

Behavior:
- Loads features from the given .npz (expects 'features' and optionally 'filenames').
- Optionally standardizes features.
- Tries K in range [min_k, max_k] and picks the K with highest mean silhouette score.
- Runs KMeans with that K and writes cluster assignments to a compressed .npz.
- Copies images from input_dir into subfolders under out_dir (cluster_{label}).

Notes:
- Silhouette requires at least 2 clusters and >1 sample per cluster; for small datasets or pathological ones consider adjusting min/max K.
- The script copies files (does not delete originals).
"""

import argparse
from pathlib import Path
import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import shutil
import sys


def load_features(npz_path):
    data = np.load(npz_path, allow_pickle=True)
    if 'features' in data:
        feats = data['features']
    elif 'arr_0' in data:
        feats = data['arr_0']
    else:
        raise KeyError('No features array found in the npz file')
    filenames = data.get('filenames', None)
    return feats, filenames


def find_best_k(features, min_k=2, max_k=10, random_state=0, sample_size=None):
    n = features.shape[0]
    if sample_size is not None and sample_size < n:
        idx = np.random.RandomState(random_state).choice(n, sample_size, replace=False)
        feats_sample = features[idx]
    else:
        feats_sample = features

    best_k = None
    best_score = -1.0
    scores = {}

    inertias = {}
    silhouettes = {}
    for k in range(min_k, min(max_k, feats_sample.shape[0]-1) + 1):
        if k < 2:
            continue
        try:
            km = KMeans(n_clusters=k, random_state=random_state, n_init='auto')
            labels = km.fit_predict(feats_sample)
            # silhouette requires at least 2 clusters and each cluster has >=1 sample
            if len(set(labels)) < 2:
                scores[k] = -1.0
                inertias[k] = float(km.inertia_)
                silhouettes[k] = -1.0
                continue
            score = silhouette_score(feats_sample, labels)
            scores[k] = float(score)
            inertias[k] = float(km.inertia_)
            silhouettes[k] = float(score)
            if score > best_score:
                best_score = score
                best_k = k
        except Exception as e:
            scores[k] = None
    return best_k, best_score, scores, inertias, silhouettes


def cluster_and_group(features_npz, input_dir, out_dir, min_k=2, max_k=10, standardize=False, random_state=0, copy_files=True, sample_size=None, embeddings_2d=None):
    feats, filenames = load_features(features_npz)
    if standardize:
        scaler = StandardScaler()
        feats = scaler.fit_transform(feats)

    n = feats.shape[0]
    if filenames is None:
        filenames = [f'{i}.png' for i in range(n)]

    if n == 0:
        raise SystemExit('No features to cluster')

    if min_k < 2:
        min_k = 2

    # Find best K
    best_k, best_score, all_scores, inertias, silhouettes = find_best_k(feats, min_k=min_k, max_k=max_k, random_state=random_state, sample_size=sample_size)
    if best_k is None:
        print('Could not determine best K; falling back to min_k')
        best_k = min_k

    print(f'Best K selected: {best_k} with silhouette score {best_score}')

    # Fit final KMeans on all data
    km = KMeans(n_clusters=best_k, random_state=random_state, n_init='auto')
    labels = km.fit_predict(feats)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    # Save assignments
    assign_path = out_path / 'cluster_assignments.npz'
    np.savez_compressed(assign_path, filenames=np.array(filenames), labels=labels, n_clusters=best_k)
    print(f'Saved cluster assignments to {assign_path}')

    # Group images
    input_path = Path(input_dir)
    for i, fname in enumerate(filenames):
        label = int(labels[i])
        cluster_dir = out_path / f'cluster_{label:03d}'
        cluster_dir.mkdir(parents=True, exist_ok=True)
        src = input_path / fname
        dst = cluster_dir / fname
        if src.exists():
            if copy_files:
                shutil.copy2(src, dst)
            else:
                shutil.move(src, dst)
        else:
            # warn but continue
            print(f'Warning: source file not found: {src}', file=sys.stderr)

    print(f'Copied/moved files into {out_path}')
    # --- plotting ---
    # 1) elbow plot: inertia vs K with silhouette annotation at chosen K
    try:
        ks = sorted(inertias.keys())
        inertia_vals = [inertias[k] for k in ks]
        sil_vals = [silhouettes.get(k, None) for k in ks]
        plt.figure(figsize=(6,4))
        plt.plot(ks, inertia_vals, '-o', label='inertia')
        # annotate silhouette at best_k
        if best_k in silhouettes:
            plt.scatter([best_k], [inertias[best_k]], color='red', zorder=10)
            plt.annotate(f"sil={silhouettes[best_k]:.3f}", (best_k, inertias[best_k]), textcoords='offset points', xytext=(0,10), ha='center')
        plt.xlabel('K')
        plt.ylabel('Inertia')
        plt.title('Elbow plot')
        plt.grid(True)
        elbow_png = out_path / 'elbow.png'
        plt.savefig(elbow_png, dpi=150)
        plt.close()
        print(f'Saved elbow plot to {elbow_png}')
    except Exception as e:
        print(f'Could not create elbow plot: {e}')

    # 2) 2D colored scatter: use provided embeddings_2d or fallback to PCA(2)
    try:
        if embeddings_2d is not None and Path(embeddings_2d).exists():
            data = np.load(embeddings_2d, allow_pickle=True)
            emb = data.get('embeddings')
            if emb is None:
                raise ValueError('Provided embeddings file does not contain "embeddings"')
        else:
            # compute PCA-2D projection
            pca = PCA(n_components=2)
            emb = pca.fit_transform(feats)

        plt.figure(figsize=(6,6))
        num_clusters = int(best_k)
        cmap = plt.get_cmap('tab20')
        for lbl in range(num_clusters):
            mask = labels == lbl
            plt.scatter(emb[mask,0], emb[mask,1], s=6, color=cmap(lbl % 20), label=f'c{lbl}', alpha=0.8)
        plt.axis('off')
        plt.legend(markerscale=3, bbox_to_anchor=(1.05, 1), loc='upper left')
        scatter_png = out_path / 'clusters_scatter.png'
        plt.tight_layout()
        plt.savefig(scatter_png, dpi=150)
        plt.close()
        print(f'Saved cluster scatter plot to {scatter_png}')
    except Exception as e:
        print(f'Could not create cluster scatter plot: {e}')

    return assign_path, all_scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='KMeans clustering and grouping for feature vectors')
    parser.add_argument('--features', type=str, default='features.npz', help='Path to features .npz')
    parser.add_argument('--input_dir', type=str, default='output_shapes', help='Directory containing images referenced in features file')
    parser.add_argument('--out_dir', type=str, default='clustered_images', help='Output directory to write cluster subfolders')
    parser.add_argument('--min_k', type=int, default=2)
    parser.add_argument('--max_k', type=int, default=10)
    parser.add_argument('--standardize', action='store_true', help='Standardize features before clustering')
    parser.add_argument('--random_state', type=int, default=0)
    parser.add_argument('--copy', dest='copy', default=True, action='store_true', help='Copy files instead of moving')
    parser.add_argument('--move', dest='copy', action='store_false', help='Move files into clusters instead of copying')
    parser.add_argument('--sample_size', type=int, default=None, help='Subsample for silhouette search to speed up')
    args = parser.parse_args()

    cluster_and_group(args.features, args.input_dir, args.out_dir, min_k=args.min_k, max_k=args.max_k, standardize=args.standardize, random_state=args.random_state, copy_files=args.copy, sample_size=args.sample_size)
