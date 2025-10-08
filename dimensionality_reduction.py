"""Dimensionality reduction utilities for extracted features.

Usage examples:
  # PCA to 50 dims and save
  python dimensionality_reduction.py --input features.npz --method pca --n_components 50 --output reduced.npz

  # UMAP to 2D and save scatter PNG
  python dimensionality_reduction.py --input features.npz --method umap --n_components 2 --output reduced_umap.npz --plot reduced_umap.png

Supported methods: pca (fast), tsne (sklearn), umap (if umap-learn installed)

Outputs a .npz containing:
  - filenames: array of filenames
  - embeddings: array (N, n_components)

Requires: scikit-learn; umap-learn optional for 'umap' method; matplotlib optional for plotting.
"""

import argparse
from pathlib import Path
import numpy as np

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

try:
    import umap as umap_lib
    _UMAP_AVAILABLE = True
except Exception:
    _UMAP_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    _MATPLOTLIB = True
except Exception:
    _MATPLOTLIB = False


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


def run_pca(features, n_components=50, whiten=False, random_state=0):
    pca = PCA(n_components=n_components, whiten=whiten, random_state=random_state)
    emb = pca.fit_transform(features)
    print("Embedding shape:", emb.shape)
    return emb, pca


def run_tsne(features, n_components=2, perplexity=30, random_state=0):
    tsne = TSNE(n_components=n_components, perplexity=perplexity, random_state=random_state)
    emb = tsne.fit_transform(features)
    return emb, tsne


def run_umap(features, n_components=2, random_state=0, n_neighbors=15, min_dist=0.1):
    if not _UMAP_AVAILABLE:
        raise RuntimeError('umap-learn is not installed')
    reducer = umap_lib.UMAP(n_components=n_components, random_state=random_state, n_neighbors=n_neighbors, min_dist=min_dist)
    emb = reducer.fit_transform(features)
    return emb, reducer


def save_embeddings(output_path, filenames, embeddings):
    np.savez_compressed(output_path, filenames=np.array(filenames), embeddings=embeddings)


def plot_2d(embeddings, labels=None, out_png='embedding.png', figsize=(6,6), s=5):
    if not _MATPLOTLIB:
        raise RuntimeError('matplotlib is not available for plotting')
    plt.figure(figsize=figsize)
    if labels is None:
        plt.scatter(embeddings[:,0], embeddings[:,1], s=s, alpha=0.8)
    else:
        plt.scatter(embeddings[:,0], embeddings[:,1], c=labels, s=s, cmap='tab10', alpha=0.8)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(out_png, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description='Dimensionality reduction for feature arrays')
    parser.add_argument('--input', type=str, default='features.npz', help='Path to features .npz produced by feature_extractor')
    parser.add_argument('--method', type=str, default='pca', choices=['pca','tsne','umap'], help='Reduction method')
    parser.add_argument('--n_components', type=int, default=2, help='Number of output dimensions')
    parser.add_argument('--output', type=str, default='reduced.npz', help='Output npz for embeddings')
    parser.add_argument('--plot', type=str, default=None, help='If provided and n_components==2, save a scatter plot PNG here')
    parser.add_argument('--perplexity', type=float, default=30.0, help='Perplexity for t-SNE')
    parser.add_argument('--n_neighbors', type=int, default=15, help='n_neighbors for UMAP')
    parser.add_argument('--min_dist', type=float, default=0.1, help='min_dist for UMAP')
    parser.add_argument('--whiten', action='store_true', help='Whiten PCA components')
    parser.add_argument('--standardize', action='store_true', help='Standardize features before reduction')
    parser.add_argument('--random_state', type=int, default=0)
    args = parser.parse_args()

    feats, filenames = load_features(args.input)
    if args.standardize:
        scaler = StandardScaler()
        feats = scaler.fit_transform(feats)

    if args.method == 'pca':
        emb, _ = run_pca(feats, n_components=args.n_components, whiten=args.whiten, random_state=args.random_state)
    elif args.method == 'tsne':
        emb, _ = run_tsne(feats, n_components=args.n_components, perplexity=args.perplexity, random_state=args.random_state)
    elif args.method == 'umap':
        emb, _ = run_umap(feats, n_components=args.n_components, random_state=args.random_state, n_neighbors=args.n_neighbors, min_dist=args.min_dist)
    else:
        raise ValueError('Unknown method')

    save_embeddings(args.output, filenames if filenames is not None else np.arange(len(emb)), emb)
    print(f'Saved embeddings to {args.output} (shape {emb.shape})')

    if args.plot is not None:
        if args.n_components != 2:
            print('Plotting requires n_components==2; skipping plot')
        else:
            plot_2d(emb, out_png=args.plot)
            print(f'Saved plot to {args.plot}')

if __name__ == '__main__':
    main()
