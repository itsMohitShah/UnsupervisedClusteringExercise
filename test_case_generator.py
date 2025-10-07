"""Tiny script to generate synthetic shape images for testing / clustering.
This is a renamed copy of main.py with the exact same behavior.
"""

import os
import random
import uuid
import argparse
import numpy as np
import matplotlib
# Use non-interactive backend so script can run headless and save files
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Polygon, RegularPolygon
from tqdm import tqdm
def draw_shape(ax, shape_name, color):
    """Draw a given shape on the axis."""
    # Random center and size
    center = np.random.uniform(0.3, 0.7, size=2)
    size = np.random.uniform(0.1, 0.3)

    if shape_name == "circle":
        shape = Circle(center, size, color=color)

    elif shape_name == "square":
        shape = RegularPolygon(center, 4, radius=size, color=color, orientation=np.pi/4)

    elif shape_name == "triangle":
        shape = RegularPolygon(center, 3, radius=size, color=color)

    elif shape_name == "pentagon":
        shape = RegularPolygon(center, 5, radius=size, color=color)

    elif shape_name == "star":
        # 5-pointed star approximation
        angles = np.linspace(0, 2*np.pi, 10, endpoint=False)
        radius = np.empty(10)
        radius[::2] = size
        radius[1::2] = size/2
        x = center[0] + radius * np.cos(angles)
        y = center[1] + radius * np.sin(angles)
        shape = Polygon(np.c_[x, y], color=color)

    elif shape_name == "hollow_triangle":
        coords = np.array([[0,1],[1,1],[0.5,0]]) * size * 2
        shape = Polygon(coords + center - [0.5*size, size/2], color=color)

    elif shape_name == "hollow_circle":
        shape = Circle(center, size, color=color, fill=False, linewidth=8)

    elif shape_name == "hollow_square":
        shape = RegularPolygon(center, 4, radius=size, color=color, fill=False, linewidth=8, orientation=np.pi/4)

    else:
        raise ValueError(f"Unknown shape: {shape_name}")

    ax.add_patch(shape)


def generate_dataset(num_images, num_colors, shapes, output_dir="output_shapes", image_size=224, seed=None):
    if seed is not None:
        np.random.seed(seed)
        random.seed(seed)

    os.makedirs(output_dir, exist_ok=True)

    # Random color palette
    # Use modern API for colormap with discrete colors
    try:
        cmap = matplotlib.colormaps["hsv"].resampled(num_colors)
    except Exception:
        # Fallback for older Matplotlib
        cmap = plt.cm.get_cmap("hsv", num_colors)
    colors = [cmap(i) for i in range(num_colors)]

    # Decide dpi and figsize so output image is exactly image_size x image_size pixels
    dpi = 100
    figsize = (image_size / dpi, image_size / dpi)

    for i in tqdm(range(num_images), desc="Generating images"):
        fig, ax = plt.subplots(figsize=figsize, dpi=dpi)
        # remove margins so the entire figure maps to pixels exactly
        fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

        shape = random.choice(shapes)
        # pick color index and color so filename is robust
        ci = random.randrange(len(colors))
        color = colors[ci]

        draw_shape(ax, shape, color)

        uid = uuid.uuid4().hex[:6]
        filename = f"{i:04d}_{shape}_c{ci}_{uid}.png"
        # save with explicit dpi and no extra padding so output is exact pixel size
        plt.savefig(os.path.join(output_dir, filename), dpi=dpi, pad_inches=0)
        plt.close(fig)

    print(f"✅ Generated {num_images} images in '{output_dir}'")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic shape dataset for clustering")
    parser.add_argument("--num_images", type=int, default=1000, help="Number of images to generate")
    parser.add_argument("--num_colors", type=int, default=8, help="Number of distinct colors")
    parser.add_argument("--output_dir", type=str, default="output_shapes", help="Output directory for images")
    parser.add_argument("--image_size", type=int, default=224, help="Output image size (pixels)")
    args = parser.parse_args()

    shapes = ["circle", "triangle", "square", "pentagon", "star",
              "hollow_circle", "hollow_triangle", "hollow_square"]

    generate_dataset(args.num_images, args.num_colors, shapes, args.output_dir, image_size=args.image_size)
