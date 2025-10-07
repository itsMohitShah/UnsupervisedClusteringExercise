from pathlib import Path
from PIL import Image

p = Path('d:/dev/Projects/UnsupervisedClusteringExercise/output_shapes')
files = sorted(p.glob('*.png'), key=lambda x: x.stat().st_mtime, reverse=True)[:2]
for f in files:
    img = Image.open(f)
    print(f.name, img.size, img.mode)
