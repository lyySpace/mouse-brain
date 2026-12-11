"""Count binary cFOS components whose centroids lie inside a TH mask.

Inputs must already share the same 3D Z,Y,X grid. No registration,
hole filling, dilation, or separation of touching cells is performed.
"""

import numpy as np
from scipy import ndimage as ndi
from tqdm import tqdm


def component_centroids(volume, slab_depth=16, connectivity=26, backend='cpu'):
    """Label slabs, union boundary components, then compute global centroids.

    Memory scales with one full XY slab and the number of slab components.
    Each returned count/centroid represents one global connected component.
    """
    if slab_depth < 1 or connectivity not in (6, 18, 26):
        raise ValueError('Invalid slab depth or connectivity')
    structure = ndi.generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    parent, counts, sums = [0], [0], [np.zeros(3)]

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    previous = None
    for start in tqdm(range(0, volume.shape[0], slab_depth), desc=f'cFOS components ({backend})', unit='slab'):
        binary = np.asarray(volume[start:start + slab_depth]) > 0
        if backend == 'gpu':
            from .gpu_backend import component_statistics_gpu
            first, last, sizes, centers = component_statistics_gpu(binary, connectivity)
            n = len(sizes)
        elif backend == 'cpu':
            labels, n = ndi.label(binary, structure)
            sizes = np.bincount(labels.ravel(), minlength=n + 1)[1:]
            centers = np.asarray(ndi.center_of_mass(binary, labels, np.arange(1, n + 1))) if n else np.empty((0, 3))
            first, last = labels[0], labels[-1]
        else:
            raise ValueError('backend must be cpu or gpu')
        offset = len(parent) - 1
        if n:
            centers[:, 0] += start
            for size, center in zip(sizes, centers):
                parent.append(len(parent))
                counts.append(int(size))
                sums.append(center * size)
        first = first.astype(np.int64)
        first[first > 0] += offset
        if previous is not None:
            height, width = first.shape
            for dy in (-1, 0, 1):
                for dx in (-1, 0, 1):
                    if not structure[0, dy + 1, dx + 1]:
                        continue
                    y0, y1 = max(0, -dy), min(height, height - dy)
                    x0, x1 = max(0, -dx), min(width, width - dx)
                    a = previous[y0:y1, x0:x1]
                    b = first[y0 + dy:y1 + dy, x0 + dx:x1 + dx]
                    valid = (a > 0) & (b > 0)
                    pairs = np.unique(np.stack((a[valid], b[valid]), axis=1), axis=0)
                    for left, right in pairs:
                        r1, r2 = root(int(left)), root(int(right))
                        if r1 != r2:
                            parent[max(r1, r2)] = min(r1, r2)
        previous = last.astype(np.int64)
        previous[previous > 0] += offset
    merged = {}
    for i in range(1, len(parent)):
        r = root(i)
        if r not in merged:
            merged[r] = [0, np.zeros(3)]
        merged[r][0] += counts[i]
        merged[r][1] += sums[i]
    return [(size, total / size) for size, total in merged.values()]


def analyze(cfos, th, annotation=None, hemisphere=None, slab_depth=16,
            connectivity=26, min_voxels=1, backend='cpu'):
    """One row per cFOS connected component; TH/annotation/hemisphere sampled at its centroid.

    Lookups are batched per Z plane (each plane read once), so TIFF series and
    atlas label views are as fast as Zarr.
    """
    from mousebrain.volume import sample_points
    if min_voxels < 1:
        raise ValueError('min_voxels must be positive')
    for volume in (th, annotation, hemisphere):
        if volume is not None and tuple(volume.shape) != tuple(cfos.shape):
            raise ValueError('All input shapes must match; registration is required beforehand')
    kept = [(size, center) for size, center in component_centroids(cfos, slab_depth, connectivity, backend)
            if size >= min_voxels]
    if not kept:
        return []
    centers = np.array([c for _, c in kept], dtype=np.float64)
    # Explicit nearest-voxel convention: half values round upward.
    index = np.floor(centers + 0.5).astype(np.int64)
    upper = np.array(cfos.shape) - 1
    index = np.clip(index, 0, upper)
    th_values = sample_points(th, index)
    anno = sample_points(annotation, index) if annotation is not None else np.zeros(len(index), np.int64)
    hema = sample_points(hemisphere, index) if hemisphere is not None else np.zeros(len(index), np.int64)
    rows = []
    for i, (size, center) in enumerate(kept):
        rows.append(dict(cell_id=i + 1, voxel_count=size,
                         z=float(center[0]), y=float(center[1]), x=float(center[2]),
                         sample_z=int(index[i, 0]), sample_y=int(index[i, 1]), sample_x=int(index[i, 2]),
                         anno_id=int(anno[i]), hema_id=int(hema[i]), inside_TH=int(th_values[i] > 0)))
    return rows


def summarize(rows):
    groups = {('all', '', ''): [0, 0]}
    for row in rows:
        keys = [('all', '', ''), ('region', row['anno_id'], ''),
                ('region_hemisphere', row['anno_id'], row['hema_id'])]
        for key in keys:
            value = groups.setdefault(key, [0, 0])
            value[0] += 1
            value[1] += row['inside_TH']
    return [dict(scope=key[0], anno_id=key[1], hema_id=key[2],
                 cfos_count=n, double_positive_count=d,
                 double_positive_percent=100 * d / n if n else None)
            for key, (n, d) in groups.items()]
