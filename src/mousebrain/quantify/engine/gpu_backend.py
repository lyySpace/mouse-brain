"""Optional NVIDIA/CuPy backend. CPU imports never require CUDA.

Use one host task per device; memory caps apply to the CuPy pool, not all
CUDA/driver allocations or other processes. No silent CPU fallback.
"""
import numpy as np


def configure_gpu(device_id=0, memory_gb=24):
    try:
        import cupy as cp
        from cupyx.scipy import ndimage as cndi
    except ImportError as error:
        raise RuntimeError('GPU mode requires CuPy: install requirements-gpu.txt in the active environment') from error
    if memory_gb <= 0 or not np.isfinite(memory_gb):
        raise ValueError('GPU memory budget must be finite and positive')
    try:
        count = cp.cuda.runtime.getDeviceCount()
        if device_id < 0 or device_id >= count:
            raise ValueError(f'GPU {device_id} is unavailable; CUDA exposes {count} devices')
        cp.cuda.Device(device_id).use()
        cp.get_default_memory_pool().set_limit(size=int(memory_gb * 1024**3))
        # Trigger CUDA runtime, NVRTC/filter kernels, and labeling now, not after conversion.
        probe = cp.zeros((5, 5, 5), dtype=cp.float32)
        probe[2, 2, 2] = 1
        filtered = cndi.gaussian_filter(probe, sigma=1)
        labels, number = cndi.label(filtered > 0)
        cp.cuda.get_current_stream().synchronize()
        free, total = cp.cuda.runtime.memGetInfo()
        properties = cp.cuda.runtime.getDeviceProperties(device_id)
        name = properties['name']
        if isinstance(name, bytes):
            name = name.decode()
        return dict(device_id=device_id, name=name, cupy_version=cp.__version__,
                    free_gib=free / 1024**3, total_gib=total / 1024**3,
                    pool_limit_gib=memory_gb)
    except Exception as error:
        raise RuntimeError(f'GPU initialization failed on device {device_id}: {error}') from error


def _label_statistics(binary, structure=None):
    """Device labels, integer sizes and float64 centroids for foreground IDs."""
    import cupy as cp
    from cupyx.scipy import ndimage as cndi
    labels, number = cndi.label(binary, structure=structure)
    number = int(number)
    if number == 0:
        return labels, cp.empty(0, dtype=cp.int64), cp.empty((0, 3), dtype=cp.float64)
    # Reduce foreground only: avoids millions of background atomic updates.
    positions = cp.flatnonzero(binary.ravel()).astype(cp.int64, copy=False)
    flat = labels.ravel()[positions]
    sizes = cp.bincount(flat, minlength=number + 1)[1:]
    centers = cp.empty((number, 3), dtype=cp.float64)
    # Generate one coordinate axis at a time, not a 3 x volume coordinate grid.
    for axis, stride in enumerate((binary.shape[1] * binary.shape[2], binary.shape[2], 1)):
        coordinate = ((positions // stride) % binary.shape[axis]).astype(cp.float64)
        sums = cp.bincount(flat, weights=coordinate, minlength=number + 1)[1:]
        centers[:, axis] = sums / sizes
        del coordinate, sums
    return labels, sizes, centers


def local_maxima_gpu(block):
    """Same sigma, footprint, 6-connectivity and ties-to-even rounding as CPU.

    CUDA and SciPy float32 convolution can differ at nearly equal maxima;
    validate representative samples before comparing biological results.
    """
    import cupy as cp
    from cupyx.scipy import ndimage as cndi
    if block.size == 0:
        return np.zeros(block.shape, dtype=np.uint8)
    binary = cp.asarray(block > 0)
    blurred = cndi.gaussian_filter(binary.astype(cp.float32), sigma=(1, 1, 1),
                                   mode='reflect', truncate=4.0)
    peaks = (blurred == cndi.maximum_filter(blurred, size=(3, 3, 3), mode='reflect')) & binary
    del binary, blurred
    labels, sizes, centers = _label_statistics(peaks)
    result = cp.zeros(peaks.shape, dtype=cp.uint8)
    if len(sizes):
        indices = cp.rint(centers).astype(cp.int64)
        result[indices[:, 0], indices[:, 1], indices[:, 2]] = 1
    return cp.asnumpy(result)


def component_statistics_gpu(binary, connectivity):
    """Return only boundary labels and component moments to the CPU."""
    import cupy as cp
    from scipy.ndimage import generate_binary_structure
    structure = generate_binary_structure(3, {6: 1, 18: 2, 26: 3}[connectivity])
    labels, sizes, centers = _label_statistics(cp.asarray(binary), structure=cp.asarray(structure))
    return cp.asnumpy(labels[0]), cp.asnumpy(labels[-1]), cp.asnumpy(sizes), cp.asnumpy(centers)


def bounded_component_depth(shape, requested, memory_gb, free_bytes):
    """Conservative slab estimate; never use the entire advertised GPU memory."""
    budget = min(memory_gb * 1024**3, free_bytes) * 0.35
    per_plane = int(shape[1]) * int(shape[2]) * 96
    depth = int(budget // per_plane)
    if depth < 1:
        raise MemoryError('One full XY plane exceeds the conservative GPU component budget. '
                          'Use --component-backend cpu, or free GPU memory/increase --gpu-memory-gb.')
    return min(requested, depth)
