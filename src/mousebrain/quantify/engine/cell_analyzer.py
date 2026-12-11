"""Local-maxima cell counting (original Chulab-Signal_Analyzer method).

Called in-process by mousebrain.quantify.run; inputs are lazy (Z, Y, X) arrays,
so TIFF, Zarr and NIfTI masks are read directly without conversion.
"""

import time
import os
import shutil
import numpy as np
from scipy import ndimage as ndi
from tqdm import tqdm
import json
import dask.array as da
from dask.diagnostics.progress import ProgressBar

from .analyzer_count_tools import numba_unique_cell
from .analyzer_report_tools import create_cell_report
from .concurrency import initialize_concurrency


def check_and_load_zarr(path, component=None, chunk_size=None):
    """ 
    Check if a Zarr component exists inside the path; if yes, load it.
    If the component does not exist, try loading the full path as a Zarr store.

    Parameters:
        path (str): Directory where the Zarr store is located.
        component (str, optional): Zarr component name. Defaults to None.
        chunk_size (tuple, optional): Chunk size for loading data. Defaults to None (auto-chunking).

    Returns:
        dask.array.Array or None: Loaded Dask array if found, otherwise None.
    """
    if not path:
        return None

    full_path = os.path.join(path, component) if component else path
    if os.path.exists(full_path):
        print(f"✅ Found: {full_path}")

        # Load Zarr dataset with specified chunk size or auto-chunks
        return da.from_zarr(full_path, chunks=chunk_size) if chunk_size else da.from_zarr(full_path)

    return None


def process_filter_chunk(block, filter_size):
    """
    Applies a median filter followed by a Gaussian blur to a 3D image block on the CPU.

    Parameters:
        block (np.ndarray): The 3D image chunk to process.
        filter_size (int): The radius for the median filter in all dimensions.

    Returns:
        np.ndarray: The filtered and thresholded image block.
    """
    # 1. Binarize the input block to work with a mask.
    binary_block = (block > 0).astype(np.float32)

    # 2. Apply a median filter using scipy.ndimage.
    # Note: size = 2 * radius + 1. The original code used a radius.
    filter_diameter = 2 * filter_size + 1
    median_filtered = ndi.median_filter(
        input=binary_block,
        size=filter_diameter
    )

    # 3. Apply the final threshold condition to get a binary mask.
    final_mask = (median_filtered > 0.5).astype(np.uint8)
    
    return final_mask


def process_local_maxima_chunk(block):
    """
    Detects local maxima in a 3D image block using SciPy and NumPy.

    The function performs the following steps:
    1. Creates a binary copy of the input block to work with.
    2. Applies a Gaussian blur using scipy.ndimage to reduce noise.
    3. Detects local maxima by comparing the blurred block to its maximum-filtered version.
    4. Retains only the maxima that correspond to positive values in the original block.

    Parameters:
        block (np.ndarray): The 3D image block to process.

    Returns:
        np.ndarray: A binary 3D mask (dtype=uint8) where detected local maxima are set to 1.
    """
    # Create a binary version of the block to match the original function's logic.
    # This also prevents modifying the input array in-place.
    binary_block = (block > 0).astype(np.uint8)

    # Apply a Gaussian blur. SciPy needs a float input for this.
    blurred_block = ndi.gaussian_filter(binary_block.astype(np.float32), sigma=(1, 1, 1))

    # Detect local maxima using a maximum filter.
    # A pixel is a local maximum if it equals the maximum value in its neighborhood.
    # Note: size = 2 * radius + 1. The original code used radius (x=5, y=5, z=3).
    # We assume a (Z, Y, X) axis order for the size.
    footprint_size = (3, 3, 3) # For radius_z=3, radius_y=5, radius_x=5
    maxima_mask = (blurred_block == ndi.maximum_filter(blurred_block, size=footprint_size))

    # Ensure the final maxima are located within the original foreground region.
    final_maxima = maxima_mask & (binary_block > 0)
    
    # 1. Create the 'labels' array.
    labels, num_labels = ndi.label(final_maxima)

    # 2. If no objects are found, return a blank block of the correct type.
    if num_labels == 0:
        # We can reuse 'labels' here too.
        labels[:] = 0
        return labels.astype(np.uint8)

    # 3. Calculate the centroids. After this line, 'final_maxima' is no longer needed.
    mass_centers = ndi.center_of_mass(final_maxima, labels, range(1, num_labels + 1))

    # Explicitly delete the reference to free up memory sooner (optional but good practice).
    del final_maxima

    # --- MEMORY OPTIMIZATION ---
    # Instead of creating a new np.zeros_like() array, we re-purpose the 'labels' array.

    # 4. First, set all values in the existing 'labels' array to 0. This is an in-place operation.
    labels[:] = 0

    # 5. Now, use this cleared array to mark the center points.
    for z, y, x in mass_centers:
        labels[int(round(z)), int(round(y)), int(round(x))] = 1

    # 6. Return the re-purposed array, converting it to the final desired data type.
    return labels.astype(np.uint8)

def process_calculation_chunk(anno, hema, mask):
    """Extract unique nonzero values and their counts per chunk."""
    # Convert Numba typed dict to a standard Python dict for serialization
    result = numba_unique_cell(anno, hema, mask)
    return {k: v.tolist() for k, v in result.items()}

def _aggregate_signals(result_dict, full_brain, left_brain, right_brain):
    """Helper to aggregate counts from a slab into the main dictionaries."""
    for value_str, nums in result_dict.items():
        value = int(value_str)
        # Full brain
        if value not in full_brain: full_brain[value] = nums[:2]
        else: full_brain[value] = [x + y for x, y in zip(full_brain[value], nums[:2])]
        # Left brain
        if value not in left_brain: left_brain[value] = nums[2:4]
        else: left_brain[value] = [x + y for x, y in zip(left_brain[value], nums[2:4])]
        # Right brain
        if value not in right_brain: right_brain[value] = nums[4:6]
        else: right_brain[value] = [x + y for x, y in zip(right_brain[value], nums[4:6])]

def process_analysis_report(region_signals, voxel, output_name, output_path, structure_path=None):
    """
    Generate Excel and CSV reports from signal dictionaries for multiple brain regions.

    Parameters:
        region_signals (dict): Keys are region names, values are signal dictionaries.
        voxel (tuple): Voxel size as a 3D tuple (x, y, z).
        output_name (str): Base name for the output files.
        output_path (str): Directory to save the reports.
    """
    from mousebrain.register.ontology import structures_csv
    structure_path = str(structure_path or structures_csv(None))
    target_id = None

    os.makedirs(output_path, exist_ok=True)
    voxel_volume = np.prod(voxel)

    for region_name, signal in region_signals.items():
        output_file_xlsx = os.path.join(output_path, f'{output_name}_{region_name}_report.xlsx')
        output_file_csv = os.path.join(output_path, f'{output_name}_{region_name}_report.csv')
        
        # Generate Excel and get the aggregated dataframe for CSV export
        summary_df = create_cell_report(signal, voxel_volume, output_file_xlsx, structure_path, target_id)
        
        if summary_df is not None:
            summary_df.to_csv(output_file_csv)
            print(f"📊 Saved hierarchical CSV: {output_file_csv}")

def analyze_channel(mask_data, anno_data, hema_data, output_path, maxima_path, voxel,
                    z_per_slab=16, backend="cpu", gpu_id=0, gpu_memory_gb=24,
                    n_workers=2, numba_threads=2, chunk_size=None, structure_path=None,
                    compression="zlib"):
    """Original local-maxima quantification of one channel.

    mask_data / anno_data / hema_data are dask arrays (hema_data may be None).
    Writes the maxima mask to ``maxima_path`` (one BigTIFF stack) and per-scope reports plus
    cell_counts.json / cell_coordinates.json into ``output_path``.
    """
    initialize_concurrency(numba_threads=numba_threads, dask_threads=n_workers)
    os.makedirs(output_path, exist_ok=True)
    if backend == 'gpu':
        import dask
        from .gpu_backend import configure_gpu, local_maxima_gpu
        print('GPU:', configure_gpu(gpu_id, gpu_memory_gb), flush=True)
        dask.config.set(scheduler='synchronous')
        maxima_function = local_maxima_gpu
    else:
        maxima_function = process_local_maxima_chunk
    if chunk_size:
        mask_data = mask_data.rechunk(tuple(chunk_size))
    start_time = time.time()
    print(f"Mask shape: {mask_data.shape}")
    print(f"Annotation shape: {anno_data.shape}")

    # Maxima end up as ONE (Big)TIFF stack. They are computed block-wise into a temporary
    # Zarr in output_path (low memory, parallel), streamed plane by plane into the TIFF,
    # and the temporary Zarr is removed.
    from mousebrain.volume import open_volume, write_tiff_stack
    maxima_path = str(maxima_path)
    if os.path.exists(maxima_path):
        print(f"Found existing maxima: {maxima_path}")
    else:
        tmp_zarr = os.path.join(output_path, "maxima_mask.zarr")
        if not os.path.exists(tmp_zarr):
            with ProgressBar():
                print("Finding local maxima...")
                maxima_data = da.map_overlap(maxima_function, mask_data, trim=True, depth=8, dtype=np.uint8)
                maxima_data.to_zarr(tmp_zarr + ".partial", overwrite=True)
            os.replace(tmp_zarr + ".partial", tmp_zarr)
        tmp = da.from_zarr(tmp_zarr)
        step = max(1, int(z_per_slab))
        planes = (plane for z in range(0, tmp.shape[0], step) for plane in np.asarray(tmp[z:z + step].compute()))
        print(f"Writing maxima TIFF: {maxima_path}")
        write_tiff_stack(maxima_path, planes, tuple(tmp.shape), np.uint8, compression=compression,
                         spacing_zyx_um=tuple(v * 1000.0 for v in voxel))
        shutil.rmtree(tmp_zarr)
    maxima_data = open_volume(maxima_path, z_chunk=z_per_slab)

    full_brain_signal, left_brain_signal, right_brain_signal = {}, {}, {}
    checkpoint_path = os.path.join(output_path, "cell_counts.json")
    coords_path = os.path.join(output_path, "cell_coordinates.json")
    if os.path.exists(checkpoint_path):
        with open(checkpoint_path, 'r') as f:
            for line in f:
                _aggregate_signals(json.loads(line), full_brain_signal, left_brain_signal, right_brain_signal)
    else:
        img_dimension = mask_data.shape
        tmp_ck, tmp_co = checkpoint_path + ".partial", coords_path + ".partial"
        with open(tmp_ck, 'w') as f_checkpoint, open(tmp_co, 'w') as f_coords:
            for i in tqdm(range(0, img_dimension[0], z_per_slab)):
                start_z, end_z = i, min(i + z_per_slab, img_dimension[0])
                anno_slab = np.asarray(anno_data[start_z:end_z].compute())
                maxima_slab = np.asarray(maxima_data[start_z:end_z].compute())
                hema_slab = (np.asarray(hema_data[start_z:end_z].compute()) if hema_data is not None
                             else np.zeros_like(anno_slab))
                for local_z, y, x in np.argwhere(maxima_slab == 1):
                    f_coords.write(json.dumps({
                        "z": int(local_z + start_z), "y": int(y), "x": int(x),
                        "anno_id": int(anno_slab[local_z, y, x]),
                        "hema_id": int(hema_slab[local_z, y, x]) if hema_data is not None else 0}) + '\n')
                result_dict = process_calculation_chunk(anno_slab, hema_slab, maxima_slab)
                f_checkpoint.write(json.dumps(result_dict) + '\n')
                _aggregate_signals(result_dict, full_brain_signal, left_brain_signal, right_brain_signal)
        os.replace(tmp_ck, checkpoint_path)
        os.replace(tmp_co, coords_path)

    region_signals = {'full_brain': full_brain_signal, 'left_brain': left_brain_signal,
                      'right_brain': right_brain_signal}
    process_analysis_report(region_signals, tuple(voxel), 'cell', output_path, structure_path)
    print(f"Processing completed in {time.time() - start_time:.2f} seconds")
