import argparse
from glob import glob
import os 
import logging
import sys
import xgboost as xgb
import numpy as np
import pandas as pd
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import functools
from datetime import datetime

# Global cache for models in worker processes
MODEL_CACHE = {}

# Get script directory and project root
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

def resolve_path(path):
    """Resolve path relative to project root if not absolute"""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))

def init_worker(models):
    global MODEL_CACHE
    MODEL_CACHE = models


def parse_tuple(arg):
    # Remove parentheses and split by comma
    cleaned = arg.replace('(', '').replace(')', '')
    return tuple(float(x.strip()) for x in cleaned.split(','))

parser = argparse.ArgumentParser(description='Predict using a trained model with job clustering')
parser.add_argument('--model_path','-p', type=str, default="E:/TsunamiModeling/Model4Tsunami/model_best_n300_xgb", help='Path to the trained model collection (not used in simulation mode)')
parser.add_argument('--pois_path', type=str, default="data/pois.csv", help='Path to POIs CSV file with coordinates (Cfpno, Point_x, Point_y)')
parser.add_argument('--epicenter_coords', '-c', type=parse_tuple, required=True, help='Epicenter longitude, latitude, and region as a tuple (lon, lat, depth, region)')
parser.add_argument('--magnitude', '-m', type=float, required=True, help='Earthquake magnitude')
parser.add_argument('--moment_tensor','-mt', type=parse_tuple, required=True, help='Moment tensor component as a (dip,strike,rake) tuple')
parser.add_argument('--output', '-o', type=str, default='output/predictions_clustered.csv', help='Output CSV file path')
parser.add_argument('--cluster_size', '-cs', type=float, default=1.0, help='Distance cluster size in degrees (default: 1.0)')
parser.add_argument('--threshold', '-t', type=float, default=0.1, help='Minimum prediction threshold (default: 0.1)')
parser.add_argument('--workers', '-w', type=int, default=None, help='Number of worker processes (default: auto)')
parser.add_argument('--simulate', '-s', action='store_true', help='Simulation mode: generate random predictions without loading models')
parser.add_argument('--debug', action='store_true', help='Enable debug logging')

def import_params(input_params:dict, suppress_print=False):
    # Do not sort! The model expects features in a specific order.
    # Model expects these feature names (x, y instead of epicenter_lon, epicenter_lat)
    # Order matters: strike comes before dip!
    model_features = ['magnitude', 'x', 'y', 'fault_depth', 'strike', 'dip', 'rake', 'region', 'distance', 'back_azimuth']
    param_mapping = ['magnitude', 'epicenter_lon', 'epicenter_lat', 'fault_depth', 'strike', 'dip', 'rake', 'region', 'distance', 'back_azimuth']
    
    input_array = np.array([input_params[feature] for feature in param_mapping]).reshape(1, -1)
    
    # Return as DMatrix with model's expected feature names
    return xgb.DMatrix(input_array, feature_names=model_features)

def load_prediction_model(model_file):
    booster = xgb.Booster()
    booster.load_model(model_file)
    return booster

def predict_single_poi(booster, input_params):
    # We always pass a DMatrix from process_row to avoid repeated conversion logic
    prediction = booster.predict(input_params)        
    return prediction


def haversine_distance(lat1, lon1, lat2, lon2):
    """
    Calculate the great circle distance between two points 
    on the earth (specified in decimal degrees)
    Returns angular distance in degrees
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    # Haversine formula
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
    c = 2 * np.arcsin(np.sqrt(a))
    
    # Return angular distance in degrees
    return np.degrees(c)

def back_azimuth(lat1, lon1, lat2, lon2):
    """
    Calculate the back azimuth from point 1 to point 2
    Returns azimuth in degrees (0-360)
    """
    # Convert decimal degrees to radians
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    
    dlon = lon2 - lon1
    
    x = np.sin(dlon) * np.cos(lat2)
    y = np.cos(lat1) * np.sin(lat2) - np.sin(lat1) * np.cos(lat2) * np.cos(dlon)
    
    azimuth = np.arctan2(x, y)
    azimuth = np.degrees(azimuth)
    
    # Normalize to 0-360
    azimuth = (azimuth + 360) % 360
    
    return azimuth



MAPPER_REGION = {
    "SZ": 1,
    "FS": 2,
    "EM": 3,
    "WM": 4,
    "NS": 5,
}


def load_one_model(path):
    bst = xgb.Booster()
    bst.load_model(path)
    return path, bst


def process_row(row_tuple, base_input_params, simulate=False):
    """Process a single POI prediction"""
    index, row = row_tuple
    
    if simulate:
        # Simulation mode: generate random prediction without loading model
        # Random value between 0 and 2.0 meters (realistic tsunami wave height range)
        prediction_value = np.random.uniform(0, 2.0)
    else:
        model_file = row['model_path']
        
        # Grab pre-calculated values from the dataframe row
        local_params = base_input_params.copy()
        local_params['distance'] = row['distance']
        local_params['back_azimuth'] = row['back_azimuth']
        
        # Base params is already fully calculated, just convert to DMatrix
        dmatrix_input = import_params(local_params, suppress_print=True)
        
        # Retrieve pre-loaded model from cache
        if model_file in MODEL_CACHE:
            booster = MODEL_CACHE[model_file]
        else:
            # Load on demand
            booster = xgb.Booster()
            booster.load_model(model_file)
            # Limit cache size to prevent memory exhaustion
            if len(MODEL_CACHE) < 1000:
                MODEL_CACHE[model_file] = booster
        
        prediction = booster.predict(dmatrix_input)
        prediction_value = prediction[0]

    result = {
        "Cfpno": row['poi_id'],
        "Point_x": row['Point_x'],
        "Point_y": row['Point_y'],
        "predicted_mwh": round(prediction_value, 1)
    }

    return result


def process_cluster(cluster_data, base_input_params, n_workers, cluster_label, simulate=False):
    """
    Process all POIs in a single distance cluster using multiprocessing
    Returns list of prediction results
    """
    if cluster_data.empty:
        return []
    
    # Create the partial function pre-loaded with the base input parameters
    process_func = functools.partial(process_row, base_input_params=base_input_params, simulate=simulate)
    
    results = []
    
    # Use imap from Pool to support tqdm progress bar
    # Pass empty dict to init_worker as we will load on demand
    with Pool(processes=n_workers, initializer=init_worker, initargs=({},)) as pool:
        for result in tqdm(pool.imap_unordered(process_func, cluster_data.iterrows()), 
                           total=cluster_data.shape[0], 
                           desc=f"Processing {cluster_label}",
                           unit="POI"):
            results.append(result)
    
    # Clear cache after each cluster to free memory
    global MODEL_CACHE
    MODEL_CACHE.clear()
    
    return results


def append_results_to_csv(results, output_file, threshold=0.05):
    """
    Filter results by threshold and append to CSV file
    Returns tuple of (kept_count, filtered_count)
    """
    if not results:
        return 0, 0
    
    # Filter predictions below threshold
    filtered_results = [r for r in results if r['predicted_mwh'] >= threshold]
    
    filtered_count = len(results) - len(filtered_results)
    kept_count = len(filtered_results)
    
    if kept_count > 0:
        # Convert to DataFrame
        df = pd.DataFrame(filtered_results)
        
        # Check if file exists to determine if we need header
        file_exists = os.path.exists(output_file)
        
        # Append to CSV
        df.to_csv(output_file, mode='a', header=not file_exists, index=False)
    
    return kept_count, filtered_count


def create_distance_clusters(models_stats, cluster_size=1.0):
    """
    Group POIs into distance-based clusters
    Returns list of (cluster_id, cluster_label, cluster_data) tuples sorted by distance
    """
    # Create distance bins
    models_stats['distance_bin'] = (models_stats['distance'] / cluster_size).apply(np.floor).astype(int)
    
    # Group by distance bin
    clusters = []
    for bin_id, group in models_stats.groupby('distance_bin', sort=True):
        min_dist = bin_id * cluster_size
        max_dist = (bin_id + 1) * cluster_size
        label = f"Cluster {bin_id} [{min_dist:.1f}°-{max_dist:.1f}°]"
        clusters.append((bin_id, label, group))
    
    return clusters


def main():
    args = parser.parse_args()
    
    # Resolve paths relative to project root
    args.pois_path = resolve_path(args.pois_path)
    args.output = resolve_path(args.output)
    
    # Setup logging
    if args.debug:
        logging.basicConfig(level=logging.DEBUG)
    else:
        logging.basicConfig(level=logging.INFO)
    
    logging.info(f"Starting clustered prediction job at {datetime.now()}")
    logging.info(f"Arguments: {args}")
    
    # Pre-calculate required features before loop validation runs
    required_features = ['magnitude', 'epicenter_lon', 'epicenter_lat', 'fault_depth', 'dip', 'strike', 'rake', 'region']
    input_params = {
        'magnitude': args.magnitude,
        'epicenter_lon': args.epicenter_coords[0],
        'epicenter_lat': args.epicenter_coords[1],
        'fault_depth': args.epicenter_coords[2],
        'region': args.epicenter_coords[3],
        'dip': args.moment_tensor[0],
        'strike': args.moment_tensor[1],
        'rake': args.moment_tensor[2],
    }
    
    # Verify early that all starting properties exist
    missing_features = [f for f in required_features if f not in input_params.keys()]
    if missing_features:
        sys.exit(f"Missing required base features: {missing_features}")
    
    # Load POI coordinates
    print(f"Loading POI coordinates from {args.pois_path}...")
    if not os.path.exists(args.pois_path):
        print(f"Error: POI file not found: {args.pois_path}")
        sys.exit(1)
    
    pois_df = pd.read_csv(args.pois_path)
    
    if args.simulate:
        # In simulation mode, we don't need model references, just use POIs directly
        print(f"Simulation mode: Using POIs without model references")
        models_stats = pois_df.copy()
        models_stats['poi_id'] = models_stats['Cfpno']
        models_stats['model_path'] = 'simulation'  # Dummy value, not used
    else:
        # Load model reference for real predictions
        print(f"Loading model reference from {args.model_path}...")
        model_ref_files = glob(os.path.join(args.model_path, "*.csv"))
        
        if not model_ref_files:
            print(f"Error: No CSV files found in {args.model_path}")
            print(f"Expected a model reference CSV file in that directory")
            print(f"For simulation mode, use the -s flag")
            sys.exit(1)
        
        model_ref = model_ref_files[0]
        models_stats = pd.read_csv(model_ref)
        
        # Convert relative model paths to absolute paths
        if 'model_path' in models_stats.columns:
            print(f"Converting model paths to absolute paths...")
            # Get the parent directory where the model reference CSV is located
            # If CSV is at F:\TsunamiModeling\model_v5_xgb\ref.csv
            # and paths are like model_v5_xgb\poi_xxx.ubj
            # then we need the parent: F:\TsunamiModeling
            csv_dir = os.path.dirname(os.path.abspath(model_ref))
            model_base_dir = os.path.dirname(csv_dir)  # Parent directory
            
            # Convert relative paths to absolute
            models_stats['model_path'] = models_stats['model_path'].apply(
                lambda x: x if os.path.isabs(x) else os.path.abspath(os.path.join(model_base_dir, x))
            )
        
        # Merge model reference with POI coordinates based on Cfpno
        print(f"Merging model reference with POI coordinates...")
        models_stats = models_stats.merge(pois_df, left_on='poi_id', right_on='Cfpno', how='left')
        
        # Check for missing coordinates
        missing_coords = models_stats[models_stats['Point_x'].isna() | models_stats['Point_y'].isna()]
        if len(missing_coords) > 0:
            print(f"Warning: {len(missing_coords)} POIs have missing coordinates. They will be skipped.")
            models_stats = models_stats.dropna(subset=['Point_x', 'Point_y'])
    
    print(f"Loaded {len(models_stats)} POIs with coordinates")
    
    # Pre-calculate distance and back_azimuth for the entire dataframe at once 
    print("Calculating distances and azimuths for all POIs...")
    models_stats['distance'] = haversine_distance(
        input_params['epicenter_lat'], input_params['epicenter_lon'], 
        models_stats['Point_y'], models_stats['Point_x']
    )
    models_stats['back_azimuth'] = back_azimuth(
        input_params['epicenter_lat'], input_params['epicenter_lon'], 
        models_stats['Point_y'], models_stats['Point_x']
    )
    
    # Create distance-based clusters
    print(f"Creating distance clusters (size: {args.cluster_size}° per cluster)...")
    clusters = create_distance_clusters(models_stats, cluster_size=args.cluster_size)
    print(f"Created {len(clusters)} distance clusters")
    
    # Determine number of workers (reduced default to save memory)
    if args.workers:
        n_workers = args.workers
    else:
        n_workers = min(8, cpu_count())  # Default to 2 workers to prevent memory issues
    
    print(f"Using {n_workers} worker processes per cluster")
    print(f"Output file: {args.output}")
    print(f"Prediction threshold: {args.threshold} (predictions below this will be discarded)")
    
    if args.simulate:
        print(f"\n⚠ SIMULATION MODE: Generating random predictions (no models will be loaded)")
    
    print(f"{'-'*80}")
    
    # Remove output file if it exists (fresh start)
    if os.path.exists(args.output):
        os.remove(args.output)
        print(f"Removed existing output file: {args.output}")
    
    # Process clusters sequentially
    total_processed = 0
    total_kept = 0
    total_filtered = 0
    
    MAX_POIS_PER_BATCH = 1000
    
    for cluster_id, cluster_label, cluster_data in clusters:
        cluster_size = len(cluster_data)
        print(f"\n{cluster_label}: {cluster_size} POIs")
        
        # Split large clusters into batches if needed
        if cluster_size > 1500:
            num_batches = (cluster_size + MAX_POIS_PER_BATCH - 1) // MAX_POIS_PER_BATCH
            print(f"  → Splitting into {num_batches} batches (max {MAX_POIS_PER_BATCH} POIs/batch)")
            
            batch_kept = 0
            batch_filtered = 0
            
            for batch_idx in range(num_batches):
                start_idx = batch_idx * MAX_POIS_PER_BATCH
                end_idx = min(start_idx + MAX_POIS_PER_BATCH, cluster_size)
                batch_data = cluster_data.iloc[start_idx:end_idx]
                batch_label = f"{cluster_label} (batch {batch_idx+1}/{num_batches})"
                
                print(f"  → Processing batch {batch_idx+1}/{num_batches}: {len(batch_data)} POIs")
                
                # Process batch with multiprocessing
                results = process_cluster(batch_data, input_params, n_workers, batch_label, simulate=args.simulate)
                
                # Filter and append to CSV
                kept, filtered = append_results_to_csv(results, args.output, threshold=args.threshold)
                
                batch_kept += kept
                batch_filtered += filtered
                
                print(f"    Batch {batch_idx+1}: Kept {kept}, Filtered {filtered}")
            
            total_processed += cluster_size
            total_kept += batch_kept
            total_filtered += batch_filtered
            
            print(f"  → Total for {cluster_label}: Kept {batch_kept}, Filtered {batch_filtered}")
            print(f"  → Cumulative: {total_kept} predictions saved to {args.output}")
        else:
            # Process all POIs in this cluster with multiprocessing
            results = process_cluster(cluster_data, input_params, n_workers, cluster_label, simulate=args.simulate)
            
            # Filter and append to CSV
            kept, filtered = append_results_to_csv(results, args.output, threshold=args.threshold)
            
            total_processed += cluster_size
            total_kept += kept
            total_filtered += filtered
            
            print(f"  → Kept: {kept} predictions, Filtered: {filtered} (below threshold)")
            print(f"  → Cumulative: {total_kept} predictions saved to {args.output}")
    
    # Final summary
    print(f"\n{'-'*80}")
    print(f"SUMMARY:")
    print(f"  Total POIs processed: {total_processed}")
    print(f"  Total predictions saved: {total_kept}")
    print(f"  Total predictions filtered: {total_filtered}")
    print(f"  Clusters processed: {len(clusters)}")
    print(f"  Output file: {args.output}")
    print(f"  Completed at: {datetime.now()}")
    print(f"{'-'*80}")
    
    logging.info(f"Job completed successfully. Processed {total_processed} POIs, saved {total_kept} predictions.")


if __name__ == "__main__":
    main()
