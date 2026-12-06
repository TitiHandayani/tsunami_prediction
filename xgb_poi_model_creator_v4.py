"""
POI Model Creator v4 - Fixed Checkpoint + Multiprocessing

CHANGES FROM v3:
- Checkpoint is created immediately at startup (even if empty)
- Checkpoint saves on every CHECKPOINT_INTERVAL processed tasks (success + skip + error),
  not only successes — so it always saves even when most POIs are skipped/errored
- Final checkpoint save is now unconditional (removed the `if counter > 0` guard)
- Atomic checkpoint write (write temp file → rename) prevents corruption on interrupt
- Tracks skipped_pois and error_pois in checkpoint so reruns won't retry known bad files
- model_dir now uses "model_v4_xgb" (same as v3 — shared output folder)

CHECKPOINT FEATURE:
- Progress is automatically saved after each POI model is trained
- Checkpoint file: model_v4_xgb/training_checkpoint.json
- If interrupted, simply re-run the script - it will resume from where it left off
- Already-trained, skipped, and errored POIs are all tracked and skipped on rerun
- Statistics from all runs are accumulated

MULTIPROCESSING:
- Uses all available CPU cores by default
- Set N_WORKERS variable to limit number of parallel processes
- Each POI is trained independently in parallel

STRATIFICATION:
- Adaptive stratification with geographic emphasis
- MWH (wave height): tries 5, 4, 3, 2 bins progressively
- Lat/Lon: uses GEO_BIN fixed bins for finer geographic granularity
- Automatically falls back to non-stratified if needed

To start fresh:
- Delete model_v4_xgb/training_checkpoint.json
- Or delete the entire model_v4_xgb/ directory
"""

import os
import glob
import time
import json
import subprocess
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from tqdm import tqdm
from multiprocessing import Pool, cpu_count
import warnings
warnings.filterwarnings("ignore")

# ─── Configuration ──────────────────────────────────────────────────────────────
N_WORKERS = None          # None = use all CPU cores, or set to specific number (e.g., 4)
CHECKPOINT_INTERVAL = 50  # Save checkpoint every N processed tasks (success + skip + error)
GEO_BIN = 20              # Number of bins for geographic features in stratification

# ─── Paths ──────────────────────────────────────────────────────────────────────
POI_DIR         = "../tsunami_db/parquets"
MODEL_DIR       = "E:/model_best_n300_xgb"
PREDICTIONS_DIR = "E:/predictions_best_n300_xgb"

# ─── Features ───────────────────────────────────────────────────────────────────
FEATURE_COLS = ['magnitude', 'x', 'y', 'fault_depth', 'strike', 'dip', 'rake',
                'region', 'distance', 'back_azimuth']
TARGET_COL   = ['mwh']


###############################################################################
# Helper: GPU Detection
###############################################################################
def get_available_device():
    """
    Detect if CUDA GPU is available for XGBoost.
    Returns 'cuda' if available, otherwise 'cpu'.
    """
    try:
        result = subprocess.run(['nvidia-smi'], capture_output=True, timeout=2)
        if result.returncode != 0:
            print("  ℹ nvidia-smi not found — using CPU")
            return 'cpu'
    except (FileNotFoundError, subprocess.TimeoutExpired):
        print("  ℹ nvidia-smi not available — using CPU")
        return 'cpu'

    try:
        test_data = xgb.DMatrix(np.random.rand(10, 5), label=np.random.rand(10))
        params = {'device': 'cuda', 'tree_method': 'hist', 'objective': 'reg:squarederror'}
        xgb.train(params, test_data, num_boost_round=1, verbose_eval=False)
        print("  ✓ CUDA test successful — using GPU")
        return 'cuda'
    except Exception as e:
        print(f"  ℹ CUDA test failed ({str(e)[:60]}) — using CPU")
        return 'cpu'


###############################################################################
# Helper: Checkpoint I/O
###############################################################################
EMPTY_CHECKPOINT = {
    'completed_pois': [],
    'skipped_pois':   [],
    'error_pois':     [],
    'model_stats':    []
}


def load_checkpoint(checkpoint_path):
    """
    Load checkpoint. Returns EMPTY_CHECKPOINT structure if file is missing or corrupt.
    """
    if not os.path.exists(checkpoint_path):
        return {k: list(v) for k, v in EMPTY_CHECKPOINT.items()}

    if os.path.getsize(checkpoint_path) == 0:
        print("⚠ Checkpoint file is empty — starting fresh")
        return {k: list(v) for k, v in EMPTY_CHECKPOINT.items()}

    try:
        with open(checkpoint_path, 'r') as f:
            data = json.load(f)

        # Back-fill keys missing from older checkpoint versions (v3 → v4)
        for key, default in EMPTY_CHECKPOINT.items():
            if key not in data:
                data[key] = list(default)

        n = len(data['completed_pois'])
        s = len(data.get('skipped_pois', []))
        e = len(data.get('error_pois', []))
        print(f"✓ Loaded checkpoint — success:{n}  skipped:{s}  error:{e}")
        return data

    except (json.JSONDecodeError, Exception) as exc:
        print(f"⚠ Corrupted checkpoint ({exc}) — starting fresh")
        try:
            os.remove(checkpoint_path)
        except OSError:
            pass
        return {k: list(v) for k, v in EMPTY_CHECKPOINT.items()}


def save_checkpoint(checkpoint_path, checkpoint_data):
    """
    Atomic checkpoint save: write to a temp file first, then rename.
    This prevents partial/corrupt writes on interrupt.
    """
    tmp_path = checkpoint_path + ".tmp"
    try:
        with open(tmp_path, 'w') as f:
            json.dump(checkpoint_data, f, indent=2)
        os.replace(tmp_path, checkpoint_path)   # atomic on POSIX
    except Exception as exc:
        print(f"⚠ Could not save checkpoint: {exc}")
        try:
            os.remove(tmp_path)
        except OSError:
            pass


###############################################################################
# Helper: Stratification
###############################################################################
def prepare_stratify_labels(target_data, input_data, n_bins=5, geo_bins=20):
    """
    Create composite stratification labels from MWH + lon + lat.
    Tries progressively fewer MWH bins (5→4→3→2→1) until successful.

    Returns:
        (stratify_labels, bins_used) — or (None, 0) if stratification is not possible.
    """
    mwh_series = target_data.iloc[:, 0] if isinstance(target_data, pd.DataFrame) else target_data

    if "epicenter_lon" not in input_data.columns or "epicenter_lat" not in input_data.columns:
        return None, 0

    for bins_to_try in [n_bins, 4, 3, 2, 1]:
        try:
            mwh_binned = pd.qcut(mwh_series, q=bins_to_try, labels=False, duplicates='drop')
            lon_binned = pd.qcut(input_data["epicenter_lon"], q=geo_bins, labels=False, duplicates='drop')
            lat_binned = pd.qcut(input_data["epicenter_lat"], q=geo_bins, labels=False, duplicates='drop')

            labels = mwh_binned.astype(str) + "_" + lon_binned.astype(str) + "_" + lat_binned.astype(str)

            if labels.value_counts().min() >= 2:
                return labels, bins_to_try
        except Exception:
            continue

    return None, 0


###############################################################################
# Worker: Train one POI
###############################################################################
def train_single_poi(args):
    """
    Train an XGBoost model for a single POI.
    Designed to be called by multiprocessing workers.

    Args:
        args: tuple of (poi_file, device, feature_cols, target_col, model_dir, predictions_dir, geo_bins)

    Returns:
        dict with keys: poi_id, status ('success'|'skipped'|'error'), reason, ...stats
    """
    poi_file, device, feature_cols, target_col, model_dir, predictions_dir, geo_bins = args
    poi_id = os.path.basename(poi_file).replace("_features.parquet", "")

    try:
        data = pd.read_parquet(poi_file)

        if len(data) < 10:
            return {'poi_id': poi_id, 'status': 'skipped', 'reason': 'insufficient data (<10 rows)'}

        data_clean = data.dropna(subset=feature_cols + target_col)

        if len(data_clean) < 10:
            return {'poi_id': poi_id, 'status': 'skipped', 'reason': 'insufficient data after cleaning (<10 rows)'}

        X = data_clean[feature_cols]
        y = data_clean[target_col]

        stratify_labels, bins_used = prepare_stratify_labels(y, X, n_bins=5, geo_bins=geo_bins)

        if stratify_labels is not None:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=stratify_labels
            )
        else:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42
            )

        params_v4 = {
            'device':           device,
            'tree_method':      'hist',
            'objective':        'reg:squarederror',
            'eval_metric':      ['rmse', 'mae'],
            'max_depth':        10,
            'learning_rate':    0.1,
            'n_estimators':     100,
            'subsample':        0.8,
            'colsample_bytree': 0.8,
            'random_state':     42,
            'verbosity':        0,
        }
        
        params = {
            'device':           device,
            'tree_method':      'hist',
            'objective':        'reg:squarederror',
            'eval_metric':      'rmse',
            'max_depth':        6,
            'learning_rate':    0.03,
            'n_estimators':     300,
            'subsample':        0.8,
            'colsample_bytree': 0.8,
            'random_state':     42,
            'verbosity':        0,
            'early_stopping_rounds': 50,
        }


        start_time = time.time()
        model = xgb.XGBRegressor(**params)
        model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)
        training_time = time.time() - start_time

        y_pred   = model.predict(X_test)
        test_mae  = float(mean_absolute_error(y_test, y_pred))
        test_rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        test_r2   = float(r2_score(y_test, y_pred))

        model_path = os.path.join(model_dir, f"poi_{poi_id}_model.ubj")
        model.save_model(model_path)

        # ── Save predictions parquet (train + test rows with split label) ──────
        target_name = target_col[0] if isinstance(target_col, list) else target_col

        train_pred_df = X_train.copy()
        train_pred_df[target_name]                   = y_train.values
        train_pred_df[f"{target_name}_predicted"]    = model.predict(X_train)
        train_pred_df['split']                       = 'train'

        test_pred_df = X_test.copy()
        test_pred_df[target_name]                    = y_test.values
        test_pred_df[f"{target_name}_predicted"]     = y_pred
        test_pred_df['split']                        = 'test'

        predictions_df = pd.concat([train_pred_df, test_pred_df], ignore_index=True)
        pred_path = os.path.join(predictions_dir, f"poi_{poi_id}_predictions.parquet")
        predictions_df.to_parquet(pred_path, index=False)

        return {
            'poi_id':         poi_id,
            'status':         'success',
            'n_records':      int(len(data_clean)),
            'n_train':        int(len(X_train)),
            'n_test':         int(len(X_test)),
            'test_mae':       test_mae,
            'test_rmse':      test_rmse,
            'test_r2':        test_r2,
            'training_time':  float(training_time),
            'stratify_bins':       int(bins_used),
            'model_path':          model_path,
            'predictions_path':    pred_path,
        }

    except Exception as exc:
        return {'poi_id': poi_id, 'status': 'error', 'reason': str(exc)}


###############################################################################
# Main
###############################################################################
if __name__ == '__main__':
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(PREDICTIONS_DIR, exist_ok=True)
    checkpoint_path = os.path.join(MODEL_DIR, "training_checkpoint.json")

    # ── Load (or initialise) checkpoint ────────────────────────────────────────
    checkpoint    = load_checkpoint(checkpoint_path)
    completed_pois = set(checkpoint['completed_pois'])
    skipped_pois   = set(checkpoint.get('skipped_pois', []))
    error_pois     = set(checkpoint.get('error_pois', []))
    model_stats    = checkpoint['model_stats']

    # Always write checkpoint at startup so the file exists from the very beginning
    save_checkpoint(checkpoint_path, {
        'completed_pois': list(completed_pois),
        'skipped_pois':   list(skipped_pois),
        'error_pois':     list(error_pois),
        'model_stats':    model_stats,
    })
    print("✓ Checkpoint file ready")

    # ── Discover POI files ──────────────────────────────────────────────────────
    poi_files = sorted(glob.glob(os.path.join(POI_DIR, "*_features.parquet")))
    print(f"Found {len(poi_files)} POI files")

    # Skip already-processed POIs (success + skipped + error)
    already_processed = completed_pois | skipped_pois | error_pois
    poi_files_remaining = [
        f for f in poi_files
        if os.path.basename(f).replace("_features.parquet", "") not in already_processed
    ]
    print(f"Remaining POIs to process: {len(poi_files_remaining)}")

    if len(already_processed) > 0 and len(poi_files) > 0:
        pct = len(already_processed) / len(poi_files) * 100
        print(f"Progress: {pct:.1f}% processed  "
              f"(✓{len(completed_pois)} success | "
              f"⚠{len(skipped_pois)} skipped | "
              f"✗{len(error_pois)} error)")

    # ── Train ───────────────────────────────────────────────────────────────────
    if len(poi_files_remaining) == 0:
        print("\n✓ All POIs already processed!")
    else:
        device   = get_available_device()
        print(f"Using device: {device}")

        n_workers = N_WORKERS if N_WORKERS is not None else cpu_count()
        print(f"Using {n_workers} parallel workers")

        est_hours = (len(poi_files_remaining) * 2.0) / (n_workers * 3600)
        print(f"⏱  Estimated time: ~{est_hours:.1f} hours (rough estimate)\n")
        print("=" * 80)
        print("TRAINING INDIVIDUAL MODELS FOR EACH POI (MULTIPROCESSING)")
        print("=" * 80)

        task_args = [
            (poi_file, device, FEATURE_COLS, TARGET_COL, MODEL_DIR, PREDICTIONS_DIR, GEO_BIN)
            for poi_file in poi_files_remaining
        ]

        successful_count  = 0
        skipped_count     = 0
        error_count       = 0
        processed_counter = 0   # counts ALL results (success + skip + error)
        checkpoint_counter = 0  # resets after each save
        start_training_time = time.time()

        with Pool(processes=n_workers) as pool:
            for result in tqdm(pool.imap_unordered(train_single_poi, task_args),
                               total=len(poi_files_remaining),
                               desc="Training models"):

                processed_counter  += 1
                checkpoint_counter += 1

                if result['status'] == 'success':
                    stat_entry = {k: result[k] for k in
                                  ('poi_id', 'n_records', 'n_train', 'n_test',
                                   'test_mae', 'test_rmse', 'test_r2',
                                   'training_time', 'stratify_bins', 'model_path',
                                   'predictions_path')}
                    model_stats.append(stat_entry)
                    completed_pois.add(result['poi_id'])
                    successful_count += 1

                elif result['status'] == 'skipped':
                    skipped_pois.add(result['poi_id'])
                    skipped_count += 1
                    if skipped_count <= 10:
                        tqdm.write(f"⚠ POI {result['poi_id']}: {result['reason']}")
                    elif skipped_count == 11:
                        tqdm.write("⚠ (suppressing further skip messages…)")

                elif result['status'] == 'error':
                    error_pois.add(result['poi_id'])
                    error_count += 1
                    if error_count <= 10:
                        tqdm.write(f"✗ POI {result['poi_id']}: {result['reason']}")
                    elif error_count == 11:
                        tqdm.write("✗ (suppressing further error messages…)")

                # ── Periodic checkpoint (based on ALL processed tasks) ──────────
                if checkpoint_counter >= CHECKPOINT_INTERVAL:
                    save_checkpoint(checkpoint_path, {
                        'completed_pois': list(completed_pois),
                        'skipped_pois':   list(skipped_pois),
                        'error_pois':     list(error_pois),
                        'model_stats':    model_stats,
                    })
                    checkpoint_counter = 0

                    elapsed = time.time() - start_training_time
                    rate    = processed_counter / elapsed if elapsed > 0 else 0
                    eta_s   = (len(poi_files_remaining) - processed_counter) / rate if rate > 0 else 0
                    tqdm.write(
                        f"✓ Checkpoint saved — "
                        f"✓{len(completed_pois)} ⚠{len(skipped_pois)} ✗{len(error_pois)} | "
                        f"Rate: {rate:.1f} POIs/s | ETA: ~{eta_s/3600:.1f}h"
                    )

        # ── Final checkpoint (always saved, no condition) ───────────────────────
        save_checkpoint(checkpoint_path, {
            'completed_pois': list(completed_pois),
            'skipped_pois':   list(skipped_pois),
            'error_pois':     list(error_pois),
            'model_stats':    model_stats,
        })
        print("✓ Final checkpoint saved")

        print(f"\n{'='*80}")
        print("TRAINING COMPLETE")
        print(f"  Successfully trained : {successful_count}")
        print(f"  Skipped              : {skipped_count}")
        print(f"  Errors               : {error_count}")
        print(f"  Total in checkpoint  : {len(model_stats)}")
        print(f"{'='*80}")

    # ── Summary statistics ──────────────────────────────────────────────────────
    stats_df = pd.DataFrame(model_stats)

    if len(stats_df) > 0:
        print("\n" + "=" * 80)
        print("MODEL STATISTICS SUMMARY")
        print("=" * 80)
        print(f"\nTotal models trained: {len(stats_df)}")
        print(f"\nAverage performance:")
        print(f"  MAE:  {stats_df['test_mae'].mean():.4f} ± {stats_df['test_mae'].std():.4f}")
        print(f"  RMSE: {stats_df['test_rmse'].mean():.4f} ± {stats_df['test_rmse'].std():.4f}")
        print(f"  R²:   {stats_df['test_r2'].mean():.4f} ± {stats_df['test_r2'].std():.4f}")

        stratified     = stats_df[stats_df['stratify_bins'] > 0]
        non_stratified = stats_df[stats_df['stratify_bins'] == 0]
        print(f"\nStratification summary:")
        print(f"  Stratified    : {len(stratified)} ({len(stratified)/len(stats_df)*100:.1f}%)")
        print(f"  Non-stratified: {len(non_stratified)} ({len(non_stratified)/len(stats_df)*100:.1f}%)")

        print(f"\nTotal training time  : {stats_df['training_time'].sum():.1f}s")
        print(f"Avg time per model   : {stats_df['training_time'].mean():.2f}s")

        print("\n" + "-" * 60)
        print("Top 5 models by R²:")
        print(stats_df.nlargest(5, 'test_r2')[
            ['poi_id', 'n_records', 'test_mae', 'test_rmse', 'test_r2']
        ].to_string(index=False))

        print("\n" + "-" * 60)
        print("Bottom 5 models by R²:")
        print(stats_df.nsmallest(5, 'test_r2')[
            ['poi_id', 'n_records', 'test_mae', 'test_rmse', 'test_r2']
        ].to_string(index=False))

        stats_csv = os.path.join(MODEL_DIR, "model_statistics.csv")
        stats_df.to_csv(stats_csv, index=False)
        print(f"\n✓ Statistics saved to: {stats_csv}")

    else:
        print("\n⚠ No models were successfully trained")
