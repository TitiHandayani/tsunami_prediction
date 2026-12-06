#!/usr/bin/env python
"""
CSV File Watcher - Monitor prediction CSV file and trigger SHP generation pipeline

Watches the predictions CSV file for changes and automatically runs
calculateWarningZones4Simulation.py to generate warning zone shapefiles.
"""

import os
import sys
import time
import subprocess
import argparse
import requests
from datetime import datetime
from pathlib import Path

# Get script directory and project root for path resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

def resolve_path(path):
    """Resolve path relative to project root if not absolute"""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))

# Try to use watchdog for efficient file monitoring
try:
    from watchdog.observers import Observer
    from watchdog.events import FileSystemEventHandler
    WATCHDOG_AVAILABLE = True
except ImportError:
    WATCHDOG_AVAILABLE = False
    print("Note: 'watchdog' library not found. Using polling mode.")
    print("Install with: pip install watchdog")
    print()


class PredictionFileHandler(FileSystemEventHandler):
    """Handle file system events for prediction CSV"""
    
    def __init__(self, csv_file, pipeline_script, cfp_file, warningzones_file, debounce_seconds=5, event_id=None,
                 upload_enabled=False, api_base_url="http://localhost:5000", upload_overwrite=True):
        self.csv_file = Path(csv_file).resolve()
        self.pipeline_script = pipeline_script
        self.cfp_file = cfp_file
        self.warningzones_file = warningzones_file
        self.debounce_seconds = debounce_seconds
        self.last_triggered = 0
        self.waiting = False
        self.event_id = event_id
        self.upload_enabled = upload_enabled
        self.api_base_url = api_base_url
        self.upload_overwrite = upload_overwrite
        
    def on_created(self, event):
        """Called when a file is created"""
        if event.is_directory:
            return
        
        # Check if it's our target file
        if Path(event.src_path).resolve() == self.csv_file:
            current_time = time.time()
            
            # Debounce: avoid triggering multiple times
            if current_time - self.last_triggered < self.debounce_seconds:
                if not self.waiting:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] File created, waiting for initial writes to complete...")
                    self.waiting = True
                return
            
            self.waiting = False
            self.last_triggered = current_time
            
            print(f"\n{'='*80}")
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] CSV FILE CREATED")
            print(f"{'='*80}")
            print(f"File: {self.csv_file.name}")
            
            # Wait a bit more to ensure file is fully written
            time.sleep(2)
            
            # Check if file has content
            if not self.csv_file.exists() or self.csv_file.stat().st_size == 0:
                print("  WARNING: File is empty. Skipping pipeline execution.")
                return
            
            # Trigger pipeline
            self.run_pipeline()
    
    def on_modified(self, event):
        """Called when a file is modified"""
        if event.is_directory:
            return
        
        # Check if it's our target file
        if Path(event.src_path).resolve() == self.csv_file:
            current_time = time.time()
            
            # Progressive update: trigger if enough time passed since last trigger
            # This allows updates during active prediction generation
            time_since_last = current_time - self.last_triggered
            
            if time_since_last < self.debounce_seconds:
                if not self.waiting:
                    print(f"[{datetime.now().strftime('%H:%M:%S')}] File modified, will trigger in {self.debounce_seconds - time_since_last:.1f}s...")
                    self.waiting = True
                return
            
            self.waiting = False
            self.last_triggered = current_time
            
            print(f"\n{'='*80}")
            print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] CSV FILE UPDATED - PROGRESSIVE UPDATE")
            print(f"{'='*80}")
            print(f"File: {self.csv_file.name}")
            print(f"Time since last update: {time_since_last:.1f}s")
            
            # Wait a moment to ensure batch write is complete
            time.sleep(2)
            
            # Check if file has content
            if not self.csv_file.exists() or self.csv_file.stat().st_size == 0:
                print("  WARNING: File is empty or doesn't exist. Skipping pipeline execution.")
                return
            
            # Trigger pipeline
            self.run_pipeline()
    
    def ensure_geojson_exists(self, output_dir, event_id):
        """Ensure GeoJSON file exists; generate from shapefile if missing"""
        if not event_id:
            return
        
        shp_file = os.path.join(output_dir, f"{event_id}_wz.shp")
        geojson_file = os.path.join(output_dir, f"{event_id}_wz.geojson")
        
        # Check if shapefile exists but GeoJSON doesn't
        if os.path.exists(shp_file) and not os.path.exists(geojson_file):
            print(f"\n{'-'*80}")
            print(f"Shapefile found but GeoJSON missing - generating now...")
            print(f"Source: {shp_file}")
            print(f"Target: {geojson_file}")
            
            try:
                cmd = f'ogr2ogr -f GeoJSON -t_srs EPSG:4326 "{geojson_file}" "{shp_file}"'
                result = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30)
                
                if result.returncode == 0 and os.path.exists(geojson_file):
                    size = os.path.getsize(geojson_file)
                    print(f"  OK: GeoJSON generated successfully ({size:,} bytes)")
                else:
                    print(f"  ERROR: GeoJSON generation failed (return code: {result.returncode})")
                    if result.stderr:
                        print(f"  Error: {result.stderr}")
            except subprocess.TimeoutExpired:
                print(f"  ERROR: GeoJSON generation timed out")
            except Exception as e:
                print(f"  ERROR: Error generating GeoJSON: {e}")
            
            print(f"{'-'*80}")
    
    def upload_generated_files(self, output_dir, event_id):
        """Upload generated files to the API"""
        if not self.upload_enabled:
            return
        
        print(f"\n{'-'*80}")
        print(f"Uploading files to API...")
        print(f"API URL: {self.api_base_url}")
        print(f"Event ID: {event_id}")
        
        # Define files to upload
        file_patterns = [
            f"{event_id}_wz.geojson",
            f"{event_id}_wz.shp",
            f"{event_id}_wz.shx",
            f"{event_id}_wz.dbf",
            f"{event_id}_wz.prj"
        ]
        
        # Collect files that exist
        files_to_upload = []
        missing_files = []
        
        for pattern in file_patterns:
            file_path = os.path.join(output_dir, pattern)
            if os.path.exists(file_path):
                files_to_upload.append(file_path)
                print(f"  Found: {pattern}")
            else:
                missing_files.append(pattern)
        
        if missing_files:
            print(f"  Warning: Missing files: {', '.join(missing_files)}")
        
        if not files_to_upload:
            print(f"  ERROR: No files found to upload")
            return
        
        try:
            # Prepare upload request
            url = f"{self.api_base_url}/api/external/tsunami/upload"
            
            # Open files for upload
            files = []
            file_handles = []
            
            for file_path in files_to_upload:
                fh = open(file_path, 'rb')
                file_handles.append(fh)
                files.append(('files', fh))
            
            # Form data
            data = {
                'event_id': event_id,
                'overwrite': 'true' if self.upload_overwrite else 'false'
            }
            
            # Make request
            response = requests.post(url, files=files, data=data, timeout=30)
            
            # Close file handles
            for fh in file_handles:
                fh.close()
            
            # Check response
            if response.status_code in [200, 201]:  # 200 OK, 201 Created
                print(f"  OK: Upload successful")
                print(f"  Response: {response.json().get('message', 'OK')}")
            else:
                print(f"  ERROR: Upload failed (HTTP {response.status_code})")
                print(f"  Response: {response.text}")
        
        except requests.exceptions.ConnectionError:
            print(f"  ERROR: Upload failed: Cannot connect to API server at {self.api_base_url}")
            print(f"  Ensure the API server is running.")
        except requests.exceptions.Timeout:
            print(f"  ERROR: Upload failed: Request timed out")
        except Exception as e:
            print(f"  ERROR: Upload failed: {str(e)}")
        
        print(f"{'-'*80}")
    
    def run_pipeline(self):
        """Execute the SHP generation pipeline"""
        print(f"\nTriggering pipeline: {self.pipeline_script}")
        
        cmd = [
            sys.executable,
            self.pipeline_script,
            "--poifileToMerge", str(self.csv_file),
            "--forecastpoints", self.cfp_file,
            "--warningzones", self.warningzones_file
        ]
        
        # Add event_id if provided
        if self.event_id:
            cmd.extend(["--event_id", self.event_id])
            print(f"Output will be named: {self.event_id}_wz.shp")
        
        print(f"Command: {' '.join(cmd)}\n")
        print(f"{'-'*80}")
        
        start_time = time.time()
        
        try:
            result = subprocess.run(cmd, capture_output=True, text=True)
            
            elapsed = time.time() - start_time
            
            if result.returncode == 0:
                print(f"{'-'*80}")
                print(f"OK: Pipeline completed successfully in {elapsed:.1f}s")
                if result.stdout:
                    print(f"\nOutput:\n{result.stdout}")
                
                # Ensure GeoJSON exists after pipeline completes
                if self.event_id:
                    output_dir = os.path.dirname(str(self.csv_file))
                    self.ensure_geojson_exists(output_dir, self.event_id)
                    
                    # Upload files if enabled
                    self.upload_generated_files(output_dir, self.event_id)
            else:
                print(f"{'-'*80}")
                print(f"ERROR: Pipeline failed (exit code: {result.returncode})")
                if result.stderr:
                    print(f"\nError:\n{result.stderr}")
                if result.stdout:
                    print(f"\nOutput:\n{result.stdout}")
            
            print(f"{'='*80}\n")
            print(f"Watching for changes... (Press Ctrl+C to stop)")
            
        except Exception as e:
            print(f"ERROR: Error running pipeline: {e}")
            print(f"{'='*80}\n")


def watch_with_watchdog(csv_file, pipeline_script, cfp_file, warningzones_file, debounce, event_id=None,
                        upload_enabled=False, api_base_url="http://localhost:5000", upload_overwrite=True):
    """Watch file using watchdog library"""
    csv_path = Path(csv_file).resolve()
    watch_dir = csv_path.parent
    
    event_handler = PredictionFileHandler(
        csv_file, pipeline_script, cfp_file, warningzones_file, debounce, event_id,
        upload_enabled, api_base_url, upload_overwrite
    )
    
    observer = Observer()
    observer.schedule(event_handler, str(watch_dir), recursive=False)
    observer.start()
    
    print(f"{'='*80}")
    print(f"CSV FILE WATCHER (Watchdog Mode)")
    print(f"{'='*80}")
    print(f"Watching: {csv_path}")
    print(f"Pipeline: {pipeline_script}")
    print(f"Debounce: {debounce}s")
    if event_id:
        print(f"Event ID: {event_id}")
    if upload_enabled:
        print(f"Upload: Enabled ({api_base_url})")
    print(f"{'='*80}\n")
    print(f"Waiting for changes... (Press Ctrl+C to stop)\n")
    
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print(f"\n\nStopping file watcher...")
        observer.stop()
    
    observer.join()


def watch_with_polling(csv_file, pipeline_script, cfp_file, warningzones_file, debounce, interval=2, event_id=None,
                       upload_enabled=False, api_base_url="http://localhost:5000", upload_overwrite=True):
    """Watch file using simple polling (fallback if watchdog not available)"""
    csv_path = Path(csv_file).resolve()
    
    if not csv_path.exists():
        print(f"Warning: File does not exist yet: {csv_path}")
        print(f"Will start watching once it's created.\n")
    
    last_mtime = csv_path.stat().st_mtime if csv_path.exists() else 0
    last_size = csv_path.stat().st_size if csv_path.exists() else 0
    last_triggered = 0
    
    print(f"{'='*80}")
    print(f"CSV FILE WATCHER (Polling Mode)")
    print(f"{'='*80}")
    print(f"Watching: {csv_path}")
    print(f"Pipeline: {pipeline_script}")
    print(f"Check interval: {interval}s")
    print(f"Debounce: {debounce}s")
    if event_id:
        print(f"Event ID: {event_id}")
    if upload_enabled:
        print(f"Upload: Enabled ({api_base_url})")
    print(f"{'='*80}\n")
    print(f"Waiting for changes... (Press Ctrl+C to stop)\n")
    
    handler = PredictionFileHandler(
        csv_file, pipeline_script, cfp_file, warningzones_file, debounce, event_id,
        upload_enabled, api_base_url, upload_overwrite
    )
    
    try:
        while True:
            time.sleep(interval)
            
            if not csv_path.exists():
                continue
            
            current_mtime = csv_path.stat().st_mtime
            current_size = csv_path.stat().st_size
            
            # Check if file was modified
            if current_mtime > last_mtime or current_size != last_size:
                current_time = time.time()
                
                # Debounce
                if current_time - last_triggered >= debounce:
                    last_triggered = current_time
                    last_mtime = current_mtime
                    last_size = current_size
                    
                    print(f"\n{'='*80}")
                    print(f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] CSV FILE UPDATED")
                    print(f"{'='*80}")
                    print(f"File: {csv_path.name}")
                    print(f"Size: {current_size:,} bytes")
                    
                    # Wait to ensure file is fully written
                    time.sleep(2)
                    
                    # Trigger pipeline
                    handler.run_pipeline()
    
    except KeyboardInterrupt:
        print(f"\n\nStopping file watcher...")


def main():
    parser = argparse.ArgumentParser(
        description='Watch prediction CSV file and trigger SHP generation pipeline'
    )
    parser.add_argument('--csv', '-c', type=str, 
                        default='output/predictions_from_quakelink.csv',
                        help='CSV file to watch')
    parser.add_argument('--pipeline', '-p', type=str,
                        default='calculateWarningZones4Simulation.py',
                        help='Pipeline script to execute')
    parser.add_argument('--cfp', type=str, default='data/cfp.csv',
                        help='Forecast points CSV file')
    parser.add_argument('--warningzones', '-wz', type=str, 
                        default='shapefiles/IO_DIST_BOX.shp',
                        help='Warning zones shapefile')
    parser.add_argument('--debounce', '-d', type=float, default=5.0,
                        help='Debounce time in seconds (default: 5)')
    parser.add_argument('--interval', '-i', type=float, default=2.0,
                        help='Polling interval in seconds (default: 2, only for polling mode)')
    parser.add_argument('--polling', action='store_true',
                        help='Force polling mode even if watchdog is available')
    parser.add_argument('--event_id', '-e', type=str, default=None,
                        help='Event ID for output shapefile naming (optional)')
    parser.add_argument('--upload-enabled', action='store_true',
                        help='Enable automatic file upload to API after pipeline completes')
    parser.add_argument('--api-base-url', type=str, default='http://localhost:5000',
                        help='Base URL for API server (default: http://localhost:5000)')
    parser.add_argument('--upload-overwrite', type=bool, default=True,
                        help='Overwrite existing files on upload (default: True)')
    parser.add_argument('--log-file', type=str, default=None,
                        help='Log file path for output (optional)')
    
    args = parser.parse_args()
    
    # Redirect stdout/stderr to log file if specified
    if args.log_file:
        log_file = open(args.log_file, 'w', buffering=1)  # Line buffering
        sys.stdout = log_file
        sys.stderr = log_file
    
    # Resolve all paths relative to project root
    args.csv = resolve_path(args.csv)
    args.cfp = resolve_path(args.cfp)
    args.warningzones = resolve_path(args.warningzones)
    if not os.path.isabs(args.pipeline):
        args.pipeline = os.path.join(SCRIPT_DIR, args.pipeline)
    
    # Validate files
    if not os.path.exists(args.pipeline):
        print(f"Error: Pipeline script not found: {args.pipeline}")
        sys.exit(1)
    
    if not os.path.exists(args.cfp):
        print(f"Error: CFP file not found: {args.cfp}")
        sys.exit(1)
    
    if not os.path.exists(args.warningzones):
        print(f"Error: Warning zones file not found: {args.warningzones}")
        sys.exit(1)
    
    # Choose watching method
    if WATCHDOG_AVAILABLE and not args.polling:
        watch_with_watchdog(
            args.csv, args.pipeline, args.cfp, args.warningzones, args.debounce, args.event_id,
            args.upload_enabled, args.api_base_url, args.upload_overwrite
        )
    else:
        watch_with_polling(
            args.csv, args.pipeline, args.cfp, args.warningzones, 
            args.debounce, args.interval, args.event_id,
            args.upload_enabled, args.api_base_url, args.upload_overwrite
        )


if __name__ == "__main__":
    main()
