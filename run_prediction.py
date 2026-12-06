#!/usr/bin/env python
"""
QuakeLink Event Predictor - Fetch earthquake data from QuakeLink and run tsunami predictions
"""

from urllib import response

import requests
import xml.etree.ElementTree as ET
import subprocess
import sys
import json
import argparse
import warnings
import os
from datetime import datetime
import json
from shapely.geometry import Point, Polygon

PARENT_DIR = ("./")
# load polygon hasil sebelumnya
with open(f"{PARENT_DIR}region_polygons_concave.json") as f:
    region_polygons_raw = json.load(f)

# convert ke shapely
region_polygons = {
    int(region): Polygon(coords)
    for region, coords in region_polygons_raw.items()
}
# Suppress SSL warnings when using verify=False
warnings.filterwarnings('ignore', message='Unverified HTTPS request')
try:
    import urllib3
    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
except ImportError:
    pass

# Get project root (script is now at root level)
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(PROJECT_ROOT, 'scripts')

def resolve_path(path):
    """Resolve path relative to project root if not absolute"""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))

# Region mapping based on location
REGION_MAP = {
    "NS": 1,   # North Sulawesi
    "EM": 2,   # East Molucca
    "WM": 3,   # West Molucca
    "MI": 4,   # Manokwari
    "NP": 5,   # North Papua
    "SM": 6,   # Seram
    "SS": 7,   # South Seram
    "WR": 8,   # Wetar
    "TR": 9,   # Timor
    "FS": 10,  # Flores
    "MR": 11,  # Makassar
    "TO": 12,  # Tolo
    "SU": 13,  # Sulu
    "PK": 14,  # Palu-Koro
    "SZ": 15,  # Sunda Zone
}

# Approximate region boundaries (lat, lon ranges)
# These are simplified - adjust based on actual region definitions
# REGION_BOUNDARIES = {
#     "SZ": {"lat": (-12, 5), "lon": (95, 120)},     # Sunda Zone
#     "NS": {"lat": (0, 4), "lon": (121, 128)},      # North Sulawesi
#     "EM": {"lat": (-1, 2), "lon": (127, 132)},     # East Molucca
#     "WM": {"lat": (-1, 3), "lon": (125, 128)},     # West Molucca
#     "MI": {"lat": (-2, 0), "lon": (132, 136)},     # Manokwari
#     "NP": {"lat": (-4, 0), "lon": (133, 141)},     # North Papua
#     "SM": {"lat": (-4, -1), "lon": (128, 132)},    # Seram
#     "SS": {"lat": (-5, -3), "lon": (128, 131)},    # South Seram
#     "WR": {"lat": (-9, -7), "lon": (125, 130)},    # Wetar
#     "TR": {"lat": (-10, -8), "lon": (123, 128)},   # Timor
#     "FS": {"lat": (-9, -7), "lon": (118, 124)},    # Flores
#     "MR": {"lat": (-6, -2), "lon": (118, 122)},    # Makassar
#     "TO": {"lat": (-3, -1), "lon": (120, 123)},    # Tolo
#     "SU": {"lat": (4, 8), "lon": (117, 122)},      # Sulu
#     "PK": {"lat": (-2, 1), "lon": (119, 121)},     # Palu-Koro
# }


def get_region_with_nearest(lon, lat, region_polygons=region_polygons):
    point = Point(lon, lat)

    nearest_region = None
    min_dist = float("inf")

    for region, polygon in region_polygons.items():

        # 🔥 prioritas: kalau masuk polygon
        if polygon.intersects(point):
            return region

        # 🔍 hitung jarak
        dist = polygon.distance(point)

        if dist < min_dist:
            min_dist = dist
            nearest_region = region

    return nearest_region


def fetch_quakelink_event(event_id, base_url="http://172.19.0.251/api/quakelink/events/"):
    """
    Fetch earthquake event data from QuakeLink
    
    Args:
        event_id: Event ID (e.g., 'bmg2026gkek')
        base_url: Base URL for QuakeLink query
    
    Returns:
        XML content (bytes) of the event data
    """
    url = f"{base_url}{event_id}"
    # url = f"{base_url}?id={event_id}"
    print(f"Fetching event from: {url}")
    
    try:
        # Use verify=False to bypass SSL verification issues
        response = requests.get(url, timeout=30, verify=False)
        response.raise_for_status()
        return response.content  # Return bytes for XML parsing
    except requests.exceptions.RequestException as e:
        print(f"Error fetching event: {e}")
        print(f"\nTroubleshooting tips:")
        print(f"  1. Check internet connection")
        print(f"  2. Verify event ID is correct: {event_id}")
        print(f"  3. Try accessing URL in browser: {url}")
        sys.exit(1)


def parse_quakeml(xml_data):
    """
    Parse QuakeML/SeisComp3 XML data
    
    Returns:
        dict with keys: latitude, longitude, depth, magnitude, dip, strike, rake
    """
    # Parse XML with namespace handling
    # ns = {'sc': 'http://geofon.gfz-potsdam.de/ns/seiscomp3-schema/0.13'}
    # root = ET.fromstring(xml_data)
            # Parse XML response (SeisComP format)
    root = ET.fromstring(xml_data)
    # Strip namespaces for easier parsing
    for elem in root.iter():
        if '}' in elem.tag:
            elem.tag = elem.tag.split('}')[1]
        
    event_data = {}
    
    # Extract origin data (epicenter, depth)
    origin = root.find('.//origin')
    if origin is not None:
        lat_elem = origin.find('.//latitude/value')
        lon_elem = origin.find('.//longitude/value')
        depth_elem = origin.find('.//depth/value')
        
        if lat_elem is not None:
            event_data['latitude'] = float(lat_elem.text)
        if lon_elem is not None:
            event_data['longitude'] = float(lon_elem.text)
        if depth_elem is not None:
            # Depth in QuakeML is typically in meters, convert to km
            depth_km = float(depth_elem.text) / 1000.0 if float(depth_elem.text) > 1000 else float(depth_elem.text)
            event_data['depth'] = depth_km
    
    # Extract magnitude
    magnitude = root.find('.//origin/magnitude')
    if magnitude is not None:
        mag_elem = magnitude.find('.//magnitude/value')
        if mag_elem is not None:
            event_data['magnitude'] = float(mag_elem.text)
    
    # Extract focal mechanism (moment tensor)
    focal_mech = root.find('.//focalMechanism')
    if focal_mech is not None:
        # Try to find nodal planes
        nodal_planes = focal_mech.find('.//nodalPlanes')
        if nodal_planes is not None:
            # Get first nodal plane
            plane1 = nodal_planes.find('.//nodalPlane1')
            if plane1 is not None:
                strike_elem = plane1.find('.//strike/value')
                dip_elem = plane1.find('.//dip/value')
                rake_elem = plane1.find('.//rake/value')
                
                if strike_elem is not None:
                    event_data['strike'] = float(strike_elem.text)
                if dip_elem is not None:
                    event_data['dip'] = float(dip_elem.text)
                if rake_elem is not None:
                    event_data['rake'] = float(rake_elem.text)
    
    return event_data


# def determine_region(latitude, longitude):
#     """
#     Determine region code based on coordinates
    
#     Args:
#         latitude: Event latitude
#         longitude: Event longitude
    
#     Returns:
#         int: Region number (1-15)
#     """
#     # Check each region boundary
#     for region_code, bounds in REGION_BOUNDARIES.items():
#         if (bounds['lat'][0] <= latitude <= bounds['lat'][1] and
#             bounds['lon'][0] <= longitude <= bounds['lon'][1]):
#             print(f"  → Matched region: {region_code} (region number: {REGION_MAP[region_code]})")
#             return REGION_MAP[region_code]
    
#     # Default to Sunda Zone if no match
#     print(f"  → No exact match found. Defaulting to Sunda Zone (SZ, region 15)")
#     return REGION_MAP['SZ']


def validate_event_data(event_data):
    """
    Validate that all required fields are present
    
    Returns:
        tuple: (is_valid, missing_fields)
    """
    required_fields = ['latitude', 'longitude', 'depth', 'magnitude']
    missing = [f for f in required_fields if f not in event_data]
    
    # Check for focal mechanism (optional but recommended)
    focal_fields = ['dip', 'strike', 'rake']
    missing_focal = [f for f in focal_fields if f not in event_data]
    
    return len(missing) == 0, missing, missing_focal


def run_prediction(event_data, region, output="predictions_from_quakelink.csv", 
                   cluster_size=1.0, threshold=0.1, workers=None,
                   model_path="model_cls_xgb", simulate=False):
    """
    Run the clustered prediction script with event data
    
    Args:
        event_data: dict with earthquake parameters
        region: int - region number
        output: str - output CSV file
        cluster_size: float - distance cluster size in degrees
        threshold: float - minimum prediction threshold
        workers: int - number of worker ses
        model_path: str - path to model directory
        simulate: bool - use simulation mode (random predictions)
    
    Returns:
        int: Exit code from prediction script
    """
    # Prepare parameters
    epicenter_coords = (
        event_data['longitude'],
        event_data['latitude'],
        event_data['depth'],
        region
    )
    
    magnitude = event_data['magnitude']
    
    # Use focal mechanism if available, otherwise use default values
    if 'dip' in event_data and 'strike' in event_data and 'rake' in event_data:
        moment_tensor = (
            event_data['dip'],
            event_data['strike'],
            event_data['rake']
        )
        print(f"  Using focal mechanism: dip={event_data['dip']}, strike={event_data['strike']}, rake={event_data['rake']}")
    else:
        # Default values for thrust fault (common in subduction zones)
        moment_tensor = (45, 90, 45)
        print(f"  ⚠ No focal mechanism found. Using default thrust values: dip=45, strike=90, rake=45")
    
    # Build command
    cmd = [
        sys.executable,
        os.path.join(SCRIPTS_DIR, "predict_clustered.py"),
        "-c", str(epicenter_coords),
        "-m", str(magnitude),
        "-mt", str(moment_tensor),
        "-p", model_path,
        "-o", output,
        "-cs", str(cluster_size),
        "-t", str(threshold)
    ]
    
    if workers:
        cmd.extend(["-w", str(workers)])
    
    if simulate:
        cmd.append("-s")
    
    print(f"\n{'='*80}")
    print(f"RUNNING PREDICTION")
    print(f"{'='*80}")
    print(f"Command: {' '.join(cmd)}")
    print(f"{'='*80}\n")
    
    # Run the prediction
    result = subprocess.run(cmd)
    
    return result.returncode


def kill_existing_watchers():
    """
    Kill any existing watch_predictions.py processes
    
    Returns:
        int: Number of processes killed
    """
    import platform
    killed_count = 0
    
    try:
        if platform.system() == 'Windows':
            # Windows: use tasklist to find and taskkill to terminate
            # Get list of Python processes running watch_predictions.py
            result = subprocess.run(
                ['tasklist', '/FI', 'IMAGENAME eq python.exe', '/FO', 'CSV', '/NH'],
                capture_output=True,
                text=True,
                timeout=5
            )
            
            if result.returncode == 0:
                # Parse output to find PIDs
                import csv
                import io
                reader = csv.reader(io.StringIO(result.stdout))
                pids_to_check = []
                
                for row in reader:
                    if row and len(row) >= 2:
                        try:
                            pid = int(row[1].strip('"'))
                            pids_to_check.append(pid)
                        except (ValueError, IndexError):
                            continue
                
                # Check each PID's command line for watch_predictions
                for pid in pids_to_check:
                    try:
                        cmd_result = subprocess.run(
                            ['wmic', 'process', 'where', f'ProcessId={pid}', 'get', 'CommandLine', '/FORMAT:LIST'],
                            capture_output=True,
                            text=True,
                            timeout=2
                        )
                        
                        if 'watch_predictions' in cmd_result.stdout:
                            # Kill this process
                            kill_result = subprocess.run(
                                ['taskkill', '/F', '/PID', str(pid)],
                                capture_output=True,
                                timeout=5
                            )
                            if kill_result.returncode == 0:
                                killed_count += 1
                                print(f"  ✓ Killed existing watch process (PID: {pid})")
                    except (subprocess.TimeoutExpired, Exception):
                        continue
        else:
            # Unix-like systems: use pkill
            result = subprocess.run(
                ['pkill', '-f', 'watch_predictions.py'],
                capture_output=True,
                timeout=5
            )
            if result.returncode == 0:
                killed_count = 1  # pkill doesn't return count
                print(f"  ✓ Killed existing watch process(es)")
    
    except Exception as e:
        print(f"  ⚠ Warning: Could not check for existing watchers: {e}")
    
    return killed_count


def start_watchdog(csv_file, pipeline_script='scripts/calculateWarningZones4Simulation.py',
                   cfp_file='cfp.csv', warningzones_file='IO_DIST_BOX.shp', event_id=None,
                   upload_enabled=False, api_base_url='http://localhost:5000', upload_overwrite=True, source_type='_'):
    """
    Start file watcher in background process using subprocess
    
    Returns:
        Popen: Background watchdog process
    """
    cmd = [
        sys.executable,
        os.path.join(SCRIPTS_DIR, 'watch_predictions.py'),
        '--csv', csv_file,
        '--pipeline', pipeline_script,
        '--cfp', cfp_file,
        '--source-type', source_type,
        '--warningzones', warningzones_file,
        '--polling',  # Use polling mode for progressive updates during prediction generation
        '--interval', '10',  # Check every 10 seconds
        '--debounce', '15'  # Minimum 15 seconds between updates
    ]
    print(cmd)
    
    # Add event_id if provided
    if event_id:
        cmd.extend(['--event_id', event_id])
    
    # Add upload parameters if enabled
    if upload_enabled:
        cmd.append('--upload-enabled')
        cmd.extend(['--api-base-url', api_base_url])
        if not upload_overwrite:
            cmd.extend(['--upload-overwrite', 'false'])
    
    # Start watchdog as detached background process
    # Using CREATE_NEW_PROCESS_GROUP on Windows to detach from parent
    import platform
    
    # Create log file path for watch process
    event_folder = os.path.dirname(csv_file)
    watch_log = os.path.join(event_folder, 'watch_process.log')
    
    # Add log file parameter to command
    cmd.extend(['--log-file', watch_log])
    
    if platform.system() == 'Windows':
        # Windows: use CREATE_NEW_PROCESS_GROUP to run independently
        # DETACHED_PROCESS = 0x00000008
        DETACHED_PROCESS = 0x00000008
        watchdog_process = subprocess.Popen(
            cmd,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    else:
        # Unix-like systems
        watchdog_process = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True
        )
    
    print(f"  Watch log: {watch_log}")
    return watchdog_process


def main():
    parser = argparse.ArgumentParser(
        description='Fetch earthquake event from QuakeLink and run tsunami predictions'
    )
    parser.add_argument('event_id', type=str, help='QuakeLink event ID (e.g., bmg2026gkek)')
    parser.add_argument('--output', '-o', type=str, default=None,
                        help='Output CSV file (default: output/{event_id}/predictions.csv)')
    parser.add_argument('--cluster_size', '-cs', type=float, default=1.0,
                        help='Distance cluster size in degrees')
    parser.add_argument('--threshold', '-t', type=float, default=0.1,
                        help='Minimum prediction threshold')
    parser.add_argument('--workers', '-w', type=int, default=None,
                        help='Number of worker processes')
    parser.add_argument('--simulate', '-s', action='store_true',
                        help='Simulation mode: generate random predictions without loading models')
    parser.add_argument('--model_path', '-p', type=str, default='/data/Model4Tsunami/model_best_n300_xgb',
                        help='Path to model directory')
    parser.add_argument('--base_url', type=str, 
                        default='http://localhost:5000/api/quakelink/eventxml/',
                        help='QuakeLink base URL')
    parser.add_argument('--focmec',"-fm", type=str, default=None,help='Focal mechanism comma separated values: strike,dip,rake (e.g., "45,45,90"). Overrides values from QuakeML if provided')
    
    # Watchdog arguments
    parser.add_argument('--watch', action='store_true',
                        help='Enable file watcher to auto-generate shapefiles when CSV updates')
    parser.add_argument('--pipeline', type=str, default='scripts/calculateWarningZones4Simulation.py',
                        help='Pipeline script for shapefile generation')
    parser.add_argument('--cfp', type=str, default='data/cfp.csv',
                        help='Forecast points CSV file for shapefile generation')
    parser.add_argument('--warningzones', '-wz', type=str, default='shapefiles/IO_DIST_BOX.shp',
                        help='Warning zones shapefile')
    
    # Upload arguments
    parser.add_argument('--upload-enabled', action='store_true',
                        help='Enable automatic file upload to API after shapefile generation')
    parser.add_argument('--api-base-url', type=str, default='http://localhost:5000',
                        help='Base URL for API server (default: http://localhost:5000)')
    parser.add_argument('--upload-overwrite', type=bool, default=True,
                        help='Overwrite existing files on upload (default: True)')
    parser.add_argument('--source-type', type=str, default='_',
                        help='Source identifier for shapefile naming (default: "_")')
    args = parser.parse_args()
    
    # Create event-specific output folder
    event_folder = resolve_path(os.path.join('output', args.event_id))
    os.makedirs(event_folder, exist_ok=True)
    
    # Set default output path if not specified
    if args.output is None:
        args.output = os.path.join(event_folder, 'predictions.csv')
    else:
        args.output = resolve_path(args.output)
    
    # Resolve other paths relative to project root
    args.cfp = resolve_path(args.cfp)
    args.warningzones = resolve_path(args.warningzones)
    args.pipeline = resolve_path(args.pipeline)
    
    print(f"\n{'='*80}")
    print(f"QUAKELINK EVENT PREDICTOR")
    print(f"{'='*80}")
    print(f"Event ID: {args.event_id}")
    print(f"Event Folder: {event_folder}")
    print(f"Timestamp: {datetime.now()}")
    print(f"{'='*80}\n")
    
    # Start watchdog if enabled
    watchdog_process = None
    if args.watch:
        # Validate watchdog dependencies
        if not os.path.exists(args.pipeline):
            print(f"⚠ Warning: Pipeline script not found: {args.pipeline}")
            print(f"   Watchdog disabled.\n")
        elif not os.path.exists(args.cfp):
            print(f"⚠ Warning: CFP file not found: {args.cfp}")
            print(f"   Watchdog disabled.\n")
        elif not os.path.exists(args.warningzones):
            print(f"⚠ Warning: Warning zones file not found: {args.warningzones}")
            print(f"   Watchdog disabled.\n")
        elif not os.path.exists(os.path.join(SCRIPTS_DIR, 'watch_predictions.py')):
            print(f"⚠ Warning: watch_predictions.py not found in scripts folder")
            print(f"   Watchdog disabled.\n")
        else:
            print(f"Starting file watcher...")
            
            # Kill any existing watch processes first
            print(f"  Checking for existing watch processes...")
            killed = kill_existing_watchers()
            if killed > 0:
                print(f"  Cleaned up {killed} existing watch process(es)")
                # Give system time to clean up
                import time
                time.sleep(1)
            else:
                print(f"  No existing watch processes found")
            
            print(f"  CSV: {args.output}")
            print(f"  Pipeline: {args.pipeline}")
            print(f"  Event ID: {args.event_id}")
            print(f"  → Shapefile will be auto-generated as: {args.event_id}_wz.shp")
            if args.upload_enabled:
                print(f"  → Upload enabled: {args.api_base_url}")
            print()
            
            watchdog_process = start_watchdog(
                args.output, args.pipeline, args.cfp, args.warningzones, args.event_id,
                args.upload_enabled, args.api_base_url, args.upload_overwrite, source_type=args.source_type
            )
            
            # Give watchdog time to initialize
            import time
            time.sleep(1)
            print(f"  ✓ File watcher started in background\n")
    
    # Step 1: Fetch event data
    print("Step 1: Fetching event data from QuakeLink...")
    xml_data = fetch_quakelink_event(args.event_id, args.base_url)
    print("  ✓ Event data fetched successfully\n")
    
    # Step 2: Parse event data
    print("Step 2: Parsing QuakeML data...")
    event_data = parse_quakeml(xml_data)
    
    print(f"  Parsed event parameters:")
    for key, value in event_data.items():
        print(f"    {key:12s}: {value}")
    
    # Step 3: Validate data
    print("\nStep 3: Validating event data...")
    is_valid, missing, missing_focal = validate_event_data(event_data)
    
    if not is_valid:
        print(f"  ✗ Missing required fields: {', '.join(missing)}")
        sys.exit(1)
    
    print(f"  ✓ All required fields present")
    
    if args.focmec:
        try:
            strike, dip, rake = map(float, args.focmec.split(','))
            event_data['strike'] = strike
            event_data['dip'] = dip
            event_data['rake'] = rake
            print(f"  ✓ Focal mechanism overridden by user input: strike={strike}, dip={dip}, rake={rake}")
            missing_focal = []  # Clear missing focal since we have user input
        except ValueError:
            print(f"  ⚠ Invalid focal mechanism format: {args.focmec}")
            print(f"    Expected format: 'strike,dip,rake' (e.g., '45,45,90')")
    elif missing_focal:
        print(f"  ⚠ Missing focal mechanism fields: {', '.join(missing_focal)}")
        print(f"    Will use default values for prediction")
    else:
        print(f"  ✓ Focal mechanism available from QuakeML data")
    
    # Step 4: Determine region
    print("\nStep 4: Determining source region...")
    # region = determine_region(event_data['latitude'], event_data['longitude'])
    region = get_region_with_nearest(event_data['latitude'], event_data['longitude'])
    print(f"  ✓ Region determined: {region}\n")
    
    # Step 5: Run prediction
    print("Step 5: Running clustered prediction...")
    # show eartquake params
    print(f"  Epicenter: ({event_data['latitude']}, {event_data['longitude']}), Region: {region}")
    print(f"  Depth: {event_data['depth']} km", f"  Magnitude: {event_data['magnitude']}")
    
    exit_code = run_prediction(
        event_data, 
        region,
        output=args.output,
        cluster_size=args.cluster_size,
        threshold=args.threshold,
        workers=args.workers,
        model_path=args.model_path,
        simulate=args.simulate
    )
    
    # Summary
    print(f"\n{'='*80}")
    if exit_code == 0:
        print(f"✓ PREDICTION COMPLETED SUCCESSFULLY")
        print(f"  Results saved to: {args.output}")
        
        if watchdog_process and watchdog_process.poll() is None:
            print(f"\n  📁 File watcher is running in background")
            print(f"     Shapefiles will be auto-generated as CSV updates")
            if args.upload_enabled:
                print(f"     Files will be uploaded to: {args.api_base_url}")
            print(f"     (Watchdog will continue even after this script exits)")
    else:
        print(f"✗ PREDICTION FAILED (exit code: {exit_code})")
    print(f"{'='*80}\n")
    
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
