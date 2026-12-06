#!/usr/bin/env python
"""
Generate GeoJSON from Shapefile - Utility Script

Converts shapefile(s) to GeoJSON format for web mapping.
Can process single files or entire directories.
"""

import os
import sys
import subprocess
import argparse
from pathlib import Path


def generate_geojson(shp_file, output_file=None, overwrite=False):
    """
    Generate GeoJSON from a shapefile
    
    Args:
        shp_file: Path to input shapefile
        output_file: Path to output GeoJSON (default: same name with .geojson extension)
        overwrite: Whether to overwrite existing GeoJSON file
    
    Returns:
        bool: True if successful, False otherwise
    """
    shp_path = Path(shp_file)
    
    if not shp_path.exists():
        print(f"✗ Error: Shapefile not found: {shp_file}")
        return False
    
    # Determine output file
    if output_file is None:
        output_file = shp_path.with_suffix('.geojson')
    else:
        output_file = Path(output_file)
    
    # Check if output exists
    if output_file.exists() and not overwrite:
        print(f"⚠ Skipping {shp_path.name}: GeoJSON already exists (use --overwrite to replace)")
        return False
    
    print(f"Converting: {shp_path.name}")
    print(f"  → {output_file.name}")
    
    try:
        # Build ogr2ogr command
        cmd = [
            'ogr2ogr',
            '-f', 'GeoJSON',
            '-t_srs', 'EPSG:4326',
            str(output_file),
            str(shp_path)
        ]
        
        # Run conversion
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=60
        )
        
        if result.returncode == 0 and output_file.exists():
            size = output_file.stat().st_size
            print(f"  ✓ Generated successfully ({size:,} bytes)")
            return True
        else:
            print(f"  ✗ Conversion failed (return code: {result.returncode})")
            if result.stderr:
                print(f"  Error: {result.stderr}")
            return False
    
    except subprocess.TimeoutExpired:
        print(f"  ✗ Conversion timed out")
        return False
    except FileNotFoundError:
        print(f"  ✗ Error: ogr2ogr not found. Please install GDAL/OGR.")
        print(f"    - Windows: Install OSGeo4W or use conda/pip")
        print(f"    - Linux: sudo apt-get install gdal-bin")
        print(f"    - Mac: brew install gdal")
        return False
    except Exception as e:
        print(f"  ✗ Error: {e}")
        return False


def process_directory(directory, pattern="*_wz.shp", overwrite=False, recursive=False):
    """
    Process all shapefiles in a directory
    
    Args:
        directory: Path to directory
        pattern: Glob pattern for shapefile names
        overwrite: Whether to overwrite existing GeoJSON files
        recursive: Process subdirectories recursively
    
    Returns:
        tuple: (success_count, fail_count)
    """
    dir_path = Path(directory)
    
    if not dir_path.exists() or not dir_path.is_dir():
        print(f"✗ Error: Directory not found: {directory}")
        return 0, 0
    
    # Find shapefiles
    if recursive:
        shp_files = list(dir_path.rglob(pattern))
    else:
        shp_files = list(dir_path.glob(pattern))
    
    if not shp_files:
        print(f"No shapefiles found matching pattern: {pattern}")
        return 0, 0
    
    print(f"Found {len(shp_files)} shapefile(s) to process\n")
    
    success = 0
    failed = 0
    
    for shp_file in shp_files:
        if generate_geojson(shp_file, overwrite=overwrite):
            success += 1
        else:
            failed += 1
        print()
    
    return success, failed


def main():
    parser = argparse.ArgumentParser(
        description='Generate GeoJSON from shapefile(s)',
        epilog='Examples:\n'
               '  python generate_geojson.py file.shp\n'
               '  python generate_geojson.py output/ --pattern "*_wz.shp"\n'
               '  python generate_geojson.py output/ --recursive --overwrite',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    parser.add_argument('input', type=str,
                        help='Input shapefile or directory')
    parser.add_argument('-o', '--output', type=str, default=None,
                        help='Output GeoJSON file (only for single file input)')
    parser.add_argument('-p', '--pattern', type=str, default='*_wz.shp',
                        help='Glob pattern for shapefiles when processing directory (default: *_wz.shp)')
    parser.add_argument('-r', '--recursive', action='store_true',
                        help='Process subdirectories recursively')
    parser.add_argument('--overwrite', action='store_true',
                        help='Overwrite existing GeoJSON files')
    
    args = parser.parse_args()
    
    input_path = Path(args.input)
    
    print(f"{'='*80}")
    print(f"GeoJSON Generator")
    print(f"{'='*80}\n")
    
    # Check if input is a file or directory
    if input_path.is_file():
        # Process single file
        success = generate_geojson(input_path, args.output, args.overwrite)
        print(f"\n{'='*80}")
        if success:
            print(f"✓ Conversion completed successfully")
        else:
            print(f"✗ Conversion failed")
        print(f"{'='*80}")
        sys.exit(0 if success else 1)
    
    elif input_path.is_dir():
        # Process directory
        success, failed = process_directory(
            input_path,
            args.pattern,
            args.overwrite,
            args.recursive
        )
        
        print(f"{'='*80}")
        print(f"Processing Complete")
        print(f"{'='*80}")
        print(f"  Success: {success}")
        print(f"  Failed:  {failed}")
        print(f"  Total:   {success + failed}")
        print(f"{'='*80}")
        
        sys.exit(0 if failed == 0 else 1)
    
    else:
        print(f"✗ Error: Input not found: {args.input}")
        sys.exit(1)


if __name__ == "__main__":
    main()
