import csv
import argparse
from collections import defaultdict
import subprocess
import numpy
import os
import sys
import re

# Get script directory and project root for path resolution
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

def resolve_path(path):
    """Resolve path relative to project root if not absolute"""
    if os.path.isabs(path):
        return path
    return os.path.normpath(os.path.join(PROJECT_ROOT, path))

def classify_wave_height(mwh):
    """
    Classify wave height into warning levels
    
    Args:
        mwh: Maximum Wave Height in meters
    
    Returns:
        str: Classification level
    """
    if mwh < 0.1:
        return "Aman"  # Safe/No Warning
    elif mwh < 0.5:
        return "Waspada"  # Advisory
    elif mwh < 3.0:
        return "Siaga"  # Watch
    else:
        return "Awas"  # Warning

####### Example for how to call script on the command line:
# python createWZSHPs.py --poifileToMerge NS_r2015_m020_004_01_mw8.20_12h_POI.txt --forecastpoints cfp.csv --warningzones IO_DIST_BOX.shp


####################### PENGATURAN INPUT FILES #######################
####### Define arguments with which script will be called. Also defines help for programm
parser = argparse.ArgumentParser(description='Combine POIs with warning segments for Simulations. Generates SHP-file and CSV-file containing mean,max,min and median for MWH in every warning zone. Output will be written to directory of this script')
parser.add_argument('--poifileToMerge',help='POI with MWH predictions. Format: CSV with Cfpno,Point_x,Point_y,predicted_mwh',required=True)
parser.add_argument('--forecastpoints', default='data/cfp.csv',help='forecast points with warningzone ID. Format CSV')
parser.add_argument('--warningzones',default='shapefiles/IO_DIST_BOX.shp',help='warning zones shp file')
parser.add_argument('--event_id', type=str, default=None, help='Event ID for output file naming (optional)')
parser.add_argument('--version', action='version', version='%(prog)s 1.0')

####### Read arguments from command line and store them in variables
args = parser.parse_args()

# Resolve paths
args.forecastpoints = resolve_path(args.forecastpoints)
args.warningzones = resolve_path(args.warningzones)
if not os.path.isabs(args.poifileToMerge):
    args.poifileToMerge = resolve_path(args.poifileToMerge)

if args.poifileToMerge:
    poidataproducts_path = args.poifileToMerge
if args.forecastpoints:
    cfpfile_path = args.forecastpoints
if args.warningzones:
    warningzones_path = args.warningzones

if os.path.isfile(poidataproducts_path):
	poidataproducts = os.path.basename(poidataproducts_path)
else:
	print('Sorry, file not found: ',poidataproducts_path)
	sys.exit()
if os.path.isfile(cfpfile_path):
        cfpfile = os.path.basename(cfpfile_path)
else:
	print('Sorry, file not found ', cfpfile_path)
	sys.exit()
if os.path.isfile(warningzones_path):
        warningzones = os.path.basename(warningzones_path)
else:
        print('Sorry, file not found ',warningzones_path)
        sys.exit()

####### Store filename (without extension) for naming new files with reference to current data product
####### Also extract the directory path to ensure outputs go to the same location
input_dir = os.path.dirname(poidataproducts_path)
if args.event_id:
    # Use event_id if provided for cleaner output naming
    productsname_base = args.event_id
else:
    # Fallback to input filename-based naming
    productsname_base = poidataproducts.replace('.','_')
    productsname_base = '_'.join(productsname_base.split('_')[:-1])

# Full path for output files (in same directory as input)
productsname = os.path.join(input_dir, productsname_base) if input_dir else productsname_base

print(f"\nOutput files will be created in: {input_dir if input_dir else 'current directory'}")
print(f"Base filename: {productsname_base}\n") 

####################### Convert input CSV to standardized format #######################
# Read the prediction CSV (format: Cfpno,Point_x,Point_y,predicted_mwh)
# and convert to format needed by this script (Cfpno,Lat,Lon,MWH(m))

poicsv = open(productsname+".csv",'w')
wr = csv.writer(poicsv)
wr.writerow(['Cfpno','Lat','Lon','MWH(m)'])

####### Read predictions CSV and write to standardized format
with open(poidataproducts_path, 'r') as dpfile:
        reader = csv.DictReader(dpfile)
        for row in reader:
                # Map prediction CSV columns to expected format
                # Cfpno stays same, Point_x->Lon, Point_y->Lat, predicted_mwh->MWH(m)
                wr.writerow([
                    row['Cfpno'],
                    row['Point_y'],  # Lat (y coordinate)
                    row['Point_x'],  # Lon (x coordinate)
                    row['predicted_mwh']  # MWH in meters
                ])

dpfile.close()
poicsv.close()

####### Merge POI.CSV with forecastpoints to obtain warning zone IDs

# Create CSV-Reader for forecastpoints file
cfp = open(cfpfile_path,'r')
cfplist = csv.reader(cfp)
# Ignore header line
next(cfplist)
# Convert to list for internal handling	
cfplist = list(cfplist)

# Create associative array for forecastpoints file
dictcfp={}
all_box_ids = set()
for line in cfplist:
	dictcfp[int(line[0])]=line

# Read all box IDs from the shapefile to ensure complete coverage in output
try:
	print("Reading Warning Zone IDs from shapefile...")
	# Use ogrinfo to get all IDs
	ogr_output = subprocess.check_output('ogrinfo -al "'+warningzones_path+'"', shell=True).decode('utf-8', errors='ignore')
	for match in re.finditer(r'EX_BOX_ID \(Real\) =\s*([0-9.]+)', ogr_output):
		try:
			val = float(match.group(1))
			all_box_ids.add(val)
		except ValueError:
			pass
	print('Found '+str(len(all_box_ids))+' Warning Zones.')
except Exception as e:
	print('Error reading shapefile IDs: '+str(e)+'. Falling back to CSV IDs.')
	for line in cfplist:
		try:
			all_box_ids.add(float(line[1]))
		except ValueError:
			pass

#### buat File CSV yang sudah digabungkan dengan ID zona peringatan untuk setiap POI.
# Create CSV-Reader for POI.CSV files
poicsv = open(productsname+".csv",'r')
poilist = csv.reader(poicsv)
next(poilist)
poilist = list(poilist)

mergedpois = open(productsname+'_mergedpois.csv','w')
mergedpoiwriter = csv.writer(mergedpois)
mergedpoiwriter.writerow(['Cfpno','Lat','Lon','MWH','Ex_box_id'])

# Merge POI.txt with warning zone ID from forcastpoints file
for poi_row in poilist:
	if poi_row:
		if int(poi_row[0]) in dictcfp:
			Ex_box_id = [dictcfp[int(poi_row[0])][1]]
			mergedrow = poi_row+Ex_box_id
			mergedpoiwriter.writerow(mergedrow)

poicsv.close()
cfp.close()
mergedpois.close()


####### Calculate group statistics for warning segments
mergedpois = open(productsname+'_mergedpois.csv','r')
mergedpoireader = csv.reader(mergedpois)

# dictionary for storing MWH per Warning Zone
dataMWH = defaultdict(list)
# open the csv file and iterate over its rows. 
# ignore header line
next(mergedpoireader)
for row in mergedpoireader:
	# skip empty rows
	if not row:
		continue
	
	# unpack the columns into local variables
	Cfpno, Lat, Lon, MWH, Ex_box_id = row
	# for each warning zone, add the MWH to the list
	try:
		ex_box_id_float = float(Ex_box_id)
		dataMWH[ex_box_id_float].append(float(MWH))
	except ValueError:
		continue

# loop over each warning zone and its list of MWHs and calculate statistics
################################################ Hitung statistik MWH per warning zone kemudian simpan kedalam file CSV
groupFile = open(productsname+'_groupstats.csv','w')
groupwriter = csv.writer(groupFile)
groupwriter.writerow(['Ex_box_id','MWHmean','MWHmin','MWHmax','MWHmedian','Classification'])

for Ex_box_id in all_box_ids:
	if Ex_box_id in dataMWH:
		MWH = dataMWH[Ex_box_id]
		
		meanMWH = sum(list(MWH)) / float(len(list(MWH)))
		minMWH = min(list(MWH))
		maxMWH = max(list(MWH))
		medianMWH = numpy.median(MWH)
		classification = classify_wave_height(maxMWH)
		
		groupwriter.writerow([Ex_box_id,meanMWH,minMWH,maxMWH,medianMWH,classification])
	else:
		groupwriter.writerow([Ex_box_id,0,0,0,0,"Aman"])

mergedpois.close()
groupFile.close()



######################### genereate SHP file with group statistics as attribute #########################
# Check if ogr2ogr is available
try:
    ogr_check = subprocess.run(['ogr2ogr', '--version'], 
                                capture_output=True, 
                                text=True, 
                                timeout=5)
    print(f"\nGDAL/OGR detected: {ogr_check.stdout.strip()}\n")
except (FileNotFoundError, subprocess.TimeoutExpired):
    print(f"\n{'='*80}")
    print(f"ERROR: ogr2ogr command not found!")
    print(f"{'='*80}")
    print(f"GDAL/OGR is required to generate shapefiles.")
    print(f"\nInstallation options:")
    print(f"  1. OSGeo4W (recommended for Windows):")
    print(f"     https://trac.osgeo.org/osgeo4w/")
    print(f"  2. Conda:")
    print(f"     conda install -c conda-forge gdal")
    print(f"  3. Pip (may have issues on Windows):")
    print(f"     pip install gdal")
    print(f"\nAfter installation, restart your terminal and try again.")
    print(f"{'='*80}\n")
    sys.exit(1)

# Create .csvt file to ensure OGR treats columns as Real/Float
# Columns: Ex_box_id, MWHmean, MWHmin, MWHmax, MWHmedian, Classification
with open(productsname+'_groupstats.csvt', 'w') as csvt:
    csvt.write('"Real","Real","Real","Real","Real","String"')

###### Join the group statistics with the warning zones.
###### Create new shp-file for warning zones with meanMWH as attribute

# variables to address groupfile-data and wz-data in OGR-COMMAND
# Warning Zone filename without extension
wzname = warningzones.split('.')[0]
# Group stats filename without extension (basename only for SQL)
groupname_base = productsname_base + '_groupstats'
groupfile_base = productsname_base + '_groupstats.csv'
# Full paths for file operations
groupfile_full = productsname + '_groupstats.csv'

# Columns from Warning Zone file to be stored in result shp
columnstring_wz = []
columnstring_wz.append(wzname+'.EX_BOX_ID as EX_BOX_ID')
columnstring_wz.append(wzname+'.FID_IO_DIS as FID_IO_DIS')
columnstring_wz.append(wzname+'.PLACE_NAME as PLACE_NAME')
columnstring_wz.append(wzname+'.COUNTRY as COUNTRY') 
columnstring_wz.append(wzname+'.BOX_NAME as BOX_NAME')
columnstring_wz.append(wzname+'.STATE_PROV as STATE_PROV') 
columnstring_wz.append(wzname+'.CNTRY_CODE as CNTRY_CODE') 
columnstring_wz.append(wzname+'.POINT_X as POINT_X') 
columnstring_wz.append(wzname+'.POINT_Y as POINT_Y') 

wzcolumns = ' ,'.join(columnstring_wz)[:-1]

# Columns from Group Statistics file to be store in result shp
columnstring_gs = []
columnstring_gs.append(groupname_base+'.MWHmean as MWH_mean')
columnstring_gs.append(groupname_base+'.MWHmedian as MWH_median')
columnstring_gs.append(groupname_base+'.MWHmax as MWH_max')
columnstring_gs.append(groupname_base+'.MWHmin as MWH_min')
columnstring_gs.append(groupname_base+'.Classification as WarnLv')

gscolumns = ' ,'.join(columnstring_gs)[:-1]

# Save current directory
original_dir = os.getcwd()

# Change to output directory for ogr2ogr (so it can find the CSV file)
output_dir = os.path.dirname(productsname) if os.path.dirname(productsname) else '.'

# Calculate absolute output directory BEFORE changing directories
abs_output_dir = os.path.abspath(output_dir)

os.chdir(output_dir)

# Use relative paths for ogr2ogr command (all files in current directory)
output_shp = productsname_base + '_wz.shp'

# Call ogr2ogr command to join warning zones with group statistics
OGRCOMMAND = 'ogr2ogr -sql "select '+wzcolumns+', '+gscolumns+' from '+wzname+' left join \''+groupfile_base+'\'.'+groupname_base+' on '+wzname+'.Ex_box_id = '+groupname_base+'.Ex_box_id" '+output_shp+' '+warningzones_path

print(f"\n{'='*80}")
print(f"Generating shapefile: {productsname_base}_wz.shp")
print(f"Output location: {os.path.dirname(productsname) if os.path.dirname(productsname) else 'current directory'}")
print(f"{'='*80}")
print(f"Command: {OGRCOMMAND}\n")

return_code = subprocess.call(OGRCOMMAND, shell=True)

if return_code != 0:
    print(f"ERROR: ogr2ogr command failed with return code {return_code}")
    print(f"\nPossible issues:")
    print(f"  1. GDAL/OGR is not installed")
    print(f"  2. ogr2ogr is not in system PATH")
    print(f"  3. Input files have issues")
    print(f"\nTo install GDAL on Windows:")
    print(f"  - Use OSGeo4W: https://trac.osgeo.org/osgeo4w/")
    print(f"  - Or conda: conda install gdal")
    print(f"  - Or pip: pip install gdal")
    os.chdir(original_dir)  # Restore directory before exit
    sys.exit(1)

print(f"OK: Shapefile generated successfully: {productsname_base}_wz.shp")

# Verify shapefile was created and is valid before proceeding
import time
shp_file = productsname_base + '_wz.shp'
dbf_file = productsname_base + '_wz.dbf'

# Wait a moment for file system to finish writing
time.sleep(0.5)

# Verify required shapefile components exist
if not os.path.exists(shp_file):
    print(f"ERROR: Shapefile not found after generation: {shp_file}")
    os.chdir(original_dir)
    sys.exit(1)

if not os.path.exists(dbf_file):
    print(f"ERROR: DBF file not found after generation: {dbf_file}")
    os.chdir(original_dir)
    sys.exit(1)

# Verify shapefile is not empty
shp_size = os.path.getsize(shp_file)
if shp_size == 0:
    print(f"ERROR: Shapefile is empty: {shp_file}")
    os.chdir(original_dir)
    sys.exit(1)

print(f"  Shapefile verified: {shp_size:,} bytes")

# Generate CSV and GeoJSON exports (stay in output directory, use relative paths)
OGRCOMMAND_TOCSV = f'ogr2ogr -f CSV {productsname_base}_wz.csv {productsname_base}_wz.dbf'
print(f"\nGenerating CSV from shapefile...")
print(f"Command: {OGRCOMMAND_TOCSV}")
return_code = subprocess.call(OGRCOMMAND_TOCSV, shell=True)

if return_code == 0:
    print(f"OK: CSV generated successfully: {productsname_base}_wz.csv")
else:
    print(f"WARNING: CSV generation failed (return code {return_code})")

# Generate GeoJSON for web mapping
OGRCOMMAND_TOGEOJSON = f'ogr2ogr -f GeoJSON -t_srs EPSG:4326 {productsname_base}_wz.geojson {productsname_base}_wz.shp'
print(f"\nGenerating GeoJSON for web mapping...")
print(f"Command: {OGRCOMMAND_TOGEOJSON}")
return_code = subprocess.call(OGRCOMMAND_TOGEOJSON, shell=True)

if return_code == 0:
    # Verify GeoJSON was actually created
    geojson_file = productsname_base + '_wz.geojson'
    if os.path.exists(geojson_file):
        geojson_size = os.path.getsize(geojson_file)
        print(f"OK: GeoJSON generated successfully: {productsname_base}_wz.geojson ({geojson_size:,} bytes)")
    else:
        print(f"WARNING: GeoJSON command returned success but file not found")
else:
    print(f"WARNING: GeoJSON generation failed (return code {return_code})")

# Restore original directory after all file generation
os.chdir(original_dir)

print(f"\n{'='*80}")
print(f"PROCESSING COMPLETE")
print(f"{'='*80}")
print(f"Generated files in: {abs_output_dir}")
print(f"  - {productsname_base}_wz.shp (main shapefile)")
print(f"  - {productsname_base}_wz.geojson (web map format)")
print(f"  - {productsname_base}_wz.csv (CSV version)")
print(f"  - {productsname_base}_groupstats.csv (statistics)")
print(f"  - {productsname_base}_mergedpois.csv (merged POIs)")
print(f"{'='*80}\n")

