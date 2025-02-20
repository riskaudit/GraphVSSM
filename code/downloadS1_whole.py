# %% Run the following cell to initialize the API. The output will contain instructions on how to grant this notebook access to Earth Engine using your account.
# https://gorelick.medium.com/fast-er-downloads-a2abd512aa26
import ee
import geemap
import multiprocessing
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import norm, gamma, f, chi2
import pandas as pd
import IPython.display as disp
import json
import csv 
import os
import datetime
import requests
import shutil
from retry import retry
from datetime import datetime
from datetime import timedelta
import time
from osgeo import gdal
from multiprocessing import cpu_count
from multiprocessing.pool import ThreadPool
%matplotlib inline
ee.Authenticate()
ee.Initialize(opt_url='https://earthengine-highvolume.googleapis.com')
def ymdList(imgcol):
    def iter_func(image, newlist):
        date = ee.Number.parse(image.date().format("YYYYMMdd"));
        newlist = ee.List(newlist);
        return ee.List(newlist.add(date).sort())
    ymd = imgcol.iterate(iter_func, ee.List([]))
    return list(ee.List(ymd).reduce(ee.Reducer.frequencyHistogram()).getInfo().keys())
@retry(tries=10, delay=5, backoff=2)
def download_url(args):
    t0 = time.time()
    url = downloader(args[0],args[2])
    fn = args[1] 
    try:
        r = requests.get(url)
        with open(fn, 'wb') as f:
            f.write(r.content)
        return(url, time.time() - t0)
    except Exception as e:
        print('Exception in download_url():', e)
@retry(tries=10, delay=5, backoff=2)
def downloader(ee_object,region): 
    try:
        #download image
        if isinstance(ee_object, ee.image.Image):
            # print('Its Image')
            url = ee_object.getDownloadUrl({
                    'scale': 10, #463.831083333,
                    'crs': 'EPSG:4326',
                    'region': region,
                    'format': 'GEO_TIFF'
                })
            return url
        
        #download imagecollection
        elif isinstance(ee_object, ee.imagecollection.ImageCollection):
            print('Its ImageCollection')
            ee_object_new = ee_object.mosaic()
            url = ee_object_new.getDownloadUrl({
                    'scale': 10, #463.83108333310,
                    'crs': 'EPSG:4326',
                    'region': region,
                    'format': 'GEO_TIFF'
                })
            return url
    except:
        print("Could not download")
@retry(tries=10, delay=5, backoff=2)
def download_parallel(args):
    cpus = cpu_count()
    results = ThreadPool(cpus - 1).imap_unordered(download_url, args)
    for result in results:
        print('url:', result[0], 'time (s):', result[1])
t0 = time.time()
from datetime import datetime
from time import mktime

output_path = '/Users/joshuadimasaka/Desktop/PhD/GitHub/DeepTemporal/data/EO'

# %%
# check for city name here: https://code.earthengine.google.com/?scriptPath=Examples:Datasets/FAO/FAO_GAUL_2015_level2_FeatureView

shapefileEXT = geemap.shp_to_ee('/Users/joshuadimasaka/Desktop/PhD/GitHub/DeepTemporal/data/PHLQC/WKT_QuezonCity.shp')
aoiQC = ee.Geometry.MultiPolygon(shapefileEXT.getInfo()['features'][0]['geometry']['coordinates'][0])

lsib = ee.FeatureCollection("FAO/GAUL/2015/level0")
fcollection = lsib.filterMetadata('ADM0_NAME','equals','Philippines')
aoi = ee.Geometry.MultiPolygon(fcollection.getInfo()['features'][0]['geometry']['coordinates'])

Map = geemap.Map()
Map.addLayer(aoi)
Map

# %%
uniq_year = [2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023]
result_path = '/Users/joshuadimasaka/Desktop/PhD/GitHub/DeepTemporal/data/EO/S1'
# %%
# for i in range(len(uniq_year)):
#     startDATE = ee.Date(str(uniq_year[i]) + '-01-01')
#     endDATE = ee.Date(str(uniq_year[i]) + '-12-31')
#     # if not os.path.isfile(str(result_path+'/'+str(uniq_year[i])+"_VH.tif")) or not os.path.isfile(str(result_path+'/'+str(uniq_year[i])+"_VV.tif")) or (os.path.getsize(str(result_path+'/'+str(uniq_year[i])+"_VH.tif"))/(1<<10)) < 1 or (os.path.getsize(str(result_path+'/'+str(uniq_year[i])+"_VH.tif"))/(1<<10)) < 1:
#     im1 = im_coll1.filterDate(startDATE,endDATE).select('VH').mean().clip(aoi)
#     im2 = im_coll1.filterDate(startDATE,endDATE).select('VV').mean().clip(aoi)

#     ims.append(im1)
#     ims.append(im2)
#     fns.append(str(output_path+'/'+str(uniq_year[i])+"_VH.tif"))
#     fns.append(str(output_path+'/'+str(uniq_year[i])+"_VV.tif"))
#     rgns.append(aoi)
#     rgns.append(aoi)

#     yr.append(uniq_year[i])
#     yr.append(uniq_year[i])

for i in range(len(uniq_year)):
    ims = []
    fns = []
    rgns = []

    print(i)
    print(uniq_year[i])
    uniq_year_selected = uniq_year[i]

    startDATE = ee.Date(str(uniq_year[i]) + '-01-01')
    endDATE = ee.Date(str(uniq_year[i]) + '-12-31')

    ims.append((ee.ImageCollection('COPERNICUS/S1_GRD_FLOAT')
                    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VH'))
                    .filter(ee.Filter.eq('instrumentMode', 'IW'))
                    .filterBounds(aoiQC)
                    .filterDate(startDATE,endDATE)
                    .select('VH'))
                    .mean()
                    .clip(aoiQC))
    ims.append((ee.ImageCollection('COPERNICUS/S1_GRD_FLOAT')
                    .filter(ee.Filter.listContains('transmitterReceiverPolarisation', 'VV'))
                    .filter(ee.Filter.eq('instrumentMode', 'IW'))
                    .filterBounds(aoiQC)
                    .filterDate(startDATE,endDATE)
                    .select('VV'))
                    .mean()
                    .clip(aoiQC))
    

    fns.append(str(result_path+'/'+str(uniq_year[i])+"_VH_mean.tif"))
    fns.append(str(result_path+'/'+str(uniq_year[i])+"_VV_mean.tif"))

    rgns.append(aoiQC)
    rgns.append(aoiQC)

    if len(ims) != 0:
        download_parallel(zip(ims, fns, rgns))
# %%
