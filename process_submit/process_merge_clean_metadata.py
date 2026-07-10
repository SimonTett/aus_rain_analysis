#!/usr/bin/env python

""""
Merge and clean metadata
1) Problems to fix -- "no correction should set correction to null"
"""

import pathlib
import xarray
import argparse
import ausLib
import pandas as pd
import numpy as np
parser = argparse.ArgumentParser(description='Merge and clean metadata')
parser.add_argument('input_directory', help='Input directory containing metadata files',type=pathlib.Path)
parser.add_argument('output_path', type=pathlib.Path,
                    help='Output directory for cleaned metadata. If not provided will write into parent of input_directory',nargs="?")
parser.add_argument('--pattern', type=str,default='*_[0-9][0-9][0-9][0-9]_metadata.nc',
                    help="glob pattern for files in input_directory to process")
ausLib.add_std_arguments(parser,dask=False)
args = parser.parse_args()
my_logger=ausLib.process_std_arguments(args)

if not args.input_directory.is_dir():
    raise FileNotFoundError(f'Input directory {args.input_directory} does not exist or is not a directory')
output_path = args.output_path
if output_path is None:
    output_path = args.input_directory.with_name(args.input_directory.name+'_merge_clean.nc')

if output_path.exists() and (not args.overwrite):
    raise FileExistsError(f"output: {output_path} already exists. Run with --overwrite to overwrite it")

files = sorted(args.input_directory.glob(args.pattern))
my_logger.info(f'Found {len(files)} files for pattern {args.pattern}')
dataset = [xarray.open_dataset(f).assign(metadata_filename=str(f)) for f in files] # open up all the files.
my_logger.info(f'Loaded  {len(files)} files into xarray datasets. Now merging along time dimension')
merged = ausLib.concat_Dataset(dataset,'time')

    
    
# now have merged data lets do some fixes.
#1) fix the occasional glitch in rapic_DBZLVL by forward filling and then backward filling.

variab = 'rapic_DBZLVL'
merged[variab+"_ok"] = (merged[variab+"_count"] != merged[variab+"_count"].attrs['null_value'])
filled = merged[variab].ffill('time')  # forward fill
filled = filled.bfill('time') # then backward fill.
merged[variab] = filled


# 2) Forward fill calibration_offset to fill in gaps. No backward fill as prior to TRMM no correction possible.
merged['calibration_offset_ok'] = merged['calibration_offset'].notnull()
merged['calibration_offset'] = merged['calibration_offset'].ffill('time', limit=None)

extra_attrs = dict(program_name=str(pathlib.Path(__file__).name),
                   utc_time=pd.Timestamp.utcnow().isoformat(),
                   program_args=[f'{k}: {v}' for k, v in vars(args).items()])
ausLib.write_out(merged,output_path,extra_attrs=extra_attrs)








