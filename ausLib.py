# Library for Australian analysis.


import argparse
import errno
import shutil
import itertools
import json
import os
import pathlib
import platform
import sys
import tempfile
import time
import zipfile


import cartopy.crs as ccrs
import cartopy.geodesic
import matplotlib.pyplot as plt

import requests
# make xarray warnings crash. AI generated
import warnings
warnings.filterwarnings(
    "error",
    category=UserWarning,
    module=r"xarray(\.|$)"
)

# stuff for timezones!
from timezonefinder import TimezoneFinder
import pytz
from datetime import datetime, timedelta, UTC
import numpy as np
import xarray
import logging
import pandas as pd
import typing
import ast  # thanks chaptGPT co-pilot
from matplotlib import dates
import dask.distributed

my_logger = logging.getLogger(__name__)  # for logging
# dict of site names and numbers.
site_numbers = dict(Adelaide=46, Melbourne=2, Wtakone=52, Sydney=3, Brisbane=50, Canberra=40,
                    Cairns=19, Mornington=36, Grafton=28, Newcastle=4, Gladstone=23
                    )

site_names = dict(zip(site_numbers.values(), site_numbers.keys()))  # reverse lookup

# sites where do not use all data. Filter fns for that
filters=dict(
    Adelaide=lambda time: time.dt.year.isin([2015, 2016]),
    Wtakone = lambda time: time < np.datetime64("2014-12-01"),
    Melbourne = lambda time: time < np.datetime64('2003-12-01'),
) # fns applied to time co-ords in the events. Where True data will be removed
all_sites=list(site_numbers.keys())

region_names = dict(Tropics=['Cairns', 'Mornington'],
                    EAus = all_sites,
                    QLD=['Gladstone', 'Brisbane', 'Grafton'],
                    NSW=['Newcastle', 'Sydney', 'Canberra'],
                    South=['Melbourne', 'Wtakone', 'Adelaide']
                    )

# need a reverse sort -- sites -> regions
names_to_region = dict()
for site in site_numbers.keys():
    for region, sites in region_names.items():
        if site in sites:
            names_to_region[site] = region
            break
acorn_lookup = dict(Adelaide=23000, Melbourne=86338, Wtakone=96003, Sydney=66214, Brisbane=40842, Canberra=70351,
                    Cairns=31011, Mornington=29077,
                    Grafton=59151, Newcastle=61078, Gladstone=39083
                    )  # acorn station IDs for each site.

reflectivity_to_rain =dict(
    Melbourne = (0.0271, 0.650),
    Cape_Grim= (0.0224, 0.670),
    Brisbane=(0.0256, 0.688)
)
hostname = platform.node()
data_dir = os.environ.get("AUSRAIN_DATA")
if data_dir is None:
    ## use dot_env to load an env and then check...
    import dotenv
    dotenv.load_dotenv()
    data_dir = os.environ.get("AUSRAIN_DATA")
if data_dir is not None:
    data_dir = pathlib.Path(data_dir)
    if not data_dir.is_dir():
        raise ValueError(f"{data_dir} is not a directory")
else:

    raise AttributeError("Set AUSRAIN_DATA in your setup")
    
if hostname.startswith('gadi'):  # aus super-computer
    radar_dir = pathlib.Path("/g/data/rq0/level_2/")
    #data_dir = pathlib.Path("/scratch/wq02/st7295/radar/")
    hist_ref_dir = pathlib.Path("/g/data/rq0/hist_gndrefl/v2026/")
    rainfields3_dir = pathlib.Path("/g/data/rq0/rainfields3")
    level1_dir = pathlib.Path("/g/data/rq0/level_1/odim_pvol")
    level1b_dir = pathlib.Path("/g/data/rq0/level_1b")
    agcd_rain_dir = pathlib.Path("/g/data/zv2/agcd/v2-0-2/precip/total/r001/01month/") # where the AGCD data lives
    era5_dir = pathlib.Path("/g/data/rt52/era5")
    admin_dir = pathlib.Path("/g/data/rq0/admin")
    platform_name = 'gadi'
elif hostname.startswith('ccrc'):  # CCRC desktop
    #data_dir = pathlib.Path("/home/z3542688/OneDrive/data/aus_radar_analysis/radar")
    common_data = pathlib.Path("/home/z3542688/OneDrive/data/common_data")
    platform_name = 'ccrc'
elif hostname.lower().startswith('geos'):  # School of geosciences managed laptop/desktop
    #data_dir = pathlib.Path(r"C:\Users\stett2\OneDrive - University of Edinburgh\data\aus_radar_analysis\radar")
    common_data = pathlib.Path(r"C:\Users\stett2\OneDrive - University of Edinburgh\data\common_data")
    raw_radar_dir = data_dir / "raw_radar"
    hist_ref_dir = raw_radar_dir/"hist_gndrefl" # partial local copy of ref data
    radar_dir = raw_radar_dir/"level_2" # partial local copy of level 2 data.
    rainfields3_dir = raw_radar_dir/"rainfields3" # partial local copy of rainfields3 data.
    level1_dir = raw_radar_dir/"level_1/odim_pvol" # partial local copy of level 1 data.
    level1b_dir = raw_radar_dir/"level_1b" # partial local copy of level 1b data.
    era5_dir = data_dir/ f"ERA5_data" # local copy of ERA5_data.
    admin_dir = raw_radar_dir/'admin'
    platform_name = 'geos'
    my_logger.warning("agcd_rain_dir not defined. ")
elif '.geos.' in hostname.lower(): # geos linux machines
    #data_dir = pathlib.Path("/scratch/stett2/radar")
    common_data = pathlib.Path("/scratch/stett2/common_data")
    platform_name='geos_linux'
    my_logger.warning("agcd_rain_dir not defined. ")
else:
    raise NotImplementedError(f"Do not know where directories are for this machine:{hostname}")
data_dir.mkdir(exist_ok=True, parents=True)  # make it if need be!
module_path = pathlib.Path(__file__).parent  # path to this module

timezone_finder = TimezoneFinder()  # instance of timezone_finder -- only want one,

def expand(filestr: str) -> pathlib.Path:
    """

    Expand any env vars, convert to path and then expand any user constructs.
    :param filestr: path like string
    :return:expanded path
    """
    path = os.path.expandvars(filestr)
    path = pathlib.Path(path).expanduser()
    return path

def extract_rgn(radar_ds: xarray.Dataset) -> typing.Dict[str, slice]:
    """
    Extract region from radar dataset attributes.
    Args:
        radar_ds: radar dataset

    Returns: dictionary with region.
    """
    # extract the region used from the meta-data though need to reverse  y
    rgn = [v for v in radar_ds.attrs['program_args'] if v.startswith('region:')]

    if rgn != ['region: None']: # got a region
        rgn=rgn[0]
        rgn = np.array(ast.literal_eval(rgn.split(':')[1].strip()))  # thanks chatgpt for this
        # convert to m from km
        rgn *= 1000.
        rgn = dict(x=slice(*rgn[0:2]), y=slice(*rgn[-1:-3:-1]))  # need to reverse the y index.
    else:
        rgn={} # empty dict

    return rgn


def gsdr_metadata(files: typing.Iterable[pathlib.Path]) -> pd.DataFrame:
    """
    Read metadata from multiple files into a DataFame. See read_gdsp_metadata for description of columns.
    Args:
        files (): List of files to read in

    Returns: DataFrame of metadata.
    """
    series = []
    for file in files:
        try:
            s = read_gsdr_metadata(file)
            series.append(s)
            my_logger.info(f"Read metadata from {file}")
        except ValueError:  # some problem with data.
            pass
    df = pd.DataFrame(series)
    return df


def utc_offset(lng: float = 0.0, lat: float = 50.0) -> tuple[timedelta, str]:
    """
    Work out the standard time offset from UTC for specified lon/lat co-ord.
    TODO: consider passing in the times so can deal with changing timezones for location.
    Args:
        lng: longitude (in decimal degrees) of point
        lat: latitude (in decimal degrees) of point

    Returns: timedelta from UTC and timezone string
    Based on example code from chatGPT3.5
    Then various exceptions from tz database are used.
    """
    # uses module var timezone_finder.
    timezone_str = timezone_finder.timezone_at(lng=lng, lat=lat)  # Get the timezone string

    if timezone_str is None:
        raise ValueError(f"Timezone not found for lng:{lng} lat:{lat}")
    # exceptions -- Bureau of Met ignores Eucla (West Aus time) and Broken Hill (NSW time) micro timezones.
    # Also for Giles weather station BoM uses South Aus time
    if timezone_str == 'Australia/Eucla':
        timezone_str = 'Australia/West'  # BoM uses Australian Western Time
        my_logger.info("Setting Eucla tz to Australia/West")
    elif timezone_str == 'Australia/Broken_Hill':
        timezone_str = 'Australia/NSW'  # BoM uses Australian NSW time.
        my_logger.info("Setting Broken Hill tz to Australia/NSW")
    elif (np.abs(np.array([lng, lat]) - np.array([128.3, -25.033]
                                                 )
                 )).sum() < 0.1:  # Giles weather station which uses South Australian time
        timezone_str = 'Australia/South'  # BoM uses Australian Southern time.
        my_logger.info("Setting Giles Weather Stn to Australia/South")
    else:  # no specials
        pass

    timezone = pytz.timezone(timezone_str)

    # Get offsets from mid-winter of the current year to avoid any DST
    # if lat +ve then 21/12/current-year does not have daylight saving
    # If lat -ve then 21/6/current-year does not have daylight saving
    # TODO -- have info on date passed through to do this computation...
    if lat >= 0:
        no_dst_time = timezone.localize(datetime(datetime.now().year, 12, 21))
    else:
        no_dst_time = timezone.localize(datetime(datetime.now().year, 6, 21))

    # Calculate offsets in hours
    offset = no_dst_time.utcoffset()

    return offset, timezone_str

def read_calib(site_number:str) -> xarray.DataArray:
    """
    Read calibration data for a site
    Args:
        site_number: The number of the site for which to read calibration data

    Returns:
        xarray DataArray of calibration data

    """

    calib_file = admin_dir / f"calibration/z_cal/{site_number}_caldata_tv.csv"
    if not calib_file.exists():
        raise FileNotFoundError(f'Calibration file {calib_file} does not exist')
    df = pd.read_csv(calib_file, index_col=0, parse_dates=True, names=['Calibration'])
    series = df['Calibration']
    # convert from pandas series to xarray dataArray
    calibration = xarray.DataArray(series, dims=["valid_time"], name="calibration")
    calibration = calibration.astype(float).assign_attrs(units='dBZ', long_name='Calibration used for reflectivity')
    return calibration

def read_gsdr_metadata(file: pathlib.Path) -> pd.Series:
    """
      read metadata from hourly precip file created for  gsdp (Global sub-daily precip).
      Format of header data is:
      Station ID:  AU_090180, -> ID
     Country:  Australia,
     Original Station Number:  090180,
     Original Station Name:  AIREYS INLET,
     Path to original data:  B:/INTENSE data/Original data/Australia/AWS 1min_VIC.zip/HD01D_Data_090180_999999998747801.txt,
     Latitude:  -38.4583,
     Longitude:  144.0883,
     Start datetime:  2007072014, -> Start
     End datetime:  2015082009, -> End
     Elevation:  95.0m, -> height & height units
     Number of records:  70868,
     Percent missing data:  7.45,
     Original Timestep:  1min,
     New Timestep:  1hr, -> Timestep
     Original Units:  mm,
     New Units:  mm, -> units
     Time Zone:  CET, -> timezone
     Daylight Saving info:  NA,
     No data value:  -999
     Resolution:  0.20,
     Other:

    """
    result = dict()
    with open(file, 'r') as fh:
        hdr_count = 0
        while True:
            key, value = fh.readline().strip().split(":", maxsplit=1)
            # on first line expect key to be 'Station ID'. if not raise an error.
            if (hdr_count == 0) & (key != 'Station ID'):
                raise ValueError(f"File {file} has strange first line {key}:{value}")
            value = value.strip()
            result[key] = value
            hdr_count += 1
            if key == 'Other':  # end of header
                break  # all done

    # convert same values to loads
    for key in ['Latitude', 'Longitude', 'Resolution', 'Percent missing data', 'No data value']:
        result[key] = float(result[key])
    # integer vales
    for key in ['Number of records']:
        result[key] = int(result[key])
    # convert ht.
    result['height'] = float(result['Elevation'][0:-1])
    result['height units'] = result['Elevation'][-1]
    # rename stuff
    # add in str version of path
    result['file'] = str(file)
    # Store number of header lines -- makes reading in data easier.
    result['header_lines'] = hdr_count
    rename = {'New Units': 'units', 'Station ID': 'ID', 'Start datetime': 'Start', 'End datetime': 'End',
              'Time Zone': 'timezone', 'New Timestep': 'timestep'}
    for old_name, new_name in rename.items():
        result[new_name] = result.pop(old_name)
    # fix timezone...

    if result['timezone'].lower() == 'local standard time':
        delta_utc, tz = utc_offset(lng=result['Longitude'], lat=result['Latitude'])
        my_logger.debug(f"UTC offset for local std time computed  from long/lat coords and is {delta_utc}")
        result["utc_offset"] = delta_utc
        result['Other'] = result['Other'] + " Changed LST"
        result['Inferred_timezone'] = tz
    elif (result['timezone'].lower() == 'cet') and (
            result['ID'].startswith("AU_")):  # aus data with timezone CET is probable LST
        delta_utc, tz = utc_offset(lng=result['Longitude'], lat=result['Latitude'])
        my_logger.debug(f"UTC offset for Australian CET computed  from long/lat coords and is {delta_utc}")
        result["utc_offset"] = delta_utc
        result['Inferred_timezone'] = tz
        result['Other'] = result['Other'] + " Changed CET"
    else:  # raise a not-implemented error
        raise NotImplementedError(f"Implement UTC offset for general timezones {result['timezone']}")
    # make Start & End datetime
    start = result['Start']
    start = start[0:4] + "-" + start[4:6] + "-" + start[6:8] + "T" + start[8:]
    end = result['End']
    end = end[0:4] + "-" + end[4:6] + "-" + end[6:8] + "T" + end[8:]
    end = pd.to_datetime(end, yearfirst=True).tz_localize('UTC') - delta_utc
    start = pd.to_datetime(start, yearfirst=True).tz_localize('UTC') - delta_utc
    result['End_time'] = end
    result['Start_time'] = start

    result = pd.Series(result).rename(result['ID'])
    return result


def read_gsdr_data(meta_data: pd.Series) -> pd.Series:
    """
    Read data in given a meta data record
    Args:
        meta_data: meta data record as a pandas series.
    Returns: pandas series with actual information. Missing data is set to null. Will have name = ID

    """
    my_logger.debug(f"Reading data for {meta_data.name} from {meta_data.file}")
    freq_transform = {'1hr': '1h'}  # how we transfer timestep info into pandas freq stings.
    # gen index using number of records
    index = pd.date_range(start=meta_data.Start_time, freq=freq_transform[meta_data.timestep],
                          periods=meta_data['Number of records']
                          )
    # check last index is End_time and if not produce a warning.
    if index[-1] != meta_data.End_time:
        my_logger.warning(f"ID: {meta_data.name}: Last index {index[-1]} != End_time {meta_data.End_time}")

    series = pd.read_csv(meta_data.file, skiprows=meta_data.header_lines, header=None).set_index(index)
    series = series.iloc[:, 0]
    series = series.rename(meta_data.name)  # rename
    series = series.astype('float')
    # set all values which are "No data value" to null
    series = series.replace(meta_data['No data value'], np.nan)

    return series


def read_gsdr_csv(file: typing.Union[pathlib.Path, str]) -> pd.DataFrame:
    """
    Read GSDR metadata saved to .csv file.
    :param file: file to read.
    :return: dataframe
    """
    df = pd.read_csv(file, index_col=0, parse_dates=['End_time', 'Start_time'])
    return df


def gen_mask(
        example_data_array: xarray.DataArray, radar_range: typing.Tuple[float, float] = (4.2e3, 144.8e3)
        # values empirically tuned.
) -> xarray.Dataset:
    """
    Compute mask -- True where data should be present, False where not.
    :param example_data_array:
    :param radar_range:
    :return:
    """

    rng = np.sqrt(example_data_array.x.astype('float') ** 2 + example_data_array.y.astype('float') ** 2)
    mask = (rng < radar_range[1]) & (rng > radar_range[0])  # cells close to radar are missing as are those far away
    return mask


def process_gsdr_record(
        gsdr_record: pd.Series,
        resample_max: str = 'QS-DEC'
) -> pd.DataFrame:
    """

    Args:
        gsdr_record: pandas series containing hourly rainfall
        resample_max: time period over which to resample

    Returns:Dataframe containing (as columns) indexed by time:
      #fraction -- fraction of non-missing data
      max -- value of max
      mean -- mean value
      time_max -- time max.

    """
    resamp = gsdr_record.resample(resample_max)
    count_data = (~gsdr_record.isnull()).resample(resample_max).count()
    fraction = (count_data / resamp.count()).rename('fraction')
    max_rain = resamp.max().rename("max_rain")

    def max_time_fn(series: pd.Series):
        if (~series.isnull()).sum() < 1:
            return np.nan
        else:
            return pd.Series.idxmax(series)

    time_max = resamp.apply(max_time_fn).rename("time_max_rain")

    mean = resamp.mean().rename("mean_rain")  # need to convert to mm/season?
    total = (mean * count_data).rename('total_rain')
    df = pd.DataFrame([max_rain, mean, total, fraction]).T
    for s in ['max_rain', 'mean_rain', 'total_rain', 'fraction']:
        df[s] = df[s].astype('float')
    # fix the type for time_max
    time_max = time_max.astype(gsdr_record.index.dtype)
    df['time_max_rain'] = time_max.astype(gsdr_record.index.dtype)

    return df


def memory_use() -> str:
    """
    Report on memory use.
    Returns: a string with the memory use in Gbytes or "Mem use unknown" if unable to load resource  or psutil
     module.

    """
    try:
        import resource
        mem = f"Mem = {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.6f} Gbytes"
    except ModuleNotFoundError: # try to use psutil
        try:
            import psutil
            rss = psutil.Process(os.getpid()).memory_info().rss / 1e9
            mem = f"Mem = {rss:.6f} Gbytes"
        except ModuleNotFoundError: # failed to find psutil
            my_logger.warning("Failed to get memory use. install resource or psutil to get memory use info.")
            mem = 'Mem use unknown'
    return mem


def dask_client(mode:typing.Literal['io','cpu'] = 'io',
                max_cores:typing.Optional[int] = None,
                timeout:str = '4s') -> dask.distributed.Client:
    """
    Start or connect to an existing dask client. Address for server stored in $DASK_SCHEDULER_ADDRESS
    :param mode -- one of io or cpu.
      io -- means io heavy so have n_workers=1 and n_threads=available cores.
      cpu -- cpu heavy so have n_workers - available cores. and n_threads = 1
    :param max_cores maximum number of cores to use.
    :param timeout -- timeout (as a string) for timeout getting existing client or starting new one.
    :return: dask.distributed.Client
    """


    try:
        dask_sa = os.environ['DASK_SCHEDULER_ADDRESS']
        my_logger.warning(f"already got client at {dask_sa}")
        client = dask.distributed.get_client(dask_sa, timeout=timeout)
        return client
    except( KeyError,OSError): # not got a client so make  one.
        ncores = os.cpu_count() or 1
        if max_cores is not None:
            ncores = min([ncores,max_cores])

        if mode == "cpu": # cpu mode. Max number of workers each with 1 thread.
            default_workers = ncores
            default_threads = 1
            processes= True
        elif mode == "io":
            # "io" default: one process, many threads to reduce process/memory overhead.
            default_workers = 1
            default_threads = ncores
            processes = False
        else:
            raise  ValueError(f"mode={mode} not recognized. Should be one of io or cpu")
        client = dask.distributed.Client(timeout=timeout,
                                         n_workers=default_workers,
                                         threads_per_worker=default_threads,
                                            processes=processes
                                            )
        dask_sa = client.scheduler_info()['address']  # need to dig deep into dask doc to get this!
        os.environ['DASK_SCHEDULER_ADDRESS'] = dask_sa
        my_logger.warning(f"Starting new Dask client on {dask_sa}. Available in $DASK_SCHEDULER_ADDRESS ")
    my_logger.warning(f"Dashboard for client at {client.dashboard_link}")
    return client


# set up logging
def init_log(
        log: logging.Logger,
        level: str,
        log_file: typing.Optional[typing.Union[pathlib.Path, str]] = None,
        datefmt: typing.Optional[str] = '%Y-%m-%d %H:%M:%S',
        mode: str = 'a'
):
    """
    Set up logging on a logger! Will clear any existing logging
    :param log: logger to be changed
    :param level: level to be set.
    :param log_file:  if provided pathlib.Path to log to file
    :param mode: mode to open log file with (a  -- append or w -- write)
    :param datefmt: date format for log.
    :return: nothing -- existing log is modified.
    """
    log.handlers.clear()
    log.setLevel(level)
    formatter = logging.Formatter('%(asctime)s %(levelname)s:  %(message)s',
                                  datefmt=datefmt
                                  )
    ch = logging.StreamHandler(sys.stderr)
    ch.setFormatter(formatter)
    log.addHandler(ch)
    # add a file handler.
    if log_file:
        if isinstance(log_file, str):
            log_file = pathlib.Path(log_file)
        log_file.parent.mkdir(exist_ok=True, parents=True)
        fh = logging.FileHandler(log_file, mode=mode + 't')  #
        fh.setLevel(level)
        fh.setFormatter(formatter)
        log.addHandler(fh)
    log.propagate = False


typeDef = typing.Union[xarray.Dataset, np.ndarray]
typeDef = np.ndarray


def index_ll_pts(
        longitudes: typeDef,
        latitudes: typeDef,
        long_lats: typeDef,
        tolerance: float = 1e-3
) -> np.ndarray:
    """
    Extract long lat coords from an array
    Args:
        longitudes: numpy like array of longitudes
        latitudes: numpy like array of latitudes
        lon_lats: 2xN array of long/lats being searched for
        tolerance: Tolerance for match.
    Returns:2xN of row and column indices.
    """
    # check long_lats has shape 2,X
    if (long_lats.ndim != 2) or (long_lats.shape[0] != 2):
        raise ValueError("long_lats should be 2xN array")
    # code from ChatGPT3.5
    from scipy.spatial import KDTree
    # Flatten the 2D grid arrays and combine them into a single 2D array of coordinates
    grid_points = np.column_stack((longitudes.flatten(),
                                   latitudes.flatten())
                                  )

    # Construct a KD-Tree with the grid points
    tree = KDTree(grid_points)
    # Find the indices of the closest grid points for each query point
    distances, indices = tree.query(long_lats.T, workers=-1, distance_upper_bound=tolerance, p=1)
    # check distances are all less than tolerance and raise an error if not.
    if np.any(distances > tolerance):
        L = distances > tolerance
        raise ValueError(f"Some points too far away. {long_lats[:, L]}")

    # convert indices back to 2D indices
    row_indices, col_indices = np.unravel_index(indices, latitudes.shape)
    return np.column_stack((col_indices, row_indices)).T  # return as x,y


def lc_none(
        attrs: typing.Dict[str, str],
        key: str,
        default: typing.Optional[str] = None
) -> typing.Optional[str]:
    """
    Handy function to retrieve value from attributes and lowercase it or return None if not present.
    :param attrs: Attributes dict
    :param key:kay
    :param default: default value to return if key not present.
    :return: value (or default if not found) lowercased
    """
    val = attrs.get(key, default)
    if val is None:  # not present
        return val
    return val.lower()  # lower case it.


def coarsen_ds(
        ds: xarray.Dataset,
        coarsen: typing.Dict[str, int],
        check_finite: bool = False,
        coarsen_method: typing.Literal['mean', 'median'] = 'mean',
        bounds_vars: tuple[str,str] = ('y_bounds', 'x_bounds'),
) -> xarray.Dataset:
    """
    Coarsen a dataset doing specials for dbz variables and bounds
    :param ds: dataset to be coarsened. All variables coarsened will be ordered.
    :param check_finite -- check all values are finite when taking exp and at end,
    :param coarsen: dict controlling coarsening
    :param coarsen_method -- how to coarsen. Either mean or median.
    :param bounds_vars: Tuple of variables that are bounds. They are coarsened by taking the min and max.
    :return: coarsened dataset If speckle set will include variables with _speckle appended to the name.
    """
    if coarsen_method not in ['mean', 'median']:
        raise ValueError(f"Unknown coarsen method {coarsen_method}")
    my_logger.debug('Coarsening data')
    result = ds.copy().drop_vars(bounds_vars, errors='ignore')  # drop bounds vars as they need special processing,
    fail_vars = []
    vars_to_leave = [v for v in result.data_vars if v.endswith('_fract_high')]
    result = result.drop_vars(vars_to_leave, errors='ignore')  # drop fraction high vars
    for var in result.data_vars:
        unit = lc_none(result[var].attrs, 'units')
        if (unit is not None) and (unit == 'dbz'):
            fail_vars += [var]
    if len(fail_vars) > 0:
        raise ValueError(f'Vars {fail_vars} are still in dBZ. Convert to linear units before coarsening')

    # handle bounds vars
    bounds = dict()
    for var in bounds_vars:
        if var not in ds.data_vars:
            continue
        dim = var.split('_')[0]
        var_coarsen = {dim: coarsen[dim]}
        bounds[var] = xarray.concat(
            [ds[var].isel(n2=0).coarsen(var_coarsen).min(),
             ds[var].isel(n2=1).coarsen(var_coarsen).max()], 'bounds'
        ).T
        my_logger.debug('Coarsened bounds for ' + var)

    coarse = result.coarsen(**coarsen)
    if coarsen_method == 'mean':
        result = coarse.mean()  # coarsen whole dataset
    elif coarsen_method == 'median':
        result = coarse.median()
    else:
        raise ValueError(f"Unknown coarsen method {coarsen_method}")
    result = result.merge(xarray.Dataset(bounds))  # overwrite bounds.
    for v in vars_to_leave:
        result[v] = ds[v]
    if check_finite:
        fail = False
        for var in result.data_vars:
            if np.isinf(result[var].values).any():
                my_logger.warning(f'Inf values in {var}')
                fail = True

        if fail:
            raise ValueError('Non-finite values in coarsened data')
    my_logger.debug('Coarsened data')
    return result

##
type_cm = typing.Literal['mean', 'median']
type_rain_conv = typing.Optional[tuple[float, float]]  # for converting to rain


def read_zip(path: pathlib.Path | str,
             concat_dim: str = 'valid_time',
             coarsen: typing.Optional[dict[str, int]] = None,
             coarsen_method: type_cm = 'mean',
             bounds_vars: tuple[str,str] = ('y_bounds', 'x_bounds'),
             dbz_ref_limits: typing.Optional[tuple[float, float]] = None,
             check_finite: bool = True,
             first_file: bool = False,
             region: typing.Optional[dict[str, slice]] = None,
             to_rain: type_rain_conv = None,
             calibration:typing.Optional[pd.DataFrame] = None,
             **load_kwargs
             ) -> typing.Optional[xarray.Dataset]:
    """
    Read radar zip file and process it.


    :param first_file: Passed to ausLib.read_radar_zipfile
    :param check_finite:  Check data is finite (not inf) -- see ausLib.coarsen_ds
    :param path: path to zip file to be read in
    :param concat_dim: Dimension over which to concatenate

    :param dbz_ref_limits: tuple of limits for reflectivity in dbz.
       Values below lower limit are set to 0.0 when converted to rainfall and above to missing.
        If None no limits are applied.
    :param coarsen: dict for coarsening. If None no coarsening done
    :param coarsen_method: method to coarsen by

    Values above this are set to missing.  If set var_speckle will be computed
    :param bounds_vars:  tuple of variables that are bounds
    :param region -- region to select from.
    :param to_rain -- if set convert reflectivity to rain using these co-efficients. Happens after dbz_ref_limits used.
    :param calibration -- if not none then apply calibration to reflectivity data prior to any other changes,
    :param load_kwargs: kwargs for loading in read_radar_zipfile

    :return:dataset or None
    """
    if isinstance(path, str):
        path = pathlib.Path(path)  # convert to a path

    if not path.exists():
        raise ValueError(f"{path} does not exist")
    radar_dataset = read_radar_zipfile(path, first_file=first_file,
                                              concat_dim=concat_dim, region=region,
                                              **load_kwargs)

    # drop cases where entire field is missing
    if radar_dataset is None:  # no data retrieved.
        my_logger.warning(f'No data for {path}')
        return None
    got_ref = 'reflectivity' in radar_dataset.variables
    if got_ref:
        L = radar_dataset.reflectivity.isnull().all(['x', 'y'])
        if L.sum() > 0:
            bad_times = L[concat_dim][L]
            my_logger.warning(f'All data missing for times: {bad_times.values[[0, -1]]}')
            for time in bad_times:
                my_logger.debug(f'All data missing for time {time}')
            radar_dataset = radar_dataset.where(~L, drop=True)
    if len(radar_dataset) == 0:
        my_logger.warning(f'No data for {path}')
        return None
    # sort variables so all dimensions are monotonically increasing.

    result = dict()
    for var in radar_dataset.data_vars:
        v = radar_dataset[var]
        for d in list(v.dims):
            nd = v[d].size
            v = v.sortby(d).drop_duplicates(d)  # sort and remove duplicates for this dim.
            if v[d].size != nd:
                raise ValueError(f'Removed duplicates for {var} on {d} from {path} size was {nd} and is now {v[d].size}')


        result[var] = v
    my_logger.debug(f'Sorted variables {list(result.keys())} ')
    radar_dataset = xarray.Dataset(result)

    # do some specials for reflectivity
    v = 'reflectivity'
    if got_ref:
        with xarray.set_options(keep_attrs=True):
            units = lc_none(radar_dataset[v].attrs, 'units')
            std_name = lc_none(radar_dataset[v].attrs, 'standard_name')
            if std_name != 'equivalent_reflectivity_factor':
                raise ValueError(f'Std name for reflectivity is {std_name} not equivalent_reflectivity_factor')
            # count number of missing values but only for reflectivity data
            miss_var = 'count_' + str(v) + '_missing'
            vars_non_time = set(list(radar_dataset[v].dims)) - {concat_dim}
            mv = radar_dataset[v].isnull()
            mv = mv.sum(vars_non_time)
            mv = mv.assign_attrs(units='', extra='Count of missing values')
            radar_dataset[miss_var] = mv
            # apply calibration adjustment if provided.
            if calibration is not None:
                for indx, row in calibration.iterrows():
                    L = (radar_dataset[concat_dim] <= row['max_time'] )& (radar_dataset[concat_dim] >= row['min_time'])
                    if L.any():
                        radar_dataset[L][v] = radar_dataset[L][v] - row['calibration_offset']
                        my_logger.debug(f'Applied calibration {row} to {L.sum()} times in {v}')
                        radar_dataset[v].attrs['calibration_offset'] = row['calibration_offset']
                raise NotImplementedError('Calibration not yet tested')
            # set values below threshold to 0 and above to missing for reflectivity
            L0 = None
            if (dbz_ref_limits is not None) and (units == 'dbz') and (std_name == 'equivalent_reflectivity_factor'):
                L0 = radar_dataset[v] < dbz_ref_limits[0]
                L1 = radar_dataset[v] > dbz_ref_limits[1]
                vars_non_time = set(list(L1.dims)) - {concat_dim}
                miss_var = 'count_' + str(v) + '_high'
                radar_dataset[miss_var] = L1.sum(vars_non_time). \
                    assign_attrs(units='', extra='Count of values set missing as > thresh',
                                 threshold_dbz=dbz_ref_limits[1])  # fraction of values > thresh

                if L1.sum() > 0:  # got some values above the max thresh
                    radar_dataset[v] = radar_dataset[v].where(~L1, other=np.nan)  # above threshold nan
                    my_logger.debug(f'Set {L1.values.sum():,} values above {dbz_ref_limits[1]} to missing for {v}')
            if units == 'dbz':
                radar_dataset[v] = 10 ** (radar_dataset[v] / 10.)  # convert from DBZ to Z
                if L0 is not None:  # have a mask for 0
                    radar_dataset[v] = radar_dataset[v].where(~L0, other=0.0).assign_attrs(
                        zero_dbz=dbz_ref_limits[0])  # below threshold 0
                    my_logger.debug(f'Set {L0.values.sum():,} values below  {dbz_ref_limits[0]} to 0 ')
                radar_dataset[v].attrs['units'] = 'mm**6/m**3'
            if to_rain is not None:
                radar_dataset[v] = (radar_dataset[v] ** to_rain[1]) * to_rain[0]
                radar_dataset[v].attrs.update(units='mm/h', standard_name='rainfall_rate',
                                              long_name='Ranfall_rate computed from ' +
                                                        radar_dataset[v].attrs.get('long_name', ''))
                my_logger.debug(f'Converted {v} to rain rate using {to_rain}')

    if coarsen is not None:  # coarsen the data
        radar_dataset = coarsen_ds(radar_dataset, coarsen, bounds_vars=bounds_vars,
                                          coarsen_method=coarsen_method, check_finite=check_finite)#,
        #                                 speckle_vars=speckle_vars)



    if to_rain is not None:  # fix names -- convert reflectivity to  rain_rate
        variables = [v for v in radar_dataset.data_vars if 'reflectivity' in v]
        for v in variables:
            newname = str(v).replace('reflectivity', 'rain_rate')
            da_name = str(radar_dataset[v].name).replace('reflectivity', 'rain_rate')
            radar_dataset[newname] = radar_dataset[v].rename(da_name)
            my_logger.debug(f'Renamed {v} to {newname} with name {da_name}')
        radar_dataset = radar_dataset.drop_vars(variables)

    radar_dataset = radar_dataset.compute() # actually do the computation.
    return radar_dataset



def read_radar_zipfile_old(
        path: pathlib.Path,
        concat_dim: str = 'valid_time',
        first_file: bool = False,
        region: typing.Optional[typing.Dict[str, slice]] = None,
        file_pattern: str = '*.nc',
        try_mf:bool = True,
        **load_kwargs
) -> typing.Optional[xarray.Dataset]:
    """
    Read netcdf data from a zipfile containing lots of netcdf files
    Args:
        :param path: Path to zipfile
        :param concat_dim: dimension to concatenate along
        :param bounds_vars: tuple of variables that are bounds
      :param first_file: If True only read in the first file
      :param region -- region to extract data from
      :param file_pattern: pattern to match files default is *.nc
    :param **load_kwargs: kwargs to be passed to xarray.open_mfdataset
    Returns: xarray dataset or None if nothing successfully read.

    """

    my_logger.debug(f'Unzipping and reading in data {memory_use()} for {path}')
    with tempfile.TemporaryDirectory() as tdir:
        # times on linux workstation
        zipfile.ZipFile(path).extractall(tdir)  # extract to temp dir 0.16 seconds
        files = list(pathlib.Path(tdir).glob(file_pattern))  #  0.0 seconds
        if first_file:
            files = files[0:1]
        if load_kwargs.get('combine') == 'nested':
            load_kwargs.update(concat_dim=concat_dim)
        read_data = False
        datasets = []
        if try_mf:
            try:
                ds = xarray.open_mfdataset(files, **load_kwargs)
                read_data = True
            except (RuntimeError,ValueError) as error:
                my_logger.warning(
                    f"Error reading in {files[0]} - {files[-1]} {error} {type(error)}. Trying again loading individual files"
                )
                time.sleep(0.1)  # sleep a bit and try again with loading
        if not read_data:

            load_args = load_kwargs.copy()
            # drop things that don't work with load!
            for key in ['combine', 'concat_dim', 'parallel']:
                if key in load_args:
                    load_args.pop(key)
            for file in files:  # loop over files loading each one. If get a failure complain and skip.
                try:
                    ds = xarray.open_dataset(file, **load_args)
                    datasets.append(ds)
                except (IOError):
                    my_logger.warning(f"Error reading in {file}  -- skipping")
            if len(datasets) == 0:
                return None
            ds = xarray.concat(datasets, concat_dim)  #

        # check have not got zero len dims on region.
        if region is not None:
            ds = ds.sel(**region)
            bad_dims = [rname for rname in region.keys() if ds.sizes[rname] == 0]
            if len(bad_dims) > 0:
                datasets.clear()
                ds.close()  # close any file managers attached to the aggregate dataset.
                raise ValueError('Following dimensions have zero length: ' + ','.join(bad_dims))

        if first_file:
            ds = ds.drop_vars(concat_dim, errors='ignore')  # drop the concat dim as only want the first value
        # check dimension sizes are OK

        ds = ds.compute()  # materialize before temp dir cleanup.
        # In fallback mode keep explicit closes for each source file handle.
        for one_ds in datasets:
            try:
                one_ds.close()
            except Exception:
                pass
        datasets.clear()
        ds.close()  # close any file managers attached to the aggregate dataset.
        my_logger.debug('Read in data. Cleaning tempdir')

    # fix y_bounds which is in reverse order from x_bounds.
    var = 'y_bounds'
    if var in ds.data_vars:
        v = ds[var]
        ds[var] = xarray.concat([v.isel(n2=1).assign_coords(n2=0), v.isel(n2=0).assign_coords(n2=1)], dim='n2')

    if not first_file:
        my_logger.debug(f'read in {len(ds[concat_dim])} times from {path} {memory_use()}')
    return ds


import fnmatch
import io
def read_radar_zipfile(
        path: pathlib.Path,
        concat_dim: str = 'valid_time',
        first_file: bool = False,
        region: typing.Optional[typing.Dict[str, slice]] = None,
        file_pattern: str = '*.nc',
        datatree:bool = False,
        attrs:bool = False,
        sort_coords:bool = True,
        attrs_to_dataArray:typing.Optional[list[str]] = None,
        **load_kwargs
) -> typing.Optional[typing.Union[xarray.Dataset,xarray.DataTree,dict]]:
    """
    Read netcdf data from a zipfile containing lots of netcdf files
    Args:
        :param path: Path to zipfile
        :param concat_dim: dimension to concatenate along
        :param bounds_vars: tuple of variables that are bounds
      :param first_file: If True only read in the first file
      :param region -- region to extract data from
      :param file_pattern: pattern to match files default is *.nc
      :param datatree -- If true read in data as a datatree.
      :param attrs: If True return only the attributes. Only works when first_file is True
      :param sort_coords -- If true sort co-ords to be monotonically increasing.
      :param attrs_to_dataArray -- list of attributes to convert to dataArray. Only works when first_file is False
    :param **load_kwargs: kwargs to be passed to xarray.open_mfdataset
    Returns: xarray dataset or None if nothing successfully read.

        Members are decompressed directly into in-memory BytesIO buffers rather than
    being extracted to a temporary directory. This eliminates intermediate disk
    writes and is typically faster when the OS temp dir is on SSD. [This part AI generated]

    Requires ``h5netcdf`` (for NetCDF4/HDF5 members) or ``scipy`` (for NetCDF3).

    """

    my_logger.debug(f'Unzipping and reading in data {memory_use()} for {path}')
    if datatree and not first_file:
        raise NotImplementedError('Datatree not yet implemented for multi-file read')
    if attrs and not first_file:
        raise NotImplementedError('Attributes not yet implemented for multi-file read')
    datasets=[]


    load_args = load_kwargs.copy()
    # drop things that don't work with load!
    for key in ['combine', 'concat_dim', 'parallel']:
        if key in load_args:
            load_args.pop(key)
    drop_vars = load_args.pop('drop_vars',[])
    # as we are using hdf5netcdf reader drop_vars is not recognized  in open.
    # So we need to drop these manually after opening.
    if 'phony_dims' not in load_args:
        load_args['phony_dims'] = 'sort' # needed to stop warnings from xarray.open_dataset

    with zipfile.ZipFile(path) as zf:
        names = [n for n in zf.namelist() if fnmatch.fnmatch(n, file_pattern)]
        if first_file:
            names = names[:1]
        for name in names:
            raw = zf.read(name)  # decompress into bytes
            buf = io.BytesIO(raw)  # wrap as file-like
            try:
                if datatree:
                    dtree = xarray.load_datatree(buf, engine='h5netcdf', **load_args)
                    dtree.close()
                    return dtree # read it in and return immediately
                else:
                    ds = xarray.open_dataset(buf, engine='h5netcdf', **load_args)
                    ds = ds.drop_vars(drop_vars,errors='ignore')

                    if attrs_to_dataArray is not None:
                        vars_converted = []
                        for var in attrs_to_dataArray:
                            if var in ds.attrs:
                                vars_converted+=[var]
                                ds[var] = xarray.DataArray(float(ds.attrs.pop(var)),name=var)
                        my_logger.debug(f'Converted {vars_converted} to dataArray')
                    if sort_coords and (concat_dim in ds.coords):
                        ds = ds.sortby(concat_dim)

                    if sort_coords:
                        # sort variables so all dimensions so are monotonically increasing.
                        result = dict()
                        for variab in list(ds.data_vars):
                            v = ds[variab]
                            for d in list(v.dims):
                                nd = v[d].size
                                v = v.sortby(d).drop_duplicates(d)  # sort and remove duplicates for this dim.
                                if v[d].size != nd:
                                    my_logger.warning(f'Removed duplicates for dim {d} on {variab}  from {path}/{name}. Orig: {nd} Now:{v[d].size}')

                            result[variab] = v

                        ds = xarray.Dataset(result).assign_attrs(ds.attrs)



                if region is not None:
                    ds = ds.sel(**region)
                    bad_dims = [rname for rname in region.keys() if ds.sizes[rname] == 0]
                    if len(bad_dims) > 0:
                        ds.close()  # close any file managers attached to the aggregate dataset.
                        raise ValueError('Following dimensions have zero length: ' + ','.join(bad_dims))
                if (concat_dim not in ds.coords): # potentially fix time coords to avoid a UserWarning
                    # add in concat_dim to the coords.
                    ds = ds.set_coords(concat_dim).expand_dims(concat_dim)#.drop_vars(concat_dim,errors='ignore')


                datasets.append(ds.load())  # materialise before buf goes away
                ds.close()
            except (OSError, IOError) as e:
                my_logger.warning(f"Error reading {name} from {path}: {e} -- skipping")

    if not datasets: # nothing found
        my_logger.warning(f'No data found in {path}')
        return None
    datasets = xarray.concat(datasets, concat_dim,data_vars='all')  #


    # fix y_bounds which is in reverse order from x_bounds.
    var = 'y_bounds'
    if var in ds.data_vars:
        v = datasets[var]
        datasets[var] = xarray.concat([v.isel(n2=1).assign_coords(n2=0), v.isel(n2=0).assign_coords(n2=1)], dim='n2',data_vars='all')

    if not first_file:
        my_logger.debug(f'read in {len(datasets[concat_dim])} times from {path} {memory_use()}')

    return datasets


def read_radar_file(path: pathlib.Path | str) -> pd.DataFrame:
    """
    Read in radar data from a file.
    Args:
        :param path -- path to csv file
    """
    df = pd.read_csv(path, index_col='id_long', parse_dates=['postchange_start', 'prechange_end'],
                     dayfirst=True, na_values='-',
                     true_values=['Yes'],
                     dtype={'site_lat': np.float32, 'site_lon': np.float32, 'site_alt': np.float32}
                     )

    # Set NaN to False
    for col in ['dp', 'doppler']:
        df[col] = ~df[col].isnull()
    return df


def site_info(site: int|str) -> pd.DataFrame:
    """
    Get information on a site.
    Args:
        site: site to get info on. Provide site number or site name
    Returns: pandas series with information on site.
    """

    file = module_path/'meta_data' / 'long_radar_stns.csv'
    df = read_radar_file(file)
    if isinstance(site, str):
        # convert to site number
        site_no = site_numbers[site]
    else:
        site_no = site
    L = df.id == site_no
    meta = df[L]
    return meta


def read_acorn(
        site: int,
        retrieve: bool = False,
        what: typing.Literal['max', 'min', 'mean'] = 'mean'
) -> pd.Series:
    """
    Read in ACORN temperature data for a site.
    Args:

        site: site to read in
        what: What to retrieve (max, min or mean). If mean max and min will be retrieved and averaged
        retrieve: If True ignore local cache.


    Returns: pandas series
    """

    if what == 'mean':
        my_logger.debug('Computing mean from avg of max and min')
        minT = read_acorn(site, retrieve=retrieve, what='min')
        maxT = read_acorn(site, retrieve=retrieve, what='max')
        mean = ((minT + maxT) / 2.0).rename('mean')
        mean.attrs.update(var='mean temperature (degC)')
        return mean
    cache_dir = data_dir / 'acorn_data'
    cache_dir.mkdir(exist_ok=True, parents=True)
    filename = cache_dir / f'{site:06d}_{what}.csv'

    #  retrieve the data if needed
    if retrieve or (not filename.exists()):
        url = f'http://www.bom.gov.au/climate/change/hqsites/data/temp/t{what}.{site:06d}.daily.csv'
        my_logger.info(f"Retrieving data from {url}")
        headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 6.1; WOW64; rv:77.0) Gecko/20190101 Firefox/77.0'}
        # fake we are interactive...
        # retrieve data writing it to local cache.
        with requests.get(url, headers=headers, stream=True) as r:
            r.raise_for_status()
            with open(filename, 'wb') as f:
                for chunk in r.iter_content(chunk_size=8192):
                    f.write(chunk)

    df = pd.read_csv(filename, index_col='date', parse_dates=True)
    # extract the site number and name from the dataframe
    site_number = df.iloc[0, 1]
    site_name = df.iloc[0, 2]
    df = df.drop(index='NaT').iloc[:, 0]
    df.attrs.update(site_number=site_number, site_name=site_name, var=df.name)
    df = df.rename(what)
    return df


def list_vars(
        data_set: xarray.Dataset, prefix: str,
        show_dims: bool = False,
        show_attrs: bool = False,
        fract_nan: bool = False
) -> typing.List[str]:
    """
    List variables in a dataset with a given prefix
    Args:
        data_set: dataset
        prefix: prefix to search for
        show_dims: If True print out dimensions
        show_attrs: If True print out attributes
        fract_nan: If True show fraction of nan values
    Returns: list of variables with prefix
    """
    vars = [str(v) for v in data_set.data_vars if prefix in str(v)]
    for v in vars:
        sprint_str = ''
        if show_dims:
            sprint_str += f'{data_set[v].dims}'
        if show_attrs:
            sprint_str += f'{data_set[v].attrs}'
        if fract_nan:
            sprint_str += f'Fraction of NaNs {data_set[v].isnull().mean().values:.4f}'
        if len(sprint_str) > 0:
            print(f'{v} {sprint_str}')
    return vars


def gen_radar_projection(longitude: float, latitude: float, parallel_offset: float = 1.5) -> dict:
    proc_attrs = {
            "grid_mapping_name"            : "albers_conical_equal_area",
            "standard_parallel"            : np.round([latitude - parallel_offset, latitude + parallel_offset], 1),
            "longitude_of_central_meridian": longitude,
            "latitude_of_projection_origin": latitude,
            "false_easting"                : 0.0,
            "false_northing"               : 0.0,
            "semi_major_axis"              : 6378137.0,
            "semi_minor_axis"              : 6356752.31414
    }
    return proc_attrs


def radar_projection(attrs: dict) -> ccrs.Projection:
    """
    Create a projection from radar projection information.
    :param attrs: attributes containing projection information.
    :return: cartopy projection
    """

    kw_proj = attrs.copy()
    if kw_proj.pop('grid_mapping_name') != 'albers_conical_equal_area':
        raise ValueError("Only Albers Equal Area supported")
    globe = ccrs.Globe(semimajor_axis=kw_proj.pop('semi_major_axis'),
                       semiminor_axis=kw_proj.pop('semi_minor_axis')
                       )  # globe used.
    # rename some keys
    kw_proj['central_longitude'] = kw_proj.pop('longitude_of_central_meridian')
    kw_proj['central_latitude'] = kw_proj.pop('latitude_of_projection_origin')
    kw_proj['standard_parallels'] = kw_proj.pop('standard_parallel').tolist()
    proj_radar = ccrs.AlbersEqualArea(globe=globe, **kw_proj)

    return proj_radar


def add_long_lat_coords(data_set: xarray.Dataset) -> xarray.Dataset:
    """
    Add long/lat coords to a data set.
    Must contain a proj variable which is used to compute the projection. From that
    the long/lat coords are computed.
    Args:
        data_set:   dataset to add long/lat coords to.
    Returns: dataset with long/lat coords added
    """
    proj = radar_projection(data_set.proj.attrs)
    # get the lon & lat coords for the radar
    X, Y = np.meshgrid(data_set.x.values, data_set.y.values)
    coords = ccrs.PlateCarree().transform_points(src_crs=proj, x=X, y=Y)
    vars_xy = [v for v in data_set.data_vars if
               ('x' in data_set[v].dims) and ('y' in data_set[v].dims)]
    result = data_set.copy()
    for v in vars_xy:
        result[v] = result[v].assign_coords(longitude=(['x', 'y'], coords[:, :, 0]),
                                            latitude=(['x', 'y'], coords[:, :, 1]),
                                            )

    return result


def data_array_station_match(
        data_array: xarray.DataArray,
        projection: ccrs.Projection,
        station_metadata: pd.DataFrame,
        tolerance: typing.Optional[float] = None,
        array_coords: typing.Tuple[str, str] = ('x', 'y'),
        station_coords: typing.Tuple[str, str] = ('Longitude', 'Latitude')
) -> xarray.DataArray:
    """
    Extract radar dataset to the gauge locations.

    :param data_array: radar datat array to be extracted
    :param projection -- projection of the  data
    :param station_metadata:  metadata for station. Only Longitude & Latitude are used. Index used to name the data.
    :param tolerance: tolerance in units of projection for matching the data_array to the station cooords.
    :param array_coords: tuple of the names of the x and y coords in the data_array.
    :param station_coords: tuple of the names of the Longitude and Latitude in the station_metadata.
    :return: Data array of  data at the station locations
    """
    # work out the co-ords of the stations  in the  projection for the data_array
    station_coords = projection.transform_points(src_crs=ccrs.PlateCarree(),
                                                 x=station_metadata.loc[:, station_coords[0]],
                                                 y=station_metadata.loc[:, station_coords[1]]
                                                 )
    # construct the selector so can use "fancy" indexing.
    sel = dict()
    for ind, c in enumerate(array_coords):
        sel[c] = xarray.DataArray(station_coords[:, ind],
                                  dims='station', coords=dict(station=station_metadata.index)
                                  )
    match = data_array.sel(method='nearest', tolerance=tolerance, **sel)  # do the match

    return match


type_time_range = typing.Tuple[typing.Optional[str], typing.Optional[str]]


def read_gauge_metadata(
        radar_coords: np.ndarray,
        radius: float,
        time_range: type_time_range = (None, None)
) -> pd.DataFrame:
    """
    Read the gauge metadata file, extract the gauges within the radius of the radar
    :param radar_coords: coords as numpy array (longitude, latitude) of the radar
    :param radius: radius in m
    :param time_range: time range to extract the gauges.
        Extracted if the start date is greater than the first element and the end date is less than the second element.
    :return: pd.DataFrame
    """
    #TODO -- when ausLib has a root directory use that so can run this code from anywhere.
    all_metadata = read_gsdr_csv("meta_data/AU_GSDR_metadata.csv")
    earth_geo = cartopy.geodesic.Geodesic()
    pts = np.array([all_metadata.Longitude, all_metadata.Latitude]).T
    dist = earth_geo.inverse(radar_coords, pts)
    L = (dist[:, 0] < radius)
    with pd.option_context("mode.copy_on_write", True):
        radar_metadata = all_metadata[L]  # extract to  points close enough
        radar_metadata['Distance'] = dist[L, 0]
    if time_range[0] is not None or time_range[1] is not None:
        # filter on time.
        L = pd.Series(True, index=radar_metadata.index)
        if time_range[0] is not None:
            L = L & (radar_metadata['End_time'] >= time_range[0])  # Finish *after* the desired start date
        if time_range[1] is not None:
            L = L & (radar_metadata['Start_time'] <= time_range[1])  # Start *before* the desired end date
        radar_metadata = radar_metadata[L]
    return radar_metadata


def add_std_arguments(parser: argparse.ArgumentParser, dask: bool = True) -> None:
    """
    :param parser: parser to be modified.
    :param dask: If True add dask argument
    Add std arguments to a parser.
    These are:
    -v -- verbose
    --dask -- turn on dask. (if dask set)
    --mode -- one of io or cpu (or case variants)
    --max_cores -- max number of cores to use
    --log_file -- have a log file.
    --overwrite -- overwrite files.
    And  arguments for submitting jobs to a queue system.
    --submit -- submit to the queue system
    --queue -- queue to submit to
    --project -- project to submit to
    --storage -- storage options
    --time -- time to run for
    --cpus -- number of cpus to use.
    --memory -- memory to use
    --job_name -- job name
    --email -- email address to send job info to
    --log_base -- base name for q system logs
    --json_submit_file -- JSON file containing default options.
                   These are overwritten by command line args.
                   Keys are the same as the long form of the argument with -- removed.
                   Any keys ending in comment are also removed

    --setup_script -- script to run before running the command
    --holdafter -- hold job until the held after job has ran.
    --nodelist -- list of nodes to run on.
    --dryrun -- dry run only. Nothing will be submitted and script will exit
    --history_file -- store command in history file
    --purpose -- purpose of the job. Does nothing but put in log file
    --profile filename -- profile code saving data to named file
    Returns: nada

    """
    std = parser.add_argument_group('Standard')
    std.add_argument('--overwrite', action='store_true', help='Overwrite files')
    std.add_argument('-v', '--verbose', action='count', help='Verbose output', default=0)
    if dask:  # some codes don't want dask.
        std.add_argument('--dask', action='store_true', help='Start dask client')
        std.add_argument('--mode',choices=['io','cpu'], default='io',
                         help='Run mode. io: max threads, cpu: max workers')
        std.add_argument('--max_cores',type=int,help='Maximum number of cores to use')
    std.add_argument('--log_file',
                     help='Name of log file -- if provided. log info goes there as well as std out/err'
                     )



    # add a submit sub-command,
    # note that a value of '' means do not do anything. This is to allow checking for values we actually need
    submit = parser.add_argument_group('Submit. Only used if --submit set')

    submit.add_argument('--submit', help='Submit self to Q system', action='store_true')
    submit.add_argument('--queue', help='Queue to submit to')
    submit.add_argument('--project', help='Project to submit to')
    submit.add_argument('--storage', help='Storage options')
    submit.add_argument('--time', help='Time to run for', default='')
    submit.add_argument('--cpus', type=int, help='Number of nodes')
    submit.add_argument('--memory', help='Memory to use', default='')
    submit.add_argument('--job_name', help='Job name',default='')
    submit.add_argument('--email', help='Email address to send job info to', default='')
    submit.add_argument('--log_base', type=pathlib.Path, help='Base name for q system logs')
    submit.add_argument('--json_submit_file', type=pathlib.Path,
                        help='JSON file containing default options. These overwritten by command line args'
                        )
    submit.add_argument('--setup_script',
                        help='Script to run before running the command', type=pathlib.Path)
    submit.add_argument('--holdafter', help='Hold job until the held after job(s) have ran.', nargs='+')
    submit.add_argument('--dryrun', help='Dry run only. Nothing will be submitted and script will exit',
                        action='store_true'
                        )
    submit.add_argument('--nodelist', help='List of nodes to run on', nargs='+')
    submit.add_argument('--history_file', help='Store command in history file', type=pathlib.Path)
    submit.add_argument('--purpose', nargs='+', help='Purpose of the job. Does nothing but put in log file')
    submit.add_argument('--profile',type=pathlib.Path,
                     help='Profile code saving data to named file')

def gen_pbs_script(
        cmd_to_run: str,
        holdafter: typing.Optional[list[str]] = None,
        queue: typing.Optional[str] = None,
        project: typing.Optional[str] = None,
        storage: typing.Optional[str] = None,
        time: typing.Optional[str] = None,
        cpus: int = 1,
        memory: typing.Optional[str] = None,
        job_name: typing.Optional[str] = None,
        email: str = '',
        log_base: typing.Optional[pathlib.Path] = None,
        setup_script: typing.Optional[pathlib.Path] = None,
        node_list: typing.Optional[typing.Union[list[str],str]] = None,
        ) -> tuple[list[str], str]:
    """
    Generate a pbs qsub command and script to run it.
    Args:
        cmd_to_run: Name of the command to run.
        holdafter:  list of jobs taht shoud run before this one.
        queue: queue to submit to
        project: project to submit to
        storage: storage options
        time: time to run for
        cpus: number of cpus to use
        memory: memory to use
        job_name: name of job
        email: email to send to
        log_base:  log base file
        node_list: list of nodes to run on. Ignored for pbs
        setup_script:  script to run before running the command

    Returns:list of qsub command and the script to run.

    """
    # TODO merge gen_pbs_script and gen_slurm_script
    # generate the qsub command
    if holdafter is None:
        holdafter = []  # set it to empty list.
    # Check all required values are set.
    args = locals()
    none_vars = []
    allowed_none = ['project','storage','setup_script','node_list']
    for name, value in args.items():
        if (name not in allowed_none) and (value is None):
            my_logger.warning(f'Must set {name}')
            none_vars += [name]
    if len(none_vars) > 0:
        raise ValueError(f'Must set {" ".join(none_vars)} to values')
    if node_list is not None:
        raise ValueError('node_list not supported in pbs. Please implement.')
    qsub_cmd = ["qsub"]
    wd = pathlib.Path.cwd()  # where we are now.
    qsub_cmd.append('-')  # read from std in.
    my_logger.debug('qsub_cmd: ' + ' '.join(qsub_cmd))
    if len(job_name) > 15:
        job_name = job_name[0:14]  # must be less than 15 chars.
        my_logger.debug('Truncated job_name to 15 chars')
    # make the directory for logs
    log_base.parent.mkdir(exist_ok=True, parents=True)
    # check setup script exists
    if not setup_script.exists():
        raise FileNotFoundError(f'Setup script {setup_script} does not exist')
    # construct the PBS script
    log_stdout = log_base.with_name(log_base.name + '.out')
    log_stderr = log_base.with_name(log_base.name + '.err')
    cmd_str = f"""
#PBS -P {project}
#PBS -q {queue}
#PBS -l walltime={time}
#PBS -l storage={storage}
#PBS -l mem={memory}
#PBS -l ncpus={cpus}
#PBS -l jobfs=20GB
#PBS -l wd
#PBS -N {job_name}
#PBS -o {log_stdout}
#PBS -e {log_stderr}
"""
    if (len(email) > 0) and ('@' in email):
        cmd_str += f"""
#PBS -m e
#PBS -M {email}
    """
    if len(holdafter) > 0:
        cmd_str += f'#PBS -W depend=afterok:{":".join(holdafter)}\n'
    cmd_str += fr'''
export TMPDIR=$PBS_JOBFS
cd {wd} || exit # make sure we are in the right directory        
. {setup_script} # setup software and then run the command
cmd="{cmd_to_run}"
echo "Cmd is $cmd"
result=$($cmd)
echo $result
'''
    my_logger.debug('Cmd_str: ' + cmd_str)
    return qsub_cmd, cmd_str

def gen_slurm_script(
        cmd_to_run: str,
        holdafter: typing.Optional[list[str]] = None,
        queue: typing.Optional[str] = None,
        project: typing.Optional[str] = None,
        storage: typing.Optional[str] = None,  # Not used in SLURM
        time: typing.Optional[str] = None,
        cpus: int = 1,
        memory: typing.Optional[str] = None,
        job_name: typing.Optional[str] = None,
        email: str = '',
        node_list: typing.Optional[typing.Union[list[str],str]] = None,
        log_base: typing.Optional[pathlib.Path] = None,
        setup_script: typing.Optional[pathlib.Path] = None # not used in SLURM
        ) -> tuple[list[str], str]:


    """
    Generate a SLURM sbatch command and script to run it.

    This function was generated using AI based on the `gen_pbs_script` function,
    which was designed for PBS job submission. The structure and logic were adapted
    to work with SLURM. To reproduce this process, use an AI programming assistant
    (e.g., GitHub Copilot) and provide the `gen_pbs_script` function as input.

    Args:
        cmd_to_run: Name of the command to run.
        holdafter: List of jobs that should run before this one.
        queue: Partition (queue) to submit to.
        project: Project to submit to.
        storage: Storage options (not used in SLURM).
        time: Time to run for.
        cpus: Number of CPUs to use.
        memory: Memory to use.
        job_name: Name of the job.
        email: Email to send notifications to.
        node_list
        log_base: Base path for log files.
        setup_script: Script to run before executing the command.

    Returns:
        A tuple containing:
        - The sbatch command as a list of strings.
        - The SLURM script as a string.
    """
    # Metadata for Reproducibility:
    # Source Function: gen_pbs_script (provided in the project context).
    # Adaptation: Replaced PBS directives (#PBS) with SLURM directives (#SBATCH) and adjusted SLURM-specific options.
    # AI Tool: Generated using an AI programming assistant (e.g., GitHub Copilot).
    # Environment: Python 3.x, with pathlib, typing, and logging modules.
    # Purpose: To create a SLURM-compatible job submission script while maintaining the structure and logic of the original PBS function.
    if holdafter is None:
        holdafter = []  # Set it to an empty list.



    sbatch_cmd = ["sbatch"]
    wd = pathlib.Path.cwd()  # Current working directory.
    my_logger.debug('sbatch_cmd: ' + ' '.join(sbatch_cmd))

    if len(job_name) > 15:
        job_name = job_name[0:14]  # Truncate to 15 characters.
        my_logger.debug('Truncated job_name to 15 chars')

    # Make the directory for logs.
    log_base.parent.mkdir(exist_ok=True, parents=True)

    # Check if the setup script exists.
    if (setup_script is not None ) and (not setup_script.exists()):
        raise FileNotFoundError(f'Setup script {setup_script} does not exist')

    # Construct the SLURM script.
    log_stdout = log_base.with_name(log_base.name + '.out')
    log_stderr = log_base.with_name(log_base.name + '.err')
    # deal with the optional cases first
    cmd_str = '#!/bin/bash\n'
    if project is not None:
        cmd_str += f'#SBATCH --account={project}\n'
    if queue is not None:
        cmd_str += f'#SBATCH --partition={queue}\n'
    cmd_str += f"""
#SBATCH --time={time}
#SBATCH --mem={memory}
#SBATCH --cpus-per-task={cpus}
#SBATCH --job-name={job_name}
#SBATCH --output={log_stdout}
#SBATCH --error={log_stderr}
#SBATCH --export=ALL
"""
    if (len(email) > 0) and ('@' in email):
        cmd_str += f"""
#SBATCH --mail-type=END
#SBATCH --mail-user={email}
"""
    if node_list is not None:
        if isinstance(node_list, str):
            node_list = [node_list]
        cmd_str += f'#SBATCH --nodelist={",".join(node_list)}\n'
    if len(holdafter) > 0:
        cmd_str += f'#SBATCH --dependency=afterok:{":".join(holdafter)}\n'

    cmd_str += fr'''
export TMPDIR=$SLURM_TMPDIR
cd {wd} || exit # Ensure we are in the correct directory.
'''
    if setup_script is not None:
        cmd_str +=f'. {setup_script}\n'

    cmd_str +=f'''
cmd="{cmd_to_run}"
echo "Cmd is $cmd"
result=$($cmd)
echo $result
'''
    my_logger.debug('Cmd_str: ' + cmd_str)
    return sbatch_cmd, cmd_str


def detect_batch_system():
    """
    Detect the batch system available on the machine. Thatks chatGPT for this code!
    Returns:
        str: 'SLURM', 'PBS', or 'None' if neither is detected.
    """
    if shutil.which("sbatch"):
        return "SLURM"
    elif shutil.which("qsub"):
        return "PBS"
    else:
        return "None"




def process_std_arguments(args: argparse.Namespace,
                          default:typing.Optional[dict] = None,
                          files:typing.Optional[list[pathlib.Path]]=None
                          ) -> logging.Logger:
    """
    Process standard arguments. See add_std_arguments for setup.
    Args:
        args: arguments to be processed.
          Deals with verbose, log_file and dask and submission options
        default: default values for the submission options. Will be used if not set in args or json_submit_file
        files: list of files to be checked for existence.
        If provided and overwrite not set then raise error if all files exists. This is done prior to submitting a job
    Returns: logger
    """
    if default is None:
        default = {}
    # specials for default
    log_file = default.pop('log_file',None)
    if args.log_file is not None:
        log_file = args.log_file

    my_logger = setup_log(args.verbose, log_file)
    # log the args
    for name, value in vars(args).items():
        my_logger.info(f"Arg:{name} =  {value}")
    # see if files exist and overwrite not set.
    if (not args.overwrite) and (files is not None):
        exists = [f.exists() for f in files]
        if all(exists):
           my_logger.warning(f'All files {files} exists and --overwrite not set')
           sys.exit(errno.EEXIST) # exist with code for file already exists
    # deal with submission.
    if args.submit:
        my_logger.debug('Submitting job')


        # remove some specific things which get done as part of submission
        # currently submit (don't want it to submit again), dryrun (don't want to dryrun !) and
        # setup_script (as that gets done as part of the submission), profiling -- will run cmd with profiling if asked.

        cmd = [c for c in sys.argv if not (c.startswith('--submit') or c.startswith('--dryrun') )]
        # if profile is set then modify cmd
        if args.profile: # no need to remove it as it is in the submit group which won't do anything unless --submit set.
            cmd = ['python',  '-m','cProfile','-o',str(args.profile)] + cmd
        # remove setup_script
        # Find the position of the string that starts with '--setup_script'
        position = next((i for i, s in enumerate(cmd) if s.startswith('--setup_script')), None)
        if position is not None:
            cmd = cmd[:position] + cmd[position + 2:]  # remove the setup_script and its argument
        # add in log_file if not in args
        if args.log_file is None and log_file is not None:
            cmd = cmd + ['--log_file', str(log_file)]
        cmd = ' '.join(cmd)  # remake the cmd.
        my_logger.info('Cmd is: ' + cmd)

        # generate the submission command and submit_cmd

        submit_args = dict(project=args.project, queue=args.queue, storage=args.storage,
                        time=args.time, cpus=args.cpus, memory=args.memory, job_name=args.job_name,
                        email=args.email, log_base=args.log_base,setup_script=args.setup_script,
                        node_list = args.nodelist,
                        ) # arguments relevant to submission.


        history_file = args.history_file
        # deal with json_submit_file
        json_submit_file = args.json_submit_file
        if json_submit_file is None:
            json_submit_file=default.get('json_submit_file')
        if json_submit_file:
            with open(json_submit_file) as f:
                json_args = json.load(f)
            # remove anything with a comment in it.
            keys = list(json_args.keys())  # need to get out keys as removing them
            for k in keys:
                if k.endswith('comment'):
                    del json_args[k]
                    my_logger.debug(f'removed {k} from json file')
            # convert things that should be paths from strings to paths
            # that will also expand any env vars and convert ~
            keys = ['setup_script', 'log_base', 'history_file']  # things that should be converted to paths
            for k in keys:
                try:
                    json_args[k] = expand(json_args[k])
                except KeyError:
                    pass
            # deal with history
            try:
                history_file = json_args.pop('history_file')
            except KeyError:
                pass  # no history file

            my_logger.debug(f'Updating {json_args} with submit_args')

            for k,v in json_args.items():
                if (k in submit_args.keys() and
                        (submit_args.get(k) is  None) or
                        (submit_args.get(k) == '')
                ):
                    my_logger.debug(f'Updating args {k} with {v} from json file')
                    submit_args[k] = v

            if submit_args['cpus'] > 1 and not args.dask:
                my_logger.warning('Setting cpus to 1 as not using dask. Waiting for 5 seconds.')
                submit_args['cpus'] = 1
                time.sleep(5)  # so can see the warning
        for k,v in default.items():
            if k == 'json_submit_file':
                continue # json_submit_file is special! See above
            if submit_args.get(k) in [None,'']:
                submit_args[k] = v # update the value with default if None, not set or ''
                my_logger.debug(f'Set {k} to {v} from default as not set')

        batch_sys = detect_batch_system()
        submit_batch_cmd = ['']

        if batch_sys == 'SLURM':
            submit_batch_cmd, cmd_str = gen_slurm_script(cmd, holdafter=args.holdafter, **submit_args)
        elif batch_sys == 'PBS':
            submit_batch_cmd, cmd_str = gen_pbs_script(cmd, holdafter=args.holdafter, **submit_args)
        elif args.dryrun:
            my_logger.info(f'Doing dryrun. Not submitting job. Detected batch system is {batch_sys}')
        else:
            raise ValueError(f'Do not know what to do with batch system {batch_sys}')
        if not args.dryrun:  # actually run the job
            my_logger.info('Running: ' + ' '.join(submit_batch_cmd))
            # if we have a history file append to it.
            if history_file is not None:
                history_file.parent.mkdir(exist_ok=True, parents=True)  # make directory if needed
                with open(history_file, 'a') as f:
                    print(str(datetime.now(UTC)) + ': ' + cmd, file=f)
            import subprocess
            result = subprocess.run(submit_batch_cmd, input=cmd_str, text=True, capture_output=True)
            if result.returncode != 0:
                my_logger.warning(f'Error submitting job stdout: {result.stdout}')
                my_logger.warning(f'Error submitting job stderr: {result.stderr}')
            result.check_returncode()
            my_logger.warning(f'Output from {submit_batch_cmd} is {result.stdout}')
            if len(result.stderr) > 0:
                my_logger.warning(f'Stderr from {submit_batch_cmd} is {result.stderr}')
            jobid = result.stdout
            if batch_sys == 'SLURM':
                jobid = jobid.split(' ')[-1]
            print(jobid)  # so can get the job id.
        else:
            print("fake_job.999999")
        my_logger.debug('Submitted so exiting')
        sys.exit(0)

    try:
        if args.dask:
            dask_client(mode=args.mode.lower(),max_cores=args.max_cores)
    except AttributeError:  # no dask
        my_logger.debug('No dask setup')
    return my_logger


def setup_log(
        verbose_level: int,
        log_file: typing.Optional[str] = None
) -> logging.Logger:
    """
    Set up logging
    Args:
        verbose_level: level of verbosity
        log_file: log file to write to if not None

    Returns: logger
    """
    if verbose_level > 1:
        level = 'DEBUG'
    elif verbose_level > 0:
        level = 'INFO'
    else:
        level = 'WARNING'
    init_log(my_logger, level=level, log_file=log_file, mode='w')
    return my_logger


def sample_events(
        data_set: xarray.Dataset,
        nsamples: int = 100,
        rng: np.random.BitGenerator = None,
        dim: str = 'EventTime',
        dim2: str = 'quantv'
) -> xarray.Dataset:
    """
    Sample events with replacement from a data array
    Args:
        data_set: xarray data set
        nsamples: number of bootstrap samples to take
        rng: random number generator
        dim: dimension over which to apply dropna and sampling.
        dim2: dim over which to randomly sample.
    Returns: xarray data array
    """
    if rng is None:
        rng = np.random.default_rng()
    ds = data_set.dropna(dim)
    npts = ds.EventTime.size
    locs = rng.integers(0, npts, size=(nsamples, npts))  # boot strap samples.
    # wrap it up in  data array to allow fancy indexing
    coords = dict(bootstrap_sample=np.arange(0, nsamples), index=np.arange(0, npts))
    locs = xarray.DataArray(locs, coords=coords)
    ds = ds.isel({dim: locs})  # and sample at dim
    # pick random dim2 samples for each case and collapse
    rand_index = rng.integers(1, len(data_set[dim2]) - 2, size=(nsamples, npts))  # don't want the min or max quantiles
    rand_index = xarray.DataArray(rand_index, coords=(ds.bootstrap_sample, ds.index))
    ds = ds.isel({dim2: rand_index}).drop_vars([dim, dim2])
    return ds


def sample_events2(
        data_set: xarray.Dataset,
        nsamples: int = 100,
        rng: np.random.BitGenerator = None,
        dim: str = 'EventTime',

) -> xarray.Dataset:
    """
    Sample events with replacement from a data array
    Args:
        data_set: xarray data set
        nsamples: number of bootstrap samples to take
        rng: random number generator
        dim: dimension over which to apply dropna and sampling.
        dim2: dim over which to randomly sample.
    Returns: xarray data array
    """
    if rng is None:
        rng = np.random.default_rng()
    ds = data_set.dropna(dim)
    npts = ds.EventTime.size
    locs = rng.integers(0, npts, size=(nsamples, npts))  # boot strap samples.
    # wrap it up in  data array to allow fancy indexing
    coords = dict(bootstrap_sample=np.arange(0, nsamples), index=np.arange(0, npts))
    locs = xarray.DataArray(locs, coords=coords)
    ds = ds.isel({dim: locs})  # and sample at dim

    return ds

# no longer used.
# def comp_radar_fit(
#         dataset: xarray.Dataset,
#         cov: typing.Optional[list[str] | str] = None,
#         n_samples: int = 100,
#         bootstrap_samples: int = 0,
#         rng_seed: int = 123456,
#         file: typing.Optional[pathlib.Path] = None,
#         bootstrap_file: typing.Optional[pathlib.Path] = None,
#         recreate_fit: bool = False,
#         name: typing.Optional[str] = None,
#         extra_attrs: typing.Optional[dict] = None,
#         use_dask: bool = False
# ) -> tuple[xarray.Dataset, typing.Optional[xarray.Dataset]]:
#     """
#     Compute the GEV fits for radar data. This is a wrapper around the R code to do the fits.
#     Args:
#
#         dataset: dataset
#         cov: List of covariate names. Extracted from dataset.
#         n_samples: number of samples for random selection
#         bootstrap_samples:  Number of samples for bootstrap calculation. If 0 no bootstrap is done.
#         rng_seed: seed for random number generator
#         file: file for output
#         bootstrap_file: file for bootstrap output
#         recreate_fit: if True recreate the fit
#         name:  name of dataset. _bs will be appended for bootstrap fit
#         extra_attrs: any extra attributes to be added
#         use_dask: If True use dask for the computation.
#
#     Returns:fit
#
#     """
#     # doing this at run time as R is not always available.
#
#     from R_python import gev_r
#     if isinstance(cov, str):
#         cov = [cov]  # convert it to a list.
#     if (file is not None) and file.exists() and (
#             not recreate_fit):  # got a file specified, it exists and we are not recreating fit
#         fit = xarray.load_dataset(file)  # just load the dataset
#         if (bootstrap_file is not None) and bootstrap_file.exists() and (
#                 not recreate_fit):  # got a file specified, it exists and we are not recreating fit
#             bs_fit = xarray.load_dataset(bootstrap_file).mean('sample')  # just load the dataset
#             return fit, bs_fit  # can now return the fit and bootstrap fit
#
#     # normal stuff
#     rng = random.default_rng(rng_seed)
#     rand_index = rng.integers(1, len(dataset.quantv) - 2, size=n_samples)  # don't want the min or max quantiles
#     coord = dict(sample=np.arange(0, n_samples))
#     ds = dataset.drop_vars('Observed_temperature', errors='ignore').isel(quantv=rand_index). \
#         rename(dict(quantv='sample')).assign_coords(**coord)
#     if use_dask:
#         my_logger.debug(f'Chunking data for best est  {memory_use()}')
#         samp_chunk = max(n_samples // 10, 1)
#         ds = ds.chunk(sample=samp_chunk, resample_prd=1, EventTime=-1)  # parallelize over sample
#         print(ds.chunksizes)
#         #ds = ds.compute()
#         my_logger.debug(f'Rechunked data for best est  {memory_use()}')
#     cov_rand = None
#     if cov is not None:
#         cov_rand = [ds[c] for c in cov]
#
#     wt = ds.count_cells
#     mx = ds.max_value
#     my_logger.debug('Doing GEV fit')
#     fit = gev_r.xarray_gev(mx, cov=cov_rand, dim='EventTime', weights=wt, verbose=True,
#                            recreate_fit=recreate_fit, file=file, name=name, extra_attrs=extra_attrs,
#                            use_dask=use_dask
#                            )
#     my_logger.debug('Done GEV fit')
#
#     if bootstrap_samples > 0:
#         my_logger.info(f"Calculating bootstrap for {name} {memory_use()}")
#         # loop over bootstrap samples and then concat together at the end.
#         # generating all the samples produces a very large mem object and requires data
#         # to be moved around. So don't bother...
#
#         ds_bs = ds.groupby('resample_prd').map(sample_events2,
#                                                rng=rng, nsamples=bootstrap_samples,
#                                                dim='EventTime'
#                                                ).drop_vars('EventTime')
#         if use_dask:
#             # chunking. Assuming running on small number of cores.  Say 10.
#             # so we want min number of chucks to give abotu 10.
#             bs_samp = max(bootstrap_samples // 10, 1)
#             samp_chunk = max(n_samples // 10, 1)
#             ds_bs = ds_bs.unify_chunks().chunk(
#                 sample=samp_chunk, bootstrap_sample=-1,
#                 resample_prd=1, index=-1
#             )  # parallelize and needs tuning
#             my_logger.debug(f'Rechunked data for bs calcs {memory_use()}')
#
#         cov_rand = None
#         if cov is not None:
#             cov_rand = [ds_bs[c] for c in cov]
#         my_logger.debug('Doing BS GEV fit')
#         bs_fit = gev_r.xarray_gev(ds_bs.max_value, cov=cov_rand, dim='index', weights=ds_bs.count_cells, verbose=True,
#                                   recreate_fit=recreate_fit, file=bootstrap_file, name=name + '_bs',
#                                   extra_attrs=extra_attrs, use_dask=use_dask
#                                   ).mean('sample')
#         my_logger.debug(f"Computed Bootstrap fits {memory_use()}")
#
#     else:
#         bs_fit = None
#
#     return fit, bs_fit


def write_out(
        data: xarray.Dataset | xarray.DataArray,
        outpath: pathlib.Path,
        time_unit: typing.Optional[str] = None,
        extra_attrs: typing.Optional[dict] = None,
        time_dim: typing.Optional[str] = 'time'
) -> xarray.Dataset | xarray.DataArray:
    """
    Write out data. Encoding and attributes are modified.
    :param data: data array or dataset to be written out
    :param time_unit: units of time.
    :param outpath: path where data is to be written to
    :param extra_attrs: extra attributes for the dataset
    :param time_dim: time dimension
    :return: data (modified input dataset)
    """
    data.load() # just in case!
    my_logger.debug(f"Loaded data")
    if extra_attrs is None:
        extra_attrs = {}
    if time_unit is None:
        time_unit = 'minutes since 1970-01-01'  # units for time in output files
    if time_dim is not None:
        data[time_dim].attrs.pop("units", None)
        data[time_dim].encoding.update(units=time_unit, dtype='float64')
    # deal with per variable encodings for type.
    encoding=dict()
    for var in data.data_vars:
        enc = {}
        kind = data[var].dtype.kind
        if kind ==  'm':# timedelta.
            enc['units']='nanoseconds'
        if len(enc) > 0:
            encoding[var] = enc


    data.encoding.update(zlib=True, complevel=4)
    

    data.attrs.update(extra_attrs)
    # add attributes for host, path and UTC time so we can (later) where file came from.
    attrs=dict(hostname=hostname, path=str(outpath))
    data.attrs.update(attrs,)
    # extract encodings from attrs. For now the on
    # make dir for output
    outpath.parent.mkdir(exist_ok=True, parents=True)
    data.to_netcdf(outpath, mode='w', format='NETCDF4', unlimited_dims=['time'],encoding=encoding)
    if not outpath.exists():
        raise ValueError(f'Failed to write data {outpath}')
    my_logger.debug(f'Wrote data to {outpath}')
    return data

import matplotlib
def std_fig_axs(fig_num,
                reduce_spline: bool = True,
                add_projection:bool = False,
                mosaic: typing.Optional[list[list[str]]] = None,
                xtime:bool = False,
                xlim:typing.Optional[tuple[typing.Any,typing.Any]] = None,
                regions: bool = False, **kwargs) \
        -> tuple[matplotlib.figure.Figure, matplotlib.axes.Axes]:
    """
    Create a standard figure and axes for plotting.
    Args:
        fig_num:num of figure
        reduce_spline: If True remove the top and right spines
        add_projection:Add projection info to the axes
        mosaic: List of names of the regions to be plotted.
        regions:Add the region names to the plots
        xtime: x axis is time with range between 1997-01-001 and 2025-03-01
        xlim: x limits.
        **kwargs: Passed through to the subplot_mosaic function

    Returns:

    """
    if mosaic is None:
        mosaic = [['Mornington', 'Cairns','BLANK'],
                  ['Grafton', 'Brisbane', 'Gladstone'],
                  ['Canberra', 'Sydney', 'Newcastle'],
                  ['Adelaide', 'Wtakone', 'Melbourne'],
                  ]
    rgn_names =[name for sublist in mosaic for name in sublist if name != 'BLANK']

    if regions:
        rnames = [r for r in region_names.keys() if r != 'EAus']
        # first remove blank
        mosaic = [[item for item in row if item != 'BLANK'] for row in mosaic]
        mosaic = [row + [rname] for row, rname in zip(mosaic, rnames) ]
        # add in EAus.
        mosaic[0].append('EAus')

    per_subplot_kw = kwargs.pop('per_subplot_kw', {})

    if add_projection:
        my_logger.info('Adding projection info')

        for name in rgn_names:
            # need the longitude and latitude for the radars.
            site_no = site_numbers[name]
            site_data = site_info(site_no).iloc[-1,:]
            radar_info = gen_radar_projection(longitude=site_data.site_lon,
                                              latitude=site_data.site_lat)
            proj = radar_projection(radar_info)
            if name not in per_subplot_kw:
                per_subplot_kw[name] = {} # make it an empty dict.
            per_subplot_kw[name].update(projection=proj)

    mosaic_args = dict(num=fig_num, clear=True, figsize=(7, 9),
                empty_sentinel='BLANK',per_subplot_kw=per_subplot_kw )  # default args,
    for k,v in kwargs.items():# update with any passed in args
        mosaic_args.update({k:v})

    layout = mosaic_args.get('layout')

    if (layout is not None) and ('gridspec_kw' in mosaic_args):
        my_logger.warning(f'layout {layout} not compatible with gridspec_kw. Dropping layout')
        mosaic_args.pop('layout') # drop it.
    elif layout is None and ('gridspec_kw' not in mosaic_args): # not specified and no grid spec
        mosaic_args['layout'] = 'constrained' # add in constrained layout
    else:
        pass # user specified it. Nothing to do.


    my_logger.debug('mosaic_args: ' + str(mosaic_args))
    # : tuple[, dict[typing.Hashable, matplotlib.axes.Axes]]
    fig:matplotlib.figure.Figure
    axes:dict[typing.Hashable, matplotlib.axes.Axes]
    (fig, axes) = plt.subplot_mosaic(mosaic,**mosaic_args)
    if reduce_spline:  # remove the top and right spines
        for ax in axes.values():
            ax.spines['top'].set_visible(False)
            ax.spines['right'].set_visible(False)
    if xtime and xlim is None:
        xlim = [np.datetime64('1997-01-01'), np.datetime64('2025-03-01')]
    if xlim is not None:
        for ax in axes.values():
            ax.set_xlim(xlim)
    return fig, axes

def read_process(sites:typing.Optional[list[str]]=None,
                 process:typing.Optional[typing.Callable[[xarray.Dataset,str],typing.Any]] = None,
                 conversion:str='_rain_melbourne',
                 seas_file_fn:typing.Optional[typing.Callable[[str],pathlib.Path]] = None,
                 save_dir:typing.Optional[pathlib.Path] = None) -> dict :
    """
    Read in the data for a site and process it with the function process
    :param sites: List of sites to process. If None then all sites will be processed
    :param conversion: Conversion used. name is site + conversion
    :param seas_file_fn: Function to get the file name for the season data. If None then use default which is
        ausLib.data_dir / f'processed/{name}/seas_mean_{name}_DJF.nc'
    :param process:Function to process the data. If None then do not process the data and just return it
    :param save_dir: Where to save the data. If None then do not save the data.
      Files, within this directory, are called {name}_processed.nc.
    :return: a dict of stuff indexed by names.


    """
    result=dict()
    # set up defaults
    if sites is None:
        sites = list(site_numbers.keys())

    if seas_file_fn is None: # no function provided so use default
        seas_file_fn = lambda name: data_dir / f'processed/{name}/seas_mean_{name}_DJF.nc'

    for site in sites:
        name = site + conversion
        seas_file = seas_file_fn(name)
        if not seas_file.exists():
            raise FileNotFoundError(f'No season  file for {site} with {seas_file}')
        ds = xarray.load_dataset(seas_file)
        my_logger.debug(f'Loaded {seas_file} for {name}')
        if process is None:
            result[name] = ds
        else:
            result[name]=process(ds,name)
    if save_dir is not None:
        save_dir.mkdir(exist_ok=True,parents=True)
        for location_name in result.keys():
            save_file = save_dir / f'{location_name}_processed.nc'
            result[location_name].to_netcdf(save_file)
            my_logger.debug(f'Saved {location_name} to {save_file}')
    return result


def comp_ratios(gev_parameters: xarray.Dataset, covariance: str | list[str] = 'temperatureanom') -> xarray.DataArray:
    """
    Compute the ratios of the GEV parameters.
    Args:
        gev_parameters: dataset of GEV parameters
        covariance: covariance (s) to use.
    Returns: xarray data array of the ratios
    """
    if isinstance(covariance, str):
        cov = [covariance]
    else:
        cov = covariance
    da=[]
    for p,c in itertools.product(['location','scale'],cov):
        dp = f'D{p}_{c}'
        ratio = (gev_parameters.sel(parameter=dp)/gev_parameters.sel(parameter=p)).assign_coords(parameter=dp)
        da.append(ratio)
    da=xarray.concat(da,dim='parameter')
    return da
import matplotlib.axes
def plot_radar_change(ax:matplotlib.axes.Axes,
                      radar_site:pd.DataFrame,
                      trmm:bool = False,
                      site_start:bool = False) -> None:
    """
    Plot the change times on an existing axis
    Args:
        ax: axis on which to plot
        radar_site: dataframe of radar site information. Each row corresponds to change at site
        trmm: If set True plot TRMM availability + orbit boost. GPM also plotted.
        site_start: If True plot the start time(s) for site radars.
    Returns:

    """

    lim = np.array(ax.get_ylim())
    x_limits = ax.get_xlim()
    x_limits = [x.replace(tzinfo=None) for x in dates.num2date(x_limits)] # assume UTC
    #y = 0.75 * lim[1] + 0.25 * lim[0]
    for name, r in radar_site.iterrows():
        x = np.datetime64(r['postchange_start'])
        if x_limits[0] <= x <= x_limits[1]:
            ax.axvline(x, color='k', linestyle='--')
            ax.text(x, 0.7, r.radar_type, transform=ax.get_xaxis_transform(),
                    ha='left', va='center', fontsize='x-small', rotation=90)
    if trmm: # plot TRMM range
        for d in ['1997-11-27','2001-06-08','2014-07-15']:
            ax.axvline(np.datetime64(d),color='green',linewidth=1.5,linestyle='--')
        d='2014-03-10' # guess for when  first data from GPMM is
        ax.axvline(np.datetime64(d),color='green',linewidth=1.5,linestyle='dashdot')

    if site_start: # plot start of site
        usite = radar_site.location.unique()[0]
        # and then try and rename
        renames = {'N.W. Tasmania (West Takone)':'WTakone'}
        if 'Tasmania' in usite:
            pass
            #breakpoint()
        for k,v in renames.items():
            if usite.startswith(k):
                usite = v



def fix_levels(radar_field:xarray.DataArray,levels:np.dtype[float|int]) -> xarray.DataArray:
    """
    Round radar levels (in dBZ) down to specified levels.
    Done so can run a case with fixed levels
    Afterwards the only values which are not NaN are those which are in the levels.
    Args:
        radar_field: xarray data array of the radar field
        levels: levels to use to map too.
    """

    # force levels to be monotonicly increasing
    levels.sort()

    conds = [ (radar_field >= levels[indx] ) & (radar_field < level) for indx,level in enumerate(levels[1:])] # array of fields. Will consume a lot of memory
    conds.append(radar_field >= levels[-1]) # add in the final condition for the top level.
    truncated = np.select(conds,levels,default=levels[0])

    truncated = xarray.DataArray(truncated,coords=radar_field.coords,dims=radar_field.dims,
                                 attrs=radar_field.attrs,name=radar_field.name)
    truncated = truncated.where(radar_field.notnull())
    hist = 'Truncated using truncated_levels '+radar_field.attrs.get('history','')
    truncated.attrs.update(truncated_levels=levels.tolist(),history=hist) # update the attrs

    return truncated


def concat_Dataset(datasets:list[xarray.Dataset],
                   concat_dim:str,
                   fill_value_int:int = -32768,
                   fill_value_str:str = 'Null',
                   fill_value_bool:bool  = False
                   #fill_value_fp:float = np.nan
                   ) -> xarray.Dataset:


    """
    Concat datasets. Handling missing datat for ints and strings.  Will modify input datasets via potentially fixing
      types of datarrays.

    """
    
    # setup dict of fill values
    default_fill_values= dict(i=fill_value_int,f=np.nan,
                              S=fill_value_str,U=fill_value_str,b=fill_value_bool,m=np.timedelta64('NaT'))
    fill_values=dict()
    dtypes = dict()
    for ds in datasets:
        my_logger.debug(f'Processing {ds.time[0].dt.strftime("%Y-%m-%d").item()} to {ds.time[-1].dt.strftime("%Y-%m-%d").item()}')
        for var_name,da in ds.data_vars.items():

            dtype = da.dtype
            new_kind = dtype.kind
            old_kind  = dtypes.get(var_name)
            if old_kind is not None:
                old_kind = old_kind.kind
            else:
                dtypes[var_name] = dtype # store the dtype for later.
            kind_change = (old_kind  is not None) and old_kind != new_kind
            if kind_change:
                my_logger.warning(f"Var: {var_name} has different kinds {old_kind} and {dtype.kind} in different datasets. Fixing")
                ds[var_name] = da.fillna(default_fill_values[old_kind]).astype(dtypes.get(var_name))


                #breakpoint()
            if var_name in fill_values: # already got it. So, nothing else to do.
                continue
            fill_values[var_name] = default_fill_values[dtype.kind]



    merged = xarray.concat(datasets, dim=concat_dim,data_vars='all',
                           join='outer',
                           fill_value=fill_values,coords='minimal').sortby('time')
    # Fix conversions and add encodings to merged dataset.
    for var_name,dtype in dtypes.items():
        if dtype.kind == 'i':  # integery
            fv = merged.attrs.get('null_value',fill_value_int)
            if merged[var_name].dtype.kind != 'i':
                my_logger.warning(f"Var: {var_name} expected to be int but is {merged[var_name].dtype}. Fixing.")
                merged[var_name] = merged[var_name].fillna(fv).astype(dtype) # fix


        elif dtype.kind in ['S','U'] : # stringy
            fv = merged.attrs.get('null_value',fill_value_str)
            if merged[var_name].dtype.kind not in ['S','U']:
                my_logger.warning(f"Var: {var_name} expected to be stringy but is {merged[var_name].dtype}")
                merged[var_name] = merged[var_name].fillna(fv).astype(dtype)
        else: # anything else no encoding needed.
            fv = None

        if fv is not None:
            # set attrs. write_out makes use of this.
            merged[var_name].attrs['null_value'] = fv

    return merged # return the merged dataset
        
def set_fill_null(da:xarray.DataArray) -> xarray.DataArray:
    """(
    set  values == da.attrs['_FillValue'] to np.nan (which converts da to float type)
    if da.attrs['_FillValue'] is not set then da is just returned.
    Args:
        da: dataArray

    Returns: dataArray

    """
    fv = da.attrs.get('null_value')
    if fv is not None:
        da = da.where(da != fv)
    return da
