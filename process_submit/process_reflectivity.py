#!/usr/bin/env python
# process reflectivity data. Iterates over data processing a month at a time worth of data.
import pathlib
import typing
import argparse
import numpy as np
import xarray
import ausLib
from ausLib import memory_use, my_logger, site_numbers
import pandas as pd
import multiprocessing


##

def extract_dbzlvl(metadata:xarray.Dataset) -> xarray.DataArray:
    """

    Args:
        metadata: dataset of metadata info

    Returns:

    """
    quantize_levels = metadata.rapic_DBZLVL.load().rename(dict(rapic_DBZLVL_index='qlevel'))  # now have quantize_levels


    floor = xarray.DataArray(
        np.full((quantize_levels.sizes["time"], 1), -32.0),
        dims=("time", 'qlevel'),
        coords={"time": quantize_levels["time"], "qlevel": [-1]},
    )
    quantize_levels = xarray.concat([quantize_levels, floor], dim="qlevel")
    quantize_levels = quantize_levels.sortby('qlevel').rename(time='valid_time')  # sort by qlevel and rename time,
    return quantize_levels

def empty_ds(example_da: xarray.DataArray, resample_prd: typing.List[str],
             non_time_variables: typing.Union[typing.List[str], str],
             vars_time: typing.Union[typing.List[str], str],
             no_resample_vars: typing.Optional[typing.Union[typing.List[str], str]] = None,
             ) -> xarray.Dataset:
    """
    Return an empty dataset
    :param resample_prd: list of resample periods
    :param example_da: Template dataArray to use for generating the empty dataset.
    :param non_time_variables: Variables that are floats so can be filled with Nan
    :param vars_time:Variables that are times and should be filled with NaT
    :param no_resample_vars -- list of variables that should not have a dimension resample_prd
    :return: dataset containing empty variables.
    """
    # deal with singleton vars
    if isinstance(non_time_variables, str):
        non_time_variables = [non_time_variables]
    if isinstance(vars_time, str):
        vars_time = [vars_time]
    if isinstance(no_resample_vars, str):
        no_resample_vars = [no_resample_vars]

    if no_resample_vars is None:
        no_resample_vars = []

    # generates vars
    result = dict()
    for var in non_time_variables:
        result[var] = example_da.where(False).rename(var)
    for var in vars_time:
        result[var] = example_da.where(False).rename(var).astype('<M8[ns]')
        result[var].attrs.pop('units', None)  # remove the units here.
    # add resample_prd as dim on
    for key in result.keys():
        if key not in no_resample_vars:
            result[key] = result[key].expand_dims(resample_prd=resample_prd)
    result = xarray.Dataset(result)
    return result


## summary_process def
def summary_process(data_set: xarray.Dataset,
                    mean_resample: typing.Union[typing.List[str], str, None] = None,
                    time_dim: str = 'time',
                    threshold: typing.Optional[float] = None,
                    rain_var: typing.Optional[str] = 'rain_rate',
                    min_fract_avg: float = 1.0,
                    max_sample_resolution: typing.Optional[pd.Timedelta] = None,
                    subsample: typing.Optional[pd.Timedelta] = None) -> typing.Optional[xarray.Dataset]:
    f"""
    Process data_set for max (and mean & time of max).

    Args:
        data_set: dataSet to be processed. 
        mean_resample: the resample period(s) to generate means. If not provided then resample prd is 1h
        rain_var:  The name of the rain variable to be processed
        time_dim: the name of the time dimension
        threshold: the threshold above which var is used in *_thresh dataArrays. 
        min_fract_avg: minimum fraction of data that must be available for a time period. 
          If less than this then the time period is dropped.
            If not provided All _thresh vars will be empty
        subsample: if set then resample the data to this period. If None then no resampling is done.
        max_sample_resolution: maximum sample resolution. 
          If set and the sample resolution is greater than max_sample_resolution 
          then sample_resolution will be set to this value.


    Returns:dataset containing summary values. These are:
         max_"rain_var", time_max_"rain_var",  mean_"rain_var", median_"rain_var",
         max, time of max, mean, median for values from resampled values. 
          median_"rain_var"_thresh median for values > rain_threshold.
          mean_rate_thresh mean for values > rain_thresh
    Also includes some count values.
            f'count_raw_{rain_var}_thresh: number of values above threshold before resampling
            f'count_raw_{rain_var}: number of raw values in time period.
            f'count_{rain_var}': count of resampled samples  
            f'count_max_{rain_var}': max number of samples in resample. 
    And the mean calibration value for the month. 


    """
    data_array = data_set[rain_var]
    time_bounds = [data_array[time_dim].min().values, data_array[time_dim].max().values]
    # if subsampling gen times
    if subsample:  # want to subsample the data.
        my_logger.info(f'Resampling to {subsample} time_bounds:{time_bounds} len: {len(data_array[time_dim])}')
        times = pd.date_range(start=time_bounds[0], end=time_bounds[1],
                              freq=subsample, inclusive='both')  # times wanted
        data_array = data_array.reindex({time_dim: times}, method='nearest', tolerance=subsample / 2)
    # remove slices where ALL data is missing
    L = data_array.isnull().all(['x', 'y'])  # All values missing mask in time.
    data_array = data_array.where(~L, drop=True)
    # and update the time_bounds
    time_bounds = [data_array[time_dim].min().values, data_array[time_dim].max().values]

    time_bounds = xarray.DataArray(time_bounds, dims='bounds').rename('time_bounds')
    time_str = f"{time_bounds.values[0]} - {time_bounds.values[1]}"
    if mean_resample is None:
        mean_resample = ['1h']
    if isinstance(mean_resample, str):
        mean_resample = [mean_resample]

    # set up empty result
    vars_to_gen = [f"max_{rain_var}", f"median_{rain_var}", f"mean_raw_{rain_var}",
                   f'mean_{rain_var}', f'count_raw_{rain_var}', f'count_raw_miss_{rain_var}'
                   ]
    if threshold is not None:  # add on threshold vars
        vars_to_gen += [f"median_{rain_var}_thresh", f"count_raw_{rain_var}_thresh",
                        f"mean_{rain_var}_thresh", f"count_{rain_var}_thresh"]
    # list of variables that won't have resample_prd included.
    no_resample_vars = [var for var in vars_to_gen if 'raw' in var]
    no_resample_vars += ['time_bounds', 'sample_resolution']

    result = empty_ds(data_array.isel({time_dim: 0}, drop=True), mean_resample,
                      vars_to_gen, f"time_max_{rain_var}",
                      no_resample_vars=no_resample_vars)
    # add in counts of samples
    dummy = xarray.DataArray(data=np.repeat(np.nan, len(mean_resample)),
                             coords=dict(resample_prd=mean_resample))
    for n in ['count', 'expected_samples']:  # any other vars that are time only for resample prds.
        result[f'{n}_{rain_var}'] = dummy
    # and time_bounds
    result['time_bounds'] = time_bounds
    count_raw = data_array[time_dim].count()
    result[f'count_raw_{rain_var}'] = count_raw
    result[f'count_raw_miss_{rain_var}'] = data_array.isnull().sum(time_dim)
    # add in time resolution and complain (but continue) if have values diff from median
    td = data_array.time.diff(time_dim)
    time_resoln = td.median().values
    if (max_sample_resolution is not None) and (time_resoln > max_sample_resolution):
        my_logger.warning(
            f"Sample resolution {time_resoln} > {max_sample_resolution}. Setting to {max_sample_resolution}")
        time_resoln = max_sample_resolution
    result['sample_resolution'] = time_resoln

    L = (td != time_resoln)
    if L.any():
        scale = np.timedelta64(1, 'm')
        res = time_resoln / scale
        bad_td = td.where(L, drop=True) / scale
        my_logger.warning(
            f"Time resolution not consistent -- median {res} mins. {len(bad_td)} bad values {np.unique(bad_td.values)}")
        for v in bad_td:
            my_logger.debug(f'{v.values} mins @ {v.time.values}')

    # check we have some data and if not exit!
    if int(count_raw) == 0:  # no values
        my_logger.warning(f"No data for {time_str}")
        return result
    bad = data_array.isnull().all(time_dim, keep_attrs=True)  # find out where *all* data null
    if bad.all():
        my_logger.error(f"All missing at {time_str}")
        return result

    my_logger.debug(f"Processing data for {time_str} {memory_use()}")
    # get on with processing data now!

    # check all values are finite.
    if np.isinf(data_array).any():
        raise ValueError('Inf values in data_array')
    if threshold:  # compute threshold vars.
        my_logger.debug('Computing threshold raw count')
        var_thresh_count = (data_array > threshold).sum(time_dim, skipna=True, min_count=1, keep_attrs=True)
        var_thresh_count.attrs.update(long_name=f'# times  >{threshold}')
        result[f'count_raw_{rain_var}_thresh'] = var_thresh_count
    var_mean = data_array.mean(time_dim, skipna=True, keep_attrs=True)
    result[f'mean_raw_{rain_var}'] = var_mean
    list_resamp_result = []  # list of datasets for each resample prd.
    for mn_resamp in mean_resample:
        rr = result.sel(resample_prd=mn_resamp).drop_vars(
            no_resample_vars)  # remove those vars that don't have resampling!
        resample_dict = {time_dim: mn_resamp, 'closed': 'right', 'label': 'right'}
        # for consistency with sub-daily precip -- time-samples are at the *end* of the record.
        mean_resamp = (data_array.resample(**resample_dict).mean(skipna=True).
                       expand_dims(resample_prd=[mn_resamp]))
        count_resamp = (data_array[time_dim].resample(**resample_dict).count().
                        expand_dims(resample_prd=[mn_resamp]))
        # work out the expected number of samples. If have less than this then mask the data.
        # Can have more as sample_resolution is the median estimator of the diff.
        expected_samps = np.floor(pd.to_timedelta(mn_resamp).total_seconds() / result['sample_resolution'].dt.seconds)
        expected_samps = expected_samps.assign_attrs(extra='Expected number of samples')
        ok = (count_resamp >= min_fract_avg * expected_samps.values)
        count_enough_samples = ok.sum(time_dim, keep_attrs=True). \
            assign_attrs(long_name='Count_samples',
                         extra='Number of samples with sufficient data')
        if count_enough_samples < 1:  # not enough data to compute a single time mean
            my_logger.warning(f'Not enough data to compute any time means for '
                              f'resample {mn_resamp} and times {time_str}')
            continue  # will get default values for this case.
        mean_resamp = mean_resamp.where(ok, drop=True)  # mask where have complete data
        # for max want to have consistent no of values.
        if np.isinf(mean_resamp).any():
            raise ValueError(f'Inf in mean_resamp')
        my_logger.debug(
            f"mean and count computed using {mn_resamp} for {time_str} {memory_use()}")

        # do the actual computation for this resampling period.
        if threshold:  # compute threshold vars.
            my_logger.debug(f'Computing thresholded variables for {mn_resamp}')
            m = mean_resamp > threshold  # mask for  threshold.
            mean_resamp_thresh = mean_resamp.where(m)
            count_thresh = m.sum(time_dim)
            count_thresh.attrs['long_name'] = f'Count of {rain_var} {mean_resample} > {threshold} '
            median_thresh = mean_resamp_thresh.median(time_dim, keep_attrs=True, skipna=True)
            mean_thresh = mean_resamp_thresh.mean(time_dim, keep_attrs=True, skipna=True)

            rr.update({
                f"median_{rain_var}_thresh": median_thresh,
                f"mean_{rain_var}_thresh": mean_thresh,
                f"count_{rain_var}_thresh": count_thresh
            })
        my_logger.debug(f'Computed threshold vars for {mn_resamp}')
        max_mean_resamp = mean_resamp.max(time_dim, keep_attrs=True, skipna=True)
        time_max_resamp = mean_resamp.idxmax(time_dim, keep_attrs=False, skipna=True)
        median_mean_resamp = mean_resamp.median(time_dim, keep_attrs=False, skipna=True)
        mean_mean_resamp = mean_resamp.mean(time_dim, keep_attrs=False, skipna=True)

        rr.update({
            f"max_{rain_var}": max_mean_resamp,
            f"median_{rain_var}": median_mean_resamp,
            f"mean_{rain_var}": mean_mean_resamp,
            f"time_max_{rain_var}": time_max_resamp,
            f'count_{rain_var}': count_enough_samples,
            f"expected_samples_{rain_var}": expected_samps
        })
        # check everything is finite
        bad_vars = []
        for key, var in rr.items():
            if np.isinf(var).any():
                bad_vars.append(key)
                my_logger.warning(f'Inf values in {key}')
        if len(bad_vars) > 0:
            raise ValueError(f'Inf values in {bad_vars}')
        list_resamp_result.append(rr)
    # end of looping over time resample periods
    if len(list_resamp_result) > 0:  # some  data to process

        rr = xarray.concat(list_resamp_result, dim='resample_prd')
        rr = rr.assign_coords(resample_prd=[str(s) for s in rr['resample_prd'].values])  # fix the coord values.
        result.update(rr)

    # sort out meta-data.
    variables = [v for v in result.variables]
    for k in variables:
        if k.startswith("time_"):
            comp = k.split('_')[1]
            result[k].attrs['long_name'] = 'time of ' + comp + " " + rain_var
            result[k].encoding.update(units='minutes since 1990-01-01T00:00')
        elif k.endswith("thresh"):
            comp = k.split('_')[0]
            result[k].attrs['long_name'] = comp + " " + rain_var + f'  > {threshold}'
        elif ('sample' in k) or (k in ['time_bounds']):  # vars to leave alone!
            pass
        else:
            comp = str(k).split('_')[0]
            result[k].attrs['long_name'] = comp + " " + rain_var

    result['threshold'] = threshold
    result['max_fraction'] = min_fract_avg
    # add on time.
    time = data_array[time_dim].mean()  # mean time
    time.attrs.update(data_array[time_dim].attrs)
    time.attrs['long_name'] = 'Time'
    result = result.expand_dims({time_dim: [time.values]})
    result.attrs.update(data_array.attrs)  # preserve initial metadata.
    # attribute variables have dimension ancil_time in them. There should only be one value.
    attr_vars = [var for var in data_set.data_vars if 'ancil_time' in data_set[var].dims]
    if attr_vars:
        attr_var = data_set[attr_vars].isel(ancil_time=0)
        attr_var = attr_var.expand_dims(time=result.time)  # add in time dim
        result = result.merge(attr_var)  # merge in attributes data.
    # now grab some extra vars from the initial data_set.
    vars = [var for var in data_set.data_vars if (time_dim in data_set[var].dims) and (var != rain_var)]
    vars_time = data_set[vars].mean(time_dim, keep_attrs=True).expand_dims(time=result.time)
    my_logger.debug(f'Adding mean of {vars} to result')
    result = result.merge(vars_time)
    # drop unwanted ancil_time
    result = result.drop_vars('ancil_time',errors='ignore')

    my_logger.info(f"Summaries computed for  {time_str} {memory_use()}")
    return result


##
def fix_spatial_units(ds: xarray.Dataset):
    """
    Fix up the spatial units in the dataset
     (x,y,x_bounds,y_bounds) are converted from km to m.
    :param ds: dataset for which x etc are to b converted. Replacement done in place.
    :return: Nada
    """
    for c in ['x', 'y', 'x_bounds', 'y_bounds']:  # convert all co-ords to m from km,
        if c not in ds.variables:  # don't have the variable, so skip further processing
            continue
        try:
            unit = ds[c].attrs['units']
        except KeyError:  # no units set
            unit = 'km'
            my_logger.debug(f'Set units on  {c} to  km')
        try:
            if unit == 'km':  # convert to m
                with xarray.set_options(keep_attrs=True):
                    ds[c] = ds[c] * 1000.0  # convert to meters
                ds[c] = ds[c].assign_attrs(units='m')
                my_logger.debug(f'Converted {c} to meters from km')
        except KeyError:
            pass

    return ds


def quantize_to_levels(values, levels):
    """
    Quantize values to levels. Nan values are returned as NaN.
    Args:
        values: Array of values to quantize.
        levels: Array of levels to quantize to.

    Returns:

    """
    levels = np.asarray(levels, dtype=float)
    levels = np.sort(levels)

    missing = np.isnan(values)

    idx = np.searchsorted(levels, values, side="right") - 1
    idx = np.clip(idx, 0, len(levels) - 1)

    out = levels[idx]
    out = np.where(missing, np.nan, out)

    return out


def xarray_quantize(dataArray: xarray.DataArray, levels: xarray.DataArray) -> xarray.DataArray:
    """

    Args:
        dataArray: dataArray to be quantized
        levels: levels to quantize to

    Returns: Quantized dataArray

    Uses apply_ufunc to quantize the dataArray to the specified level using the quantize_to_levels function, which finds the nearest level for each value in the dataArray.
    Output array has the same shape as the input dataArray and retains its attributes.

    """
    level_dims = tuple(dim for dim in levels.dims if dim not in dataArray.dims)
    if len(level_dims) == 0:
        raise ValueError(f"levels must have at least one dimension not in {dataArray.dims}")
    elif len(level_dims) > 1:
        raise ValueError(f"levels must have at most one dimension {levels.dims} not in {dataArray.dims}")
    level_dim = level_dims[0]
    # speed things up by specifiying the input core dims on the dataArray as those dims not in levels.
    # this reduces the number of calls to quantize_to_levels
    da_dims =  list(set(dataArray.dims)-set(levels.dims))
    quant = xarray.apply_ufunc(
        quantize_to_levels,
        dataArray,
        levels,
        input_core_dims=[da_dims, [level_dim]],
        output_core_dims=[da_dims],
        vectorize=True,
        dask="parallelized",
        output_dtypes=[float],
        keep_attrs=True,
    )
    hist = quant.attrs.get("history", "")
    hist += " Quantized using quantize_to_levels"
    quant.attrs.update(history=hist, levels=np.unique(levels).tolist())
    return quant


def read_radar_zip_file(path: pathlib.Path | str,
                        reflectivity_var: str = 'reflectivity',
                        concat_dim: str = 'valid_time',
                        first_file: bool = False,
                        region: typing.Optional[dict[str, slice]] = None,
                        **load_kwargs
                        ) -> typing.Optional[xarray.Dataset]:
    """
        Read radar zip file and do some sanity checks.

        :param path: path to zip file to be read in
        :param reflectivity_var: Variable name for reflectivity.
        :param concat_dim: Dimension over which to concatenate
        :param first_file: Passed to ausLib.read_radar_zipfile
        :param region -- region to select from.
        :param load_kwargs: kwargs for loading in read_radar_zipfile

        :return:dataset or None
        """

    if isinstance(path, str):
        path = pathlib.Path(path)  # convert to a path

    if not path.exists():
        raise ValueError(f"{path} does not exist")
    radar_dataset = ausLib.read_radar_zipfile(path, first_file=first_file,
                                              concat_dim=concat_dim, region=region,
                                              attrs_to_dataArray=['calibration_estimate'],
                                              # add calibration_estimate to dataArray.
                                              **load_kwargs)

    # drop cases where the entire field is missing
    if radar_dataset is None:  # no data retrieved.
        my_logger.warning(f'No data for {path}')
        return None
    if reflectivity_var not in radar_dataset.variables:
        raise KeyError(f"{reflectivity_var} not in radar dataset")
    ref = radar_dataset[reflectivity_var]
    L = ref.isnull().all(['x', 'y'])
    if L.sum() > 0:
        bad_times = L[concat_dim][L]
        my_logger.warning(f'All data missing for times: {bad_times.values[[0, -1]]}')
        for time in bad_times:
            my_logger.debug(f'All data missing for time {time}')
        radar_dataset = radar_dataset.where(~L, drop=True)
    if len(radar_dataset) == 0:
        my_logger.warning(f'No data for {path}')
        return None

    # do some checks and count missing data for reflectivity
    with xarray.set_options(keep_attrs=True):
        units = ausLib.lc_none(ref.attrs, 'units')
        if units != 'dbz':
            raise ValueError(f"Expected units to dbz not {units}")
        std_name = ausLib.lc_none(ref.attrs, 'standard_name')
        if std_name != 'equivalent_reflectivity_factor':
            ValueError(f'Std name for reflectivity is {std_name} not equivalent_reflectivity_factor')
        # count number of missing values but only for reflectivity data
        miss_var = 'count_' + str(reflectivity_var) + '_missing'
        vars_non_time = set(list(ref.dims)) - {concat_dim}
        mv = ref.isnull()
        mv = mv.sum(vars_non_time)
        mv = mv.assign_attrs(units='', extra='Count of missing values')
        radar_dataset[miss_var] = mv

    radar_dataset = fix_spatial_units(radar_dataset)

    return radar_dataset  # and return it.


def process_radar_file(radar_dataset: xarray.Dataset,
                       to_rain: tuple[float, float],
                       reflectivity_var: str = 'reflectivity',
                       time_dim: str = 'valid_time',
                       calibration: typing.Optional[xarray.DataArray | float] = None,
                       quantize_levels: typing.Optional[xarray.DataArray] = None,
                       dbz_ref_limits: typing.Optional[tuple[float, float]] = None,
                       coarsen: typing.Optional[dict[str, int]] = None,
                       coarsen_method: ausLib.type_cm = 'mean',
                       bounds_vars: tuple[str, str] = ('y_bounds', 'x_bounds'),
                       check_finite: bool = True) -> xarray.Dataset:
    """
    Process data retrieved from a radar zipfile. Converts reflectivity to rain rate and coarsens the data if requested.
    Args:
        radar_dataset: dataset to be processed (which will be modified)
        to_rain: convert reflectivity to rain using these co-efficients.
        reflectivity_var: Name of reflectivity variability
        time_dim:: Name of time dimension
        calibration:  Apply calibration correction. Value is **subtracted** from reflectivity.
          Values below -32 dbz are set to -32dbz. If radar_dataset has a calibration_estimate, using calibration will generate an error.
        dbz_ref_limits: limits for dbz. Values below bottom are set 0 when converting to rain. Values above top are set to nan.
        coarsen:  dict of coarsening dims
        coarsen_method: How to coarsen (mean or median)
        bounds_vars:  Names of bounds variables. These get coarsened too.

        Order of processing is:
        1) Quantize reflectivity to levels if provided.
        2) Calibration
        3) Set values above dbz_ref_limits[1] to np.nan
        4) Work out msk for values < dbz_ref_limits[0]
        5) Convert reflectivity to rain and use msk to set values to 0.
        6) Coarsening





    Returns: dataset  containing reflectivity converted to rain.

    """
    # check reflectivity var is OK
    ref = radar_dataset[reflectivity_var]
    radar_dataset = radar_dataset.drop_vars(reflectivity_var)
    units = ref.attrs['units']
    std_name = ref.attrs['standard_name']
    if not (units == 'dBZ' and std_name == 'equivalent_reflectivity_factor'):
        my_logger.warning(f"Reflectivity var {reflectivity_var} has units {units} and std_name {std_name}")
        raise ValueError(f"Units should be dbz and std_name equivalent_reflectivity_factor not {units} and {std_name}")

    # add calibration info (if present) to reflectivity. calibration needed if quantizing data.
    calibration_estimate = radar_dataset.get('calibration_estimate')
    if calibration_estimate is not None and calibration is not None:
        raise ValueError(f'Cannot apply calibration  when calibration_estimate {calibration_estimate} is set')
    elif calibration_estimate is None and calibration is None:
        raise ValueError(f'No calibration provided and no calibration_estimate in dataset')
    elif calibration is not None:
        ref = (ref - calibration).clip(-32., None)  # apply the calibration clipping at -32 dBZ.
        radar_dataset[
            'calibration_estimate'] = calibration  # we use calibration_estimate to record the calibration that was applied.
        ref.attrs['history'] = ref.attrs.get('history', '') + f' Calibration  applied to reflectivity'
    else:
        ref.attrs['history'] = ref.attrs.get('history',
                                             '') + f' Existing Calibration already  included in reflectivity'

    if quantize_levels is not None:  # quantize levels?
        calibration_estimate = radar_dataset.calibration_estimate
        values = quantize_levels.isel(qlevel=0, drop=True)
        if (values != -32.0).any():
            raise ValueError(f'All quantize_levels must start with -32.0 not {values.values}')
        if time_dim in quantize_levels.dims:
            time_v = calibration_estimate[time_dim]
            quantize_levels = quantize_levels.sel(indexers={time_dim: time_v}, method='nearest').assign_coords({time_dim: time_v})
        quantize_levels = quantize_levels - calibration_estimate  # calibration_estimate
        quantize_levels = quantize_levels.clip(-32.0, None)

        ref = xarray_quantize(ref, quantize_levels)

        my_logger.debug(f'Quantized {reflectivity_var} ')

    # Work out places below and above thresholds and set values above the upper threshold to nan.
    L0 = None
    if (dbz_ref_limits is not None):
        L0 = ref < dbz_ref_limits[0]
        L1 = ref > dbz_ref_limits[1]
        vars_non_time = set(list(L1.dims)) - {time_dim}
        miss_var = f'count_{reflectivity_var}_high'
        radar_dataset[miss_var] = L1.sum(vars_non_time). \
            assign_attrs(units='', extra='Count of values set missing as > thresh',
                         threshold_dbz=dbz_ref_limits[1])  # fraction of values > thresh

        if L1.sum() > 0:  # got some values above the max thresh
            ref = ref.where(~L1, other=np.nan)  # above threshold nan
            my_logger.debug(
                f'Set {L1.values.sum():,} values above {dbz_ref_limits[1]} to missing for {reflectivity_var}')
    #ref = 10 ** (ref / 10.)  # convert from DBZ to Z
    #ref.attrs['units'] = 'mm**6/m**3' # in case we want to make rain conversion optional.
    ref = np.log10(to_rain[0]) + (ref / 10 * to_rain[
        1])  # convert to log rain rate. /10 because reflectivity in decibels. log_10 of the scaling.
    ref = 10 ** ref  # from log rain to rain rate. Hopefully slightly faster, and more accurate, than doing conversion to Z then doing power law conversion.
    ref.attrs.update(units='mm/h', standard_name='rainfall_rate',
                     long_name='Rainfall_rate computed from ' + ref.attrs.get('long_name', ''))
    my_logger.debug(f'Converted {reflectivity_var} to rain rate using {to_rain}')
    if L0 is not None:
        ref = ref.where(~L0, other=0.0).assign_attrs(zero_dbz=dbz_ref_limits[0])  # below threshold 0
        my_logger.debug(f'Set {L0.values.sum():,} values below  {dbz_ref_limits[0]} to 0 ')

    radar_dataset[reflectivity_var] = ref  # put it back in. coarsen will now handle it
    if coarsen is not None:  # coarsen the data
        radar_dataset = ausLib.coarsen_ds(radar_dataset, coarsen, bounds_vars=bounds_vars,
                                          coarsen_method=coarsen_method, check_finite=check_finite)
    # fix names -- having converted reflectivity to  rain_rate
    variables = [v for v in radar_dataset.data_vars if reflectivity_var in v]
    for v in variables:
        newname = str(v).replace(reflectivity_var, 'rain_rate')
        da_name = str(radar_dataset[v].name).replace(reflectivity_var, 'rain_rate')
        radar_dataset[newname] = radar_dataset[v].rename(da_name)
        my_logger.debug(f'Renamed {v} to {newname}')
    radar_dataset = radar_dataset.drop_vars(variables).compute()

    return radar_dataset


##
def read_multi_zip_files(zip_files: typing.List[pathlib.Path],
                         to_rain: tuple[float, float],
                         coarsen: typing.Optional[typing.Dict[str, int]] = None,
                         coarsen_method: ausLib.type_cm = 'mean',
                         dbz_ref_limits: typing.Optional[typing.Tuple[float, float]] = None,
                         region: typing.Optional[typing.Dict[str, slice]] = None,
                         calibration: typing.Optional[xarray.DataArray] = None,
                         quantize_levels: typing.Optional[xarray.DataArray] = None,
                         ) -> xarray.Dataset:
    """

    :param zip_files:list of zip files to process and convert reflectivity to rain
    :param to_rain: tuple of powerlaw conversion. Conversion is rain_rate = to_rain[0]*Z**to_rain[1].
        see process_radar_file for details of how this is applied to reflectivity in dBZ.
    :param coarsen: coarsening dict.  for each coord provide number of samples to aggregate over.
    :param coarsen_method: method to use when coarsening
      See process_radar_file for details of how this is applied to reflectivity in dBZ.
    :param dbz_ref_limits: If provided a tuple of lower  and upper limits.
       See process_radar_file for details of how this is applied to reflectivity in dBZ.
    :param region: region in m to extract from each zip file. See read_radar_zip_file for details of how this is applied
    :param calibration: DataArray containing calibration information. Will use calibration_estimate in readin dataset
      and fail if calibration_estimate exists and calibration_estimate is not provided.
    :return:
    """

    # read in first file to get helpful co-ord info. The more we read the slower we go.
    drop_vars_first = ['error', 'reflectivity', 'doppler_velocity']  # variables not to read for meta info
    drop_vars = ['error', 'x_bounds', 'y_bounds', 'proj', 'doppler_velocity']  # variables not to read for data
    fld_info = ausLib.read_zip(zip_files[0], drop_variables=drop_vars_first, coarsen=coarsen,
                               first_file=True, parallel=True, region=region).rename(valid_time='ancil_time')
    fld_info = fld_info.isel(ancil_time=[0])  # want the first index only
    fld_info = fld_info.drop_vars('n2', errors='ignore')  #.rename(valid_time='time').sortby('time')
    fld_info = fix_spatial_units(
        fld_info)  # convert x,y to m from km. This is done here as it is only done once and not for every zip file.
    ds = []

    for zip_file in zip_files:
        dd = read_radar_zip_file(zip_file, region=region,
                                 drop_variables=drop_vars, concat_dim='valid_time', combine='nested')
        # This will load all the data.
        if dd is None:  # nothing back
            continue
        # process the data read in.
        if calibration is not None:
            calibration = calibration.sel(valid_time=dd.valid_time, method="nearest", tolerance=pd.Timedelta("5D"))
            if calibration.isnull().any():
                raise ValueError(f'Some Calibrations for {zip_file} are null.')

        dd = process_radar_file(dd, to_rain, quantize_levels=quantize_levels, coarsen=coarsen,
                                coarsen_method=coarsen_method,
                                dbz_ref_limits=dbz_ref_limits, calibration=calibration, check_finite=True)

        ds.append(dd)
        my_logger.info(f"Read in {zip_file} {len(dd.valid_time)} files {ausLib.memory_use()}")
    my_logger.info(f'Read in {len(ds)} files {ausLib.memory_use()}')
    ds = xarray.concat(ds, dim='valid_time').rename(valid_time='time').sortby('time')

    my_logger.debug(f'Concatenated data   {ausLib.memory_use()}')
    # merge seems to generate huge memory footprint so just copy across the data from fld_info

    ds = ds.drop_vars('n2', errors='ignore')

    for v in fld_info.data_vars:
        if v not in ds.data_vars:
            ds[v] = fld_info[v]
            my_logger.debug(f'Added variable {v} to ds')
        else:
            my_logger.debug(f'Variable {v} already in ds')

    # add in the long/lat coords
    ds = ausLib.add_long_lat_coords(ds)
    for c in ['longitude', 'latitude']:
        ds[c] = ds[c].expand_dims('ancil_time').drop_vars(['longitude','latitude'],errors='ignore')
    return ds


def mask_anaprop(radar_ds: xarray.Dataset, anaprop: xarray.DataArray) -> xarray.Dataset:
    """
    Mask radar_ds where anaprop is False. Returns a new dataset with the same variables as radar_ds but with timestamps removed where anaprop
    :param radar_ds: dataset to mask by anaprop. Must have a time dimension
    :param anaprop: dataarray containing potential anaprop (True= potential anaprop; False = not potential anaprop)

    anaprop is interpolated by nearest neighbour time values to the times of the radar_ds
    """
    times = radar_ds.time.values
    anaprop = anaprop.sel(time=times, method='nearest').assign_coords(
        time=times)  # reindex anaprop to radar_ds times. Use nearest neighbour interpolation.
    anaprop.load()
    result = radar_ds.where(~anaprop, drop=True)  # remove anaprop affected times
    my_logger.info(f'Anaprop filter: # orig times: {len(radar_ds.time)}, now: {len(result.time)}')
    return result


##
if __name__ == "__main__":
    multiprocessing.freeze_support()  # needed for obscure reasons I don't get!

    parser = argparse.ArgumentParser(description='Process reflectivity data')
    ## the next three args could be standard and processed by the std processing.
    parser.add_argument('site', help='Radar site to process',
                        default='Melbourne', choices=site_numbers.keys())
    parser.add_argument('to_rain', type=float, nargs=2, help='Convert Reflectivity to rain using R=c[0]Z^c[1]')
    parser.add_argument('outdir', type=pathlib.Path,
                        help='output directory. Will be created if it does not exist. If not set will be cwd()/site ',
                        nargs='?')
    parser.add_argument('--indir', type=pathlib.Path,
                        help='input directory. If not provided will point to appropriate directory'),
    parser.add_argument('--years', nargs='+', type=int, help='List of years to process',
                        default=range(2020, 2023))
    parser.add_argument('--months', nargs='+', type=int, help='list of months to process', default=range(1, 13))

    parser.add_argument('--glob', help='Pattern for globbing zip files',
                        default='[0-9][0-9].gndrefl.zip')
    parser.add_argument('--resample', nargs='+',
                        help='resample periods for data', default=['30min', '1h', '2h'])
    parser.add_argument('--coarsen', nargs=2, type=int, help='coarsen values for x and y in that order')
    parser.add_argument('--coarsen_method', help='method to use for coarsening', default='mean',
                        choices=['mean', 'median'])
    parser.add_argument('--dbz_range', nargs=2, type=float, default=[15., 55.],
                        help='range for dbz ref. '
                             'Values below are set to 0 when converting DBZ to rainfall; above to missing')
    parser.add_argument('--region', nargs=4, type=float, help='Region to extract data for as x0 x1 y0 y1')
    parser.add_argument('--min_fract_avg', type=float,
                        help='Minimum fraction of data present when generating averages',
                        default=1.0)
    parser.add_argument('--threshold', type=float,
                        help='Threshold for reflectivity. Used in threshold vars', default=0.5)  #
    parser.add_argument('--subsample', type=pd.Timedelta,
                        help='Timedelta to sub-sample to -- should be parsed by pd.Timedelta')

    parser.add_argument('--max_sample_resolution', type=pd.Timedelta, help='Maximum sample resolution.')
    parser.add_argument('--rainfields3', action='store_true',
                        help='Use rainfields3 data rather than hist. Will need calibration values from meta-data and has different direct pattern')
    parser.add_argument('--metadata_file', type=pathlib.Path,
                        help='Path to a metadata file. Used when --quantize_levels is supplied with no levels and also provides calibration values.')
    parser.add_argument('--quantize_levels', type=float, nargs='*', default=None, metavar='LEVEL',
                        help='Levels to quantize to. If supplied with no LEVEL values, infer levels from --metadata_file.')
    parser.add_argument('--anaprop', type=pathlib.Path,
                        help='Netcdf file containing anaprop data. anaprop variable should be anaprop. Will also modify outdir to include _anaprop if outdir not defined')

    ausLib.add_std_arguments(parser)
    args = parser.parse_args()
    my_logger = ausLib.process_std_arguments(args)  # deal with the std arguments

    # set up indir if not provided
    site_number = f'{site_numbers[args.site]:d}'
    indir = args.indir
    if indir is None and args.rainfields3:  # gadie path is different for rainfields3
        indir = ausLib.rainfields3_dir / site_number
    elif indir is None:
        indir = ausLib.hist_ref_dir / site_number
    else:
        pass  # using provided folder

    if not indir.exists():
        raise FileNotFoundError(f'Input directory {indir} does not exist')

    my_logger.info(f'Input directory is {indir}')
    time_unit = 'minutes since 1970-01-01'  # units for time in output files

    metadata = None

    if args.metadata_file is not None:
        if not args.metadata_file.exists():
            raise FileNotFoundError(f'Metadata file {args.metadata_file} does not exist')
        metadata = xarray.open_dataset(  args.metadata_file)  # let xarray deal with errors etc.
        # File nto existing better handled sep.

    # deal with quantize levels
    if args.quantize_levels == [] and metadata is None:
        parser.error("--quantize_levels with no LEVEL values requires --metadata_file")

    elif args.quantize_levels is not None:
        qlevels = args.quantize_levels
        qlevels += [-32.]  # in case not provided.
        quantize_levels = np.unique(qlevels)  # unique should sort things
        quantize_levels = xarray.DataArray(quantize_levels, dims='qlevels',
                                           coords=dict(qlevels=np.arange(len(quantize_levels))),
                                           name='quantize_levels')  # now have qunatize_levels
    elif metadata is not None:
        quantize_levels = extract_dbzlvl(metadata)
    else:
        quantize_levels = None

    # rainfields3 needs calibration file.
    if args.rainfields3:
        calibration = ausLib.read_calib(site_number)
    else:
        calibration = None

    # print out all the arguments and add them to attributes of the final dataset.

    extra_attrs = dict(program_name=str(pathlib.Path(__file__).name),
                       utc_time=pd.Timestamp.now('UTC').isoformat(),
                       program_args=[f'{k}: {v}' for k, v in vars(args).items()],
                       site=args.site, dbz_range=args.dbz_range, min_fract_avg=args.min_fract_avg,
                       to_rain=args.to_rain, indir=indir.as_posix(), use_calibration=(calibration is not None), )

    if args.coarsen is not None:
        extra_attrs.update(coarsen=args.coarsen, coarsen_method=args.coarsen_method)

    to_rain = tuple(args.to_rain)[0:2]
    dbz_ref_limits: tuple[float, float] = float(args.dbz_range[0]), float(args.dbz_range[1])

    my_logger.info(f'resample periods are: {args.resample}')

    outdir = args.outdir
    if outdir is None:
        outdir = pathlib.Path.cwd() / args.site
        if args.anaprop:
            outdir = outdir.parent / (outdir.name + '_anaprop')  # add _anaprop onto dir name

    outdir.mkdir(parents=True, exist_ok=True)
    my_logger.info(f'Output directory is {outdir}')

    extra_attrs.update(outdir=str(outdir), site=args.site)
    drop_vars_first = ['error', 'reflectivity']  # variables not to read for meta info
    drop_vars = ['error', 'x_bounds', 'y_bounds', 'proj']  # variables not to read for data
    if args.coarsen:
        coarsen = dict(x=args.coarsen[0], y=args.coarsen[1])
    else:
        coarsen = None
    if args.region:
        region = dict(x=slice(*args.region[0:2]), y=slice(*args.region[2:]))
        my_logger.info(f'Region is {region}')
    else:
        region = None

    if args.anaprop:
        ds_anaprop = xarray.open_dataset(args.anaprop)
        if ds_anaprop.attrs['site'] != args.site:
            raise ValueError(
                f"Site: {ds_anaprop.attrs['site']} in anaprop file {args.anaprop} does not match site argument {args.site}")
        anaprop = ds_anaprop['anaprop']  # Loading happens for the chunk we need when filtering is done.
        # check site
        my_logger.info(f'Loaded anaprop data from {args.anaprop} with {len(anaprop.time)} time steps')
    for year in args.years:
        my_logger.info(f'Processing year {year}')
        for month in args.months:
            pattern = f'{site_number}_{year:04d}{month:02d}' + args.glob
            if args.rainfields3:
                file = f'rainfields3_gndrefl_{year:04d}_{month:02d}_rain.nc'
                data_dir = indir / f'{year:04d}' / 'gndrefl'

            else:
                file = f'hist_gndrefl_{year:04d}_{month:02d}_rain.nc'
                data_dir = indir / f'{year:04d}'

            zip_files = sorted([pathlib.Path(p) for p in data_dir.glob(pattern)])
            if len(zip_files) == 0:
                my_logger.info(f'No files found for   {data_dir}/{pattern} in {data_dir} {ausLib.memory_use()}')
                continue
            my_logger.info(f'Found {len(zip_files)} files for {data_dir}{pattern} {ausLib.memory_use()} ')

            outpath = outdir / file
            if (not args.overwrite) and outpath.exists():
                my_logger.warning(f'{outpath} exists  skipping processing. Use --overwrite')
                continue

            ds = read_multi_zip_files(zip_files, to_rain,
                                      dbz_ref_limits=dbz_ref_limits,
                                      quantize_levels=quantize_levels,
                                      coarsen=coarsen, region=region,
                                      coarsen_method=args.coarsen_method,
                                      calibration=calibration)
            my_logger.info(f'Loaded data for {year}-{month} {ausLib.memory_use()}')

            # handle anaprop
            if args.anaprop:
                orig_times = len(ds.time)
                ds = mask_anaprop(ds, anaprop=anaprop)
                my_logger.info(f'Filtered out anaprop data for {year}-{month} {ausLib.memory_use()}')

            # compute summaries

            summary_data = summary_process(ds, mean_resample=args.resample,
                                           threshold=args.threshold,
                                           rain_var='rain_rate',
                                           min_fract_avg=args.min_fract_avg,
                                           subsample=args.subsample,
                                           max_sample_resolution=args.max_sample_resolution)
            my_logger.info(f"computed month of summary data {memory_use()}")
            min_res = summary_data.sample_resolution.dt.seconds / 60.
            # check sample resolution is reasonable
            if min_res < 4:
                ValueError(f'small sample resolution {min_res} mins')
            elif min_res > 15:
                ValueError(f'large sample resolution {min_res} mins')
            ausLib.write_out(summary_data, outpath, time_unit=time_unit, extra_attrs=extra_attrs)
            my_logger.info(f'Wrote summary data to {outpath} {ausLib.memory_use()}')
