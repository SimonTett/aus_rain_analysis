# code to do prob plot for GEV fit.
import pathlib
import warnings

import numpy as np
import pandas as pd

import ausLib
import xarray
import commonLib
import scipy.stats
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import matplotlib.ticker as mticker
# get in the data.

norm_data=dict()
norm_crit=dict()
shape=dict()
delta_aic=dict()
delta_aic_other=dict()
my_logger = ausLib.setup_log(1)
use_cache=False
files = {}
covar='dewpoint'
covar_other = 'temperature'
sel_dict = dict(quantv=0.5)
if not (use_cache and ('loaded_gev_data_fit' in locals())):
    for site in ausLib.site_numbers.keys():
        name = site + '_rain_melbourne'
        direct = ausLib.data_dir / 'processed' / name
        files_wanted = {k:pathlib.Path(direct/v) for k,v in zip(
            ['ref','covar','covar_other','events'],
            ['new_fits/gev_fit.nc',
             f'new_fits/gev_fit_{covar}.nc',f'new_fits/gev_fit_{covar_other}.nc',
             f'events_seas_mean_{name}_DJF.nc'])}
        # check have all files we want.
        all_got= True
        for key,file in files_wanted.items():
            if not file.exists():
                my_logger.warning(f'File {file} does not exist -- needed for {key}')
                all_got=False
        if not all_got:
            warnings.warn(f'Missing files for {site}. Skipping')
            continue
        ref_fit = xarray.load_dataset(files_wanted['ref']).sel(**sel_dict).drop_sel(resample_prd='8h').drop_attrs()
        covar_fit = xarray.load_dataset(files_wanted['covar']).sel(**sel_dict).drop_sel(resample_prd='8h').drop_attrs()
        covar_fit_other = xarray.load_dataset(files_wanted['covar_other']).sel(**sel_dict).drop_sel(resample_prd='8h').drop_attrs()
        delta_aic[site] = (ref_fit.AIC - covar_fit.AIC)
        delta_aic_other[site] = (ref_fit.AIC - covar_fit_other.AIC)
        events = xarray.load_dataset(files_wanted['events']).sel(**sel_dict).drop_sel(resample_prd='8h').drop_attrs()
        # remove small values
        L = events.max_value > 0.5
        events = events.where(L)
        filt_fn = ausLib.filters.get(site)
        if filt_fn:
            mask = filt_fn(events.t)
            events = events.where(~mask)
            yrs, count = np.unique(events.t.sel(resample_prd='1h').dt.year, return_counts=True)
            indx = np.isfinite(yrs)
            print(site,end=" ")
            for y,c in zip(yrs[indx],count[indx]):
                if y == np.nan:
                    continue
                print(f"{int(y):04d}:{c:02d}",end=', ')
            print()


        arrays = [xarray.ones_like(events[covar]),events[covar]-events[covar].mean('EventTime')]
        coord_names = ['intercept',f"D_{covar}_anom"]
        X_loc = xarray.concat(arrays, dim='coeff').transpose().assign_coords(coeff=coord_names)
        loc = X_loc.dot(covar_fit.location.rename(loc_coeff='coeff'),dim='coeff')
        scale = np.exp(X_loc.dot(covar_fit.mu.rename(mu_coeff='coeff'),dim='coeff'))
        norm_data[site] = ((events.max_value - loc) / scale).dropna('EventTime')
        shape[site] = covar_fit['shape']

        my_logger.debug(f'Loaded {site}')
    my_logger.info('Loaded data')
    loaded_gev_data_fit = True
else:
    my_logger.info('Using cached data')

## plot the data
fig,axs = ausLib.std_fig_axs(f'gev_data_fit_{covar}',sharex=True,sharey=True)

for site,ax in axs.items():
    for prd,col in zip(['30min','1h','2h','4h'],['r','g','b','brown']):
        data = norm_data[site].sel(resample_prd=prd)
        shp = shape[site].sel(resample_prd=prd)
        gev= scipy.stats.genextreme( c=shape[site].sel(resample_prd=prd),loc=0.0,scale=1.0)
        osm, osr = scipy.stats.probplot(data,
                                        dist=scipy.stats.genextreme(float(shp[0]),0.0,1.0),fit=False)
        ax.scatter(osm,osr,marker='.',s=5,color=col,label=prd)
        med = gev.median()
        ax.plot(med,data.median(), color=col, marker='+', markersize=15)
    ax.axline((1,1),(5,5),color='k')
    ax.set_xlabel('Theoretical ')
    ax.set_ylabel('Empirical')
    #ax.set_xscale('log')
    #ax.set_yscale('log')
    ax.set_ylim(-2,6)
    ax.set_xlim(-2,6)
    ax.label_outer()
    ax.set_title(site)

    # add an inset plot for the AIC changes
    ax_inset = ax.inset_axes([0.7,0.2,0.3,0.3],zorder=0)
    (delta_aic[site]).plot(ax=ax_inset,color='k',marker='o')
    (delta_aic_other[site]).plot(ax=ax_inset, color='g', marker='x')
    print(site,delta_aic[site].values)
    ax_inset.set_title(r'$\Delta$ AIC',size='small',pad=0)
    ax_inset.set_ylabel('')
    ax_inset.set_xlabel('')
    ax_inset.set_ylim(-1,200)
    ax_inset.set_yscale('asinh')
    ax_inset.tick_params(axis='x',labelsize='x-small',labelrotation=45)
    ax_inset.tick_params(axis='y',labelsize='x-small',pad=0,direction='in')
    ax_inset.axhline(0,color='k',linestyle='--')
    ax_inset.set_yticks([0, 10, 100])
    ax_inset.yaxis.set_major_formatter(mticker.FormatStrFormatter('%g'))
    ax_inset.label_outer()
    # done making individual plots.
#general figure stuff
handles, labels = axs['Melbourne'].get_legend_handles_labels()
for handle in handles:
    handle._sizes= [10.0] # as suggested by chatGPT
legend=fig.legend(handles, labels, loc=(0.75, 0.9), fontsize='small')

fig.show()
commonLib.saveFig(fig,savedir=pathlib.Path("plots/figures"))
commonLib.saveFig(fig,transpose=True,savedir=pathlib.Path("plots/figures"))