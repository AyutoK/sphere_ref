#%%
import numpy as np
import ultraplot as uplt
import sphere_ref_lib as srl
from sphere_ref_lib import sphere_variables as sv
import xarray as xr
import pandas as pd


tlist, fp_nc, height, ref_coords, plot_colors, cycle, sigma_thetas, sigma_phis, sigma_theta_rads, sigma_phi_rads = srl.refls.params()

drs_p, aldic = srl.refls.calc(tlist, height, ref_coords, sigma_thetas, sigma_phis, ampl_mode=True) # ampl_mode=Trueで偏波解析用に振幅の反射率を考える

drs_p.sel(target="moon").sel(ref_type="TE").sel(height=1).sel(sigma_theta=0)