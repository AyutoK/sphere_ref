#%%
import numpy as np
import ultraplot as uplt
import sphere_ref_lib as srl
from sphere_ref_lib import sphere_variables as sv
import xarray as xr
import pandas as pd


tlist, fp_nc, height, ref_coords, plot_colors, cycle, sigma_thetas, sigma_phis, sigma_theta_rads, sigma_phi_rads = srl.refls.params()

drs_p, aldic = srl.refls.calc(tlist, height, ref_coords, sigma_thetas, sigma_phis, ampl_mode=True) # ampl_mode=Trueで偏波解析用に振幅の反射率を考える

# define target
targ = "moon"

e1, e2, H_obs, D_moon, R_moon, tandelta = srl.get_default_param(targ)

test_drs = drs_p.sel(target=targ).sel(sigma_theta=0)
ald = aldic[targ]

print("")
print("now target to:", targ)

#%%

# 偏波解析1: TEモードの干渉

test_drs1 = test_drs.sel(ref_type="TE")

wl = int(test_drs1["wavelength"].values)

# 入射-反射の位相のズレ(0:TEが強め合う、pi:TEが弱め合う)
# 反射による位相の反転は考慮しない(負の反射率で吸収)

dL = srl.pol.calc_disdif(ald)
dL *= R_moon # 単位を衛星半径単位→[m]へ

dph = srl.pol.calc_phasedif(dL, wl)

dL

#%%
np.degrees(dph)

#%%
E_in_amp = 1

E_obs_amp = E_in_amp * (1 + test_drs1 * np.cos(dph))

E_obs_amp

#%%
fig, ax = uplt.subplots(figsize=(8,5))
ax.plot(E_obs_amp.sel(height=1))