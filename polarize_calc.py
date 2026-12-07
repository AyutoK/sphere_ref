#%%
import numpy as np
import ultraplot as uplt
import sphere_ref_lib as srl
from sphere_ref_lib import sphere_variables as sv
import xarray as xr
import pandas as pd


tlist, fp_nc, height, ref_coords, plot_colors, cycle, sigma_thetas, sigma_phis, sigma_theta_rads, sigma_phi_rads = srl.refls.params()

ths_det = np.linspace(0,90,10000, endpoint=True)

drs_p, aldic = srl.refls.calc(tlist, height, ref_coords, sigma_thetas, sigma_phis, ampl_mode=True, ths=ths_det) # ampl_mode=Trueで偏波解析用に振幅の反射率を考える

# define target
targ = "moon"

e1, e2, H_obs, D_moon, R_moon, tandelta = srl.get_default_param(targ)

test_drs = drs_p.sel(target=targ).sel(sigma_theta=0)
ald = aldic[targ]

fp = "./output_pol/"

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

h_lab = E_obs_amp.coords["height"].values

#%%
xmin = 35
xmax = 45

fig, ax = uplt.subplots(figsize=(8,5), suptitle="Amplitude of incident+reflection <TE mode>")
ax.plot(ald, E_obs_amp, cycle=cycle, label=[f"{h_lab[x]}km" for x in range(len(h_lab))], legend="ur")
ax.format(xlim=(xmin,xmax),xlabel="s/c angle", ylabel="amplitude of mixed radio wave")
fig.savefig(fp + f"amp_inc_ref_TE_{xmin}-{xmax}.png")

uplt.show()

#%%
# 偏波解析2: TMモードの干渉

test_drs2 = test_drs.sel(ref_type="TM")

wl = int(test_drs2["wavelength"].values)

# 位相差0とpiの2パターンで計算
dphm = np.array([0, np.pi])

E_in_amp = 1

Etm_in = xr.DataArray([E_in_amp, 0], dims="comp").assign_coords(comp=["x", "y"])
# x成分=test_drs2, y成分=0 のベクトル (dims: comp, theta_s, height)
Etm_ref_x = xr.concat([test_drs2, xr.zeros_like(test_drs2)], dim="comp").assign_coords(comp=["x", "y"])

# 回転角 ganma = - 2θ (theta_sは度なのでラジアンに変換)
ganma = -2 * np.radians(Etm_ref_x["theta_s"])
gamma = np.pi + ganma

# theta_sごとに回転行列 [[cos, -sin], [sin, cos]] をかける
Ex = Etm_ref_x.sel(comp="x")
Ey = Etm_ref_x.sel(comp="y")
Etm_ref = xr.concat([np.cos(gamma) * Ex - np.sin(gamma) * Ey,
                     np.sin(gamma) * Ex + np.cos(gamma) * Ey], dim="comp").assign_coords(comp=["x", "y"])

# とりあえず位相差0とする
Etm_obs = Etm_in + Etm_ref

Etm_obs_norm = np.linalg.norm(Etm_obs, axis=0)
Etm_obs_norm = xr.DataArray(Etm_obs_norm, dims=["theta_s", "height"]).assign_coords(theta_s=Etm_ref_x["theta_s"], height=Etm_ref_x["height"])

# とりあえず位相差piとする
Etm_obs_pi = Etm_in - Etm_ref

Etm_obs_norm_pi = np.linalg.norm(Etm_obs_pi, axis=0)
Etm_obs_norm_pi = xr.DataArray(Etm_obs_norm_pi, dims=["theta_s", "height"]).assign_coords(theta_s=Etm_ref_x["theta_s"], height=Etm_ref_x["height"])

#%%
# TMモードの振幅(入射面上)

fig, ax = uplt.subplots(figsize=(8,5), suptitle="Amplitude of incident+reflection <TM mode>")
ax.plot(ald, Etm_obs_norm, cycle=cycle, label=[f"{h_lab[x]}km" for x in range(len(h_lab))], legend="ur")
ax.format(xlabel="s/c angle", ylabel="amplitude of mixed radio wave")
fig.savefig(fp + f"amp_inc_ref_TM.png")
uplt.show()

#%%
# x成分とy成分を別々に書く

lss = ["--" ,":"]

fig, ax = uplt.subplots(figsize=(8,5), suptitle="x/y components of incident+reflection <TM mode>")
for c in [0, 1]:
    ls = lss[c]
    cor = ["x", "y"][c]
    ax.plot(ald, Etm_obs.sel(comp=cor), cycle=cycle, ls=ls, label=[f"{h_lab[x]}km {cor}" for x in range(len(h_lab))], legend="ur")
ax.format(xlabel="s/c angle", ylabel="amplitude of mixed radio wave")
fig.savefig(fp + f"xy_inc_ref_TM.png")
uplt.show()

fig, ax = uplt.subplots(figsize=(8,5), suptitle="Amplitude of incident+reflection <TM mode>")
ax.plot(Etm_obs_norm, cycle=cycle, label=[f"{h_lab[x]}km" for x in range(len(h_lab))], legend="ur")
ax.format(xlabel="incident angle", ylabel="amplitude of mixed radio wave")
uplt.show()

lss = ["--" ,":"]

fig, ax = uplt.subplots(figsize=(8,5), suptitle="x/y components of incident+reflection <TM mode>")
for c in [0, 1]:
    ls = lss[c]
    cor = ["x", "y"][c]
    ax.plot(Etm_obs.sel(comp=cor), cycle=cycle, ls=ls, label=[f"{h_lab[x]}km {cor}" for x in range(len(h_lab))], legend="ur")
ax.format(xlabel="s/c angle", ylabel="amplitude of mixed radio wave")
uplt.show()

#%%
# 光路差による位相のズレを考慮
# 電場ベクトルの矢印を書く

dL = srl.pol.calc_disdif(ald)
dL *= R_moon # 単位を衛星半径単位→[m]へ

dph = srl.pol.calc_phasedif(dL, wl)

# dph (pandas DataFrame: theta_s × height) をEtm_refと同じ座標のDataArrayに変換
dph_xr = xr.DataArray(
    np.asarray(dph),
    dims=["theta_s", "height"],
    coords={"theta_s": Etm_ref["theta_s"], "height": Etm_ref["height"]},
)
phase = np.exp(1j * dph_xr)  # comp次元は掛け算時に自動でbroadcastされる

Etm_in_ts = Etm_in
Etm_ref_ts = Etm_ref * phase
Etm_obs_ts = Etm_in_ts + Etm_ref_ts  # dims: (comp, theta_s, height), complex

# 合成ベクトルの大きさ |E| = sqrt(|Ex|^2 + |Ey|^2)
Etm_obs_ts_norm = np.sqrt((np.abs(Etm_obs_ts) ** 2).sum("comp"))

#%%
fig, ax = uplt.subplots(figsize=(8,5), suptitle="amplitude TM w/ considering phase dif")
ax.format(xlim=(10,20), xlabel="incident angle", ylabel="amplitude of mixed wave")
ax.plot(Etm_obs_ts_norm, cycle=cycle)
ax.plot(Etm_obs_norm, cycle=cycle, ls="--")
ax.plot(Etm_obs_norm_pi, cycle=cycle, ls="--")
uplt.show()