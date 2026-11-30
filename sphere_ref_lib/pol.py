# -------------------------------------- #
# refles.pyで計算したxarrayを用いた偏波を扱う計算
# あらかじめ計算結果のxarrayを用意しておく
# -------------------------------------- #

import numpy as np
import ultraplot as uplt
import sphere_ref_lib as srl
from sphere_ref_lib import sphere_variables as sv
import xarray as xr
import pandas as pd

def docp(dr_p):
    """軸比と円偏波度(DOCP)を求める

    Parameters
    ----------
    dr_p : xarray
        偏波、散乱角ごとの反射波強度をまとめたxarray。srl.reflsで計算しておく。

    Returns
    ----------
    axr : xarray
        軸比。dr_pから偏波種軸がなくなる。
    docp : xarray
        axrから計算した円偏波度(0~1)。
        0: 直線偏波
        1: 円偏波(左右は判別不可)

    """
    axr = dr_p.sel(ref_type="TM") / dr_p.sel(ref_type="TE")

    docp = 2 * axr / (axr**2 + 1)

    return axr, docp

def calc_disdif(ald):
    alpha_deg = ald
    H_str = ald.columns
    theta_deg = ald.index

    alpha = np.radians(alpha_deg)
    theta = np.radians(theta_deg)

    H = [float(H_str[x][2:]) for x in range(len(H_str))]

    Hax, thax = np.meshgrid(H, theta)
    R = 1
    Hax -= R

    AS = np.sqrt( R ** 2 + (R + Hax) ** 2 - 2 * R * (R + Hax) * np.cos(alpha - thax) )

    dL = AS * (1 + np.cos(2 * thax))

    return dL

def calc_phasedif(dL, wl, fixed=False):
    dph = (dL % wl) / wl * 2 * np.pi
    if fixed == True:
        dph += np.pi

    return dph

def inc_ref_pol(aldic, dph, inc_axr=1):

    for t in aldic:
        ald = aldic[t]
        e1, e2, H_obs, D_moon, R_moon, tandelta = srl.get_default_param(t)
        e0 = 1
        H = ald.columns
        theta = ald.index
        ths_rad = np.deg2rad(theta)

        rtm, rte, rave = srl.get_reflection_rate_angle(ths_rad, e0, e1)
        rtm_amp, rte_amp = np.sqrt(rtm), np.sqrt(rte) # 振幅の反射率になおす

        ganma = 2 * theta
        i_TE = 1
        i_TM = i_TE * inc_axr
