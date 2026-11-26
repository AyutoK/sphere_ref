# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Research code (planetary radio science) for modelling how radio waves (e.g. Jovian radio emission) reflect off a spherical moon surface and reach an orbiting spacecraft (Kaguya at the Moon; JUICE at Ganymede/Europa/Callisto). It combines geometric ray tracing on a sphere, Fresnel reflectance (TE/TM), focusing/defocusing geometry, and a surface-scattering attenuation term. There is no build system, test suite, or linter. Work happens in notebooks and `#%%`-cell scripts that import the local `sphere_ref_lib` package and save figures and netCDF files.

Code comments, docstrings, and the manual are in Japanese. Keep that convention when editing existing code.

## Rule: confirm before changing code

Before editing any code file (`.py`, `.ipynb`, etc.), always show the user which part you plan to change and get explicit approval first. Do not apply edits until the user confirms.
- State the file and function or line range (e.g. `sphere_ref_lib/refls.py` `calc()`, lines 40–60).
- Show the change as a before/after or diff, with a short reason.
- If the change spans several places, list all of them up front.
- After approval, change only what was approved. Ask again before any extra change.

## Environment / running

- Python 3.13 conda env: `/home/ayutok/miniforge3/envs/euython_ka/bin/python` (VS Code's configured interpreter). Key deps: numpy, scipy, xarray, pandas, matplotlib, **ultraplot** (used as `uplt` for most plotting), tqdm.
- Run scripts **from the repo root**. `sphere_ref_lib` is imported as a top-level package (not installed), and all output paths are relative (`./output*/`, `./nc_underground/`).
  - e.g. `/home/ayutok/miniforge3/envs/euython_ka/bin/python make_nc_dual.py`
- The `.py` scripts at the root are mostly interactive `#%%` cell files (VS Code / Jupyter interactive window), not CLIs.
- Notebooks go through the `nbstripout` git filter (`.gitattributes`), so committed `.ipynb` files have their outputs stripped.

## Package layout (`sphere_ref_lib/`)

`__init__.py` star-imports `sphere_ref_lib.py`, `sphere_variables.py`, and `target_param.py` into the top-level namespace. `fd`, `refls`, and `pol` are exposed as submodules. Callers use `import sphere_ref_lib as srl` and then `srl.<func>`, `srl.fd.*`, `srl.refls.*`, `srl.pol.*`.

- `sphere_ref_lib.py`: the core library. It covers:
  - Ray tracing: `ref_rays_count`, `ref_rays_count_ref`
  - netCDF creation and loading: `make_nc_sphere` / `load_nc_sphere`, `make_nc_alpha_ts` / `load_nc_alpha_ts`
  - (θ, φ) 2-D histogramming: `make_thph_2dhist`
  - Fresnel reflectance: `get_reflection_rate*`
  - Spacecraft-angle geometry: `calc_alpha`
  - The "Steve correction" chain (solid angle, reflectance, vertical direction)
- `target_param.py`: `get_default_param(target)` returns `e1, e2, H_obs, D_moon, R_moon, tandelta` (6 values) for `"moon" | "moon3" | "ganymede" | "ganymede2" | "europa" | "calisto"`. To add a new body, add a `case` here and add its name to `target_list()`.
- `sphere_variables.py`: per-user run settings (`svv()` returns `R2s, R2, target, apply_ref, fp, fp_nc`; `target_list()`). It is **gitignored on purpose** so that changing run settings doesn't dirty the library. Don't commit it, and don't move tunable values into tracked code.
- `fd.py`: analytic (non-ray-traced) focus/defocus power ratio. `square_func(R2s, ths)` returns `(Rfd_power, ald)` as pandas DataFrames indexed by incidence angle with columns `"R=<R2>"`. `square_func_rw2015` is a comparison model from earlier published work. `square_func_scat` is unfinished: the scattering section is empty.
- `refls.py`: builds the main result cube from `fd.square_func` and Fresnel reflectance, multiplied by the scattering factor `1/(1+sqrt(H/λ)·tan σ)` per axis. `calc()` returns an `xr.DataArray` with dims `target, theta_s, height, ref_type (TE/TM/Ave/None), sigma_theta`, plus a `wavelength` coord. It also returns a dict mapping each target to its spacecraft-angle DataFrame. `draw` and `draw_dual` plot power vs. spacecraft angle α.
- `pol.py`: work in progress. It covers polarization analysis on the `refls` output: axis ratio TM/TE and degree of circular polarization (DOCP). `calc_disdif` and `inc_ref_pol` are incomplete.

Typical flows:
1. Ray-traced path: `set_basic_params()` → `make_nc_sphere(R2, ...)` writes `nc_underground/reflected_rays_R2_<R2>[_square].nc` → `load_nc_sphere` → `make_thph_2dhist` → `steve_correction_pipeline(heat_da, params, [("solid_angle",{}), ("reflection_rate",{"apply_ref":"average"}), ...])`. The legacy flag-based `steve_correction(..., *args)` still exists. Prefer the pipeline.
2. Analytic path (current focus): `srl.refls.params()` → `srl.refls.calc(...)` → `srl.refls.draw(...)`, driven by `fd_reflscat_te.py`.

## Units and conventions to watch

- Lengths are normalized by the body radius: reflector sphere `R = 1`, and the observer altitude is expressed as `R2 = (h_km + R_km) / R_km`. Physical heights in km live in `height = [1,100,200,500,1000]`.
- `ii_the_reflection_rate` matches `R2 * 1000` against the `H` coord of the α→θ lookup table (`alpha_to_theta_forhist_ver*.nc`). `R2 == 1000000` is treated as "infinity", so θ_inc = θ/2.
- `calc_alpha(ts, H, R)` takes the incidence angle in degrees, with `H` the altitude above the surface (not radius), and returns degrees.
- Angles from `ref_rays_count` and `make_thph_2dhist` are in **degrees**. `make_nc_inc` stores **radians**, so don't feed its output directly into `make_thph_2dhist`.
- `load_nc_sphere` rounds `R2` to 3 decimals when building the filename. Generated filenames must match that rounding.
- Wavelength is set per target inside `refls.calc`: 1000 m for the Moon, 100 m for the Jovian moons.

## Data and outputs (all gitignored)

- `nc_underground/`: generated netCDF files. Single ray-traced files are about 160 MB to 1.6 GB, so avoid regenerating them casually. `make_nc_dual.py` regenerates them in parallel with `multiprocessing` (fork, one process per R2).
- `output*/`: figures. Different scripts write to different folders, for example `fd_reflscat_te.py` writes to `output_refl2/` and `fd_square_comp.py` writes to `output_focus/`.
- `csv_highspeed/` and `pickle_underground/` hold cached intermediates. `archives/` holds superseded notebooks and scripts.

## Docs

`sphere_ref_lib_manual.md` (with a `.pdf` export) documents the `sphere_ref_lib.py` functions in Japanese and lists known quirks. Parts of it are stale:
- `get_default_param` now lives in `target_param.py` and returns 6 values, not 8.
- `make_nc_sphere` and `load_nc_sphere` now take a `square=` flag.

Check the code before trusting the manual.
