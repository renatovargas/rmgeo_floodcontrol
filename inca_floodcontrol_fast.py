#!/usr/bin/env python3
"""
inca_floodcontrol_fast_grass_fixed.py

Flood-control model fast reimplementation (INCA-like) with GRASS hydrology.

Key points:
- Builds a master analysis grid over AOI in a projected CRS (UTM zone from AOI centroid).
- Warps/aligns all rasters to the grid (GDAL via rasterio).
- Computes retention potential (CN + impervious + slope; with riparian boost).
- Defines demand as floodplain cells that are Artificial or Agricultural ecosystems.
- Defines SPA (Service Providing Areas) using retention thresholds per ecosystem category.
- Computes flow accumulation using GRASS:
    * r.watershed -> drainage + (unweighted) accumulation
    * r.accumulate -> weighted accumulation for each SPA L1 group (format=auto)
- Computes use/unmet as ratio of SPA-weighted accumulation to total accumulation at demand pixels.
- Outputs GeoTIFF maps and summary tables by ADM1 and catchment.

Patch notes (important):
- GRASS flow accumulation can be negative and/or NULL outside region.
  We use abs() and convert non-finite to 0 before computing ratios.
- Enforce unmet >= 0 for hectares and population.

Run:
  python inca_floodcontrol_fast_grass_fixed.py

Requires:
  - Python: numpy, pandas, geopandas, rasterio
  - System: GRASS GIS (grass), gdal-bin
  - GRASS addon/module: r.accumulate (installed via g.extension if needed)

"""

from __future__ import annotations

import os
import math
import json
import shutil
import subprocess
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List

import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.crs import CRS
from rasterio.warp import reproject, Resampling
from rasterio.mask import mask
from rasterio.features import rasterize

from pathlib import Path
import shutil

PATHS = {
    "catchments": "/home/renato/testdata/inca_malaysia/data/CATCHMENT10.shp",
    "hydrobasins": "/home/renato/testdata/inca_malaysia/data/HYDROBASINS5.shp",
    "aoi": "/home/renato/testdata/inca_malaysia/data/nationalclip.shp",
    "adm1": "/home/renato/testdata/inca_malaysia/data/stateclip.shp",
    "lulc": "/home/renato/testdata/inca_malaysia/data/LULC_ROADS_tif.tif",
    "dem": "/home/renato/testdata/inca_malaysia/data/DEM_tif.tif",
    "slope": "/home/renato/testdata/inca_malaysia/data/SLOPE_tif.tif",
    "hydrosoil": "/home/renato/testdata/inca_malaysia/data/HYDROSOILGROUP4CLASS_tif.tif",
    "impervious": "/home/renato/testdata/inca_malaysia/data/GISA_MYS_tif.tif",
    "riparian": "/home/renato/testdata/inca_malaysia/data/RIPARIAN_ZONES_tif.tif",
    "floodplain": "/home/renato/testdata/inca_malaysia/data/FLOOD_DEPTHRP100_tif_tif.tif",
    "pop_density": "/home/renato/testdata/inca_malaysia/data/gpw_v4_population_density_rev11_2020_30_sec_2020_mollweide.tif",
    "cn_table": "/home/renato/testdata/inca_malaysia/data/LOOKUP TABLES/utf8/CN_TABLES.csv",
    "translation": "/home/renato/testdata/inca_malaysia/data/LOOKUP TABLES/utf8/EXTENT_ES_TRANSLATION.csv",
    "land_econ": "/home/renato/testdata/inca_malaysia/data/LOOKUP TABLES/utf8/LAND_ECONOMICSECTORS.csv",
}


# Keep your previous outputs folder name; change if you want.
OUTDIR = "/home/renato/testdata/inca_malaysia/outputs"
os.makedirs(OUTDIR, exist_ok=True)

# --------------------------------------------------
# Clean GRASS temp folder each run
# --------------------------------------------------
grass_tmp = Path(OUTDIR) / "tmp_grass"

if grass_tmp.exists():
    shutil.rmtree(grass_tmp)
    print(f"[info] Removed old GRASS temp folder: {grass_tmp}")

grass_tmp.mkdir(parents=True, exist_ok=True)



DEFAULT_TARGET_RES_M = 100.0

FLOOD_DEPTH_MIN_M = 0.05  # meters (5 cm); tweak as needed
NODATA_INT = 0
NODATA_FLOAT = -9999.0

# Ecosystem category mapping (ECOTYPE_L2 -> major groups)
ARTIF = "Artificial"
AGRIC = "Agricultural"
NATURAL = "Natural_and_semi_natural"

ECOSYSTEM_CATS = {
    ARTIF: [1.1, 1.2, 1.3, 1.4, 1.5],
    AGRIC: [2.1, 2.2, 2.3, 2.4, 2.5, 2.6, 3.1],
    NATURAL: [3.2, 4.1, 4.2, 4.3, 4.4, 4.5, 4.6, 5.1, 5.2, 5.3, 6.1, 6.2, 7.1, 7.2],
}

def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)

def choose_target_crs_utm_from_aoi(aoi_path: str) -> CRS:
    aoi = gpd.read_file(aoi_path).to_crs("EPSG:4326")
    geom = aoi.geometry.union_all()
    lon, lat = float(geom.centroid.x), float(geom.centroid.y)
    zone = int((lon + 180) // 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return CRS.from_epsg(epsg)

def pixel_area_ha(transform: rasterio.Affine) -> float:
    return abs(transform.a * transform.e) / 10000.0

def pixel_area_km2(transform: rasterio.Affine) -> float:
    return abs(transform.a * transform.e) / 1_000_000.0

@dataclass
class GridSpec:
    crs: CRS
    transform: rasterio.Affine
    width: int
    height: int
    bounds: Tuple[float, float, float, float]  # left, bottom, right, top

def build_master_grid_from_lulc(
    lulc_path: str,
    aoi_path: str,
    target_crs: CRS,
    default_res_m: float = DEFAULT_TARGET_RES_M,
) -> Tuple[GridSpec, np.ndarray, Dict]:
    aoi = gpd.read_file(aoi_path)
    with rasterio.open(lulc_path) as src:
        src_crs = src.crs
        src_nodata = src.nodata if src.nodata is not None else NODATA_INT

        # If LULC already projected and in target CRS, clip directly for best fidelity.
        if src_crs == target_crs and CRS(src_crs).is_projected:
            aoi_proj = aoi.to_crs(src_crs)
            lulc_clip, out_transform = mask(src, aoi_proj.geometry, crop=True, filled=True, nodata=src_nodata)
            lulc = lulc_clip[0].astype(np.int32)
            height, width = lulc.shape
            bounds = rasterio.transform.array_bounds(height, width, out_transform)
            profile = src.profile.copy()
            profile.update(
                crs=src_crs,
                transform=out_transform,
                height=height,
                width=width,
                nodata=src_nodata,
                compress="deflate",
                tiled=True,
                bigtiff="yes",
            )
            gs = GridSpec(crs=src_crs, transform=out_transform, width=width, height=height, bounds=bounds)
            return gs, lulc, profile

        # Otherwise: build a target grid from AOI bounds in target CRS
        aoi_tgt = aoi.to_crs(target_crs)
        minx, miny, maxx, maxy = aoi_tgt.total_bounds
        res = float(default_res_m)

        width = int(math.ceil((maxx - minx) / res))
        height = int(math.ceil((maxy - miny) / res))
        dst_transform = rasterio.transform.from_origin(minx, maxy, res, res)

        dst = np.full((height, width), src_nodata, dtype=np.int32)

        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=dst_transform,
            dst_crs=target_crs,
            resampling=Resampling.nearest,
            src_nodata=src_nodata,
            dst_nodata=src_nodata,
        )

        aoi_mask = rasterize(
            [(geom, 1) for geom in aoi_tgt.geometry],
            out_shape=(height, width),
            transform=dst_transform,
            fill=0,
            dtype=np.uint8,
        )
        dst[aoi_mask == 0] = src_nodata

        bounds = rasterio.transform.array_bounds(height, width, dst_transform)
        profile = {
            "driver": "GTiff",
            "count": 1,
            "dtype": "int32",
            "crs": target_crs,
            "transform": dst_transform,
            "width": width,
            "height": height,
            "nodata": src_nodata,
            "compress": "deflate",
            "tiled": True,
            "bigtiff": "yes",
        }
        gs = GridSpec(crs=target_crs, transform=dst_transform, width=width, height=height, bounds=bounds)
        return gs, dst, profile

def warp_raster_to_grid(
    path: str,
    gridspec: GridSpec,
    aoi_path: str,
    categorical: bool,
    dst_dtype: str,
    dst_nodata,
) -> np.ndarray:
    aoi = gpd.read_file(aoi_path).to_crs(gridspec.crs)
    with rasterio.open(path) as src:
        src_nodata = src.nodata
        if src_nodata is None:
            src_nodata = dst_nodata

        dst = np.full((gridspec.height, gridspec.width), dst_nodata, dtype=np.dtype(dst_dtype))
        resampling = Resampling.nearest if categorical else Resampling.bilinear

        reproject(
            source=rasterio.band(src, 1),
            destination=dst,
            src_transform=src.transform,
            src_crs=src.crs,
            dst_transform=gridspec.transform,
            dst_crs=gridspec.crs,
            resampling=resampling,
            src_nodata=src_nodata,
            dst_nodata=dst_nodata,
        )

        mask_aoi = rasterize(
            [(geom, 1) for geom in aoi.geometry],
            out_shape=(gridspec.height, gridspec.width),
            transform=gridspec.transform,
            fill=0,
            dtype=np.uint8,
        )
        dst[mask_aoi == 0] = dst_nodata
        return dst

def write_geotiff(path_out: str, arr: np.ndarray, profile: Dict, dtype: Optional[str] = None, nodata=None) -> None:
    prof = profile.copy()
    prof.update(count=1)
    if dtype is not None:
        prof["dtype"] = dtype
    if nodata is not None:
        prof["nodata"] = nodata
    ensure_dir(os.path.dirname(path_out))
    with rasterio.open(path_out, "w", **prof) as dst:
        dst.write(arr, 1)

def read_translation_table(path_csv: str) -> pd.DataFrame:
    df = pd.read_csv(path_csv)

    def pick_col(cands):
        for c in cands:
            for real in df.columns:
                if real.lower() == c:
                    return real
        for real in df.columns:
            rl = real.lower()
            if any(c in rl for c in cands):
                return real
        return None

    lc_col = pick_col(["landcover_id", "landcover", "lc", "lulc", "code", "id"])
    et_col = pick_col(["ecotype_l2", "ecotype", "ecosystem_type", "ecosystem", "eu_ecotype_l2"])

    if lc_col is None or et_col is None:
        raise ValueError(f"Could not detect LANDCOVER and ECOTYPE_L2 columns in {path_csv}. Columns: {df.columns.tolist()}")

    out = df[[lc_col, et_col]].copy()
    out.columns = ["LANDCOVER_ID", "ECOTYPE_L2"]
    out["ECOTYPE_L2"] = pd.to_numeric(out["ECOTYPE_L2"], errors="coerce")
    out = out.dropna()
    out["LANDCOVER_ID"] = pd.to_numeric(out["LANDCOVER_ID"], errors="coerce").astype(int)
    return out

def read_cn_table(path_csv: str) -> pd.DataFrame:
    df = pd.read_csv(path_csv)

    def pick_col_contains(keys):
        for real in df.columns:
            rl = real.lower()
            if any(k == rl for k in keys):
                return real
        for real in df.columns:
            rl = real.lower()
            if any(k in rl for k in keys):
                return real
        return None

    lc_col = pick_col_contains(["landcover_id", "landcover", "lulc", "lc"])
    soil_col = pick_col_contains(["soil", "hydro_soil", "hydrosoil", "group"])
    cn_col = pick_col_contains(["cn", "curve_number", "curve number"])

    if lc_col is None or soil_col is None or cn_col is None:
        raise ValueError(f"Could not detect required columns in CN table. Columns: {df.columns.tolist()}")

    out = df[[lc_col, soil_col, cn_col]].copy()
    out.columns = ["LANDCOVER_ID", "SOIL", "CN"]
    out["LANDCOVER_ID"] = pd.to_numeric(out["LANDCOVER_ID"], errors="coerce").astype(int)
    out["SOIL"] = pd.to_numeric(out["SOIL"], errors="coerce").astype(int)
    out["CN"] = pd.to_numeric(out["CN"], errors="coerce").astype(float)
    out = out.dropna()
    return out

def build_cn_lookup(cn_df: pd.DataFrame) -> Dict[Tuple[int, int], float]:
    d = {}
    for r in cn_df.itertuples(index=False):
        d[(int(r.LANDCOVER_ID), int(r.SOIL))] = float(r.CN)
    return d

def map_cn(lulc: np.ndarray, soil: np.ndarray, cn_lookup: Dict[Tuple[int, int], float], default_cn: float = 85.0) -> np.ndarray:
    cn = np.full(lulc.shape, default_cn, dtype=np.float32)
    valid = (lulc > 0) & (soil > 0)
    pairs = np.unique(np.stack([lulc[valid], soil[valid]], axis=1), axis=0) if np.any(valid) else np.empty((0,2), dtype=int)
    for lc, so in pairs:
        cn[(lulc == lc) & (soil == so)] = cn_lookup.get((int(lc), int(so)), default_cn)
    cn[~valid] = np.nan
    return cn

def ecocat_from_ecotype(ecotype_l2: np.ndarray) -> np.ndarray:
    out = np.zeros(ecotype_l2.shape, dtype=np.uint8)
    for cat, vals in ECOSYSTEM_CATS.items():
        code = 1 if cat == ARTIF else (2 if cat == AGRIC else 3)
        for v in vals:
            out[np.isclose(ecotype_l2, v, equal_nan=False)] = code
    return out

def l1_from_l2(ecotype_l2: np.ndarray) -> np.ndarray:
    out = np.zeros(ecotype_l2.shape, dtype=np.uint8)
    valid = ~np.isnan(ecotype_l2)
    out[valid] = np.floor(ecotype_l2[valid]).astype(np.uint8)
    return out

def compute_retention(cn: np.ndarray, impervious_pct: np.ndarray, slope_pct: np.ndarray) -> np.ndarray:
    cn_adj = cn.copy()
    imp = np.clip(impervious_pct, 0, 100)
    cn_adj = (imp / 100.0) * 98.0 + (1.0 - imp / 100.0) * cn_adj
    s = np.clip(slope_pct, 0, 60)
    cn_adj = cn_adj + 0.15 * s
    cn_adj = np.clip(cn_adj, 30, 98)
    retention = 100.0 - cn_adj
    retention[np.isnan(cn)] = np.nan
    return retention.astype(np.float32)

# ----------------------------
# GRASS bridge
# ----------------------------
def _grass_exe() -> str:
    exe = shutil.which("grass")
    if exe:
        return exe
    for cand in ("grass84", "grass83", "grass82", "grass81", "grass80"):
        exe = shutil.which(cand)
        if exe:
            return exe
    raise RuntimeError("Could not find GRASS executable. Install with: sudo apt install grass")

def _run(cmd: List[str]) -> None:
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"Command failed:\n  {' '.join(cmd)}\n\nSTDOUT:\n{p.stdout}\n\nSTDERR:\n{p.stderr}")

def grass_r_watershed_and_accumulate(
    dem_tif: str,
    out_acc_total_tif: str,
    out_drain_tif: str,
    weight_rasters: Dict[str, str],
    out_weighted_acc_tifs: Dict[str, str],
    workdir: str,
    memory_mb: int = 4096,
) -> None:
    ensure_dir(workdir)
    gisdb = os.path.join(workdir, "grassdb")
    loc = os.path.join(gisdb, "loc")
    ensure_dir(gisdb)

    grass = _grass_exe()

    # Create location from DEM CRS/extent
    _run([grass, "-c", dem_tif, loc, "--exec", "g.proj", "-p"])
    mapset = os.path.join(loc, "PERMANENT")

    _run([grass, mapset, "--exec", "r.in.gdal", f"input={dem_tif}", "output=dem", "--overwrite"])
    _run([grass, mapset, "--exec", "g.region", "raster=dem"])

    # r.watershed: produces D8 drainage + accumulation
    _run([
        grass, mapset, "--exec",
        "r.watershed",
        "elevation=dem",
        "accumulation=acc_total",
        "drainage=drain",
        f"memory={memory_mb}",
        "--overwrite"
    ])

    _run([
        grass, mapset, "--exec",
        "r.out.gdal",
        "input=acc_total",
        f"output={out_acc_total_tif}",
        "format=GTiff",
        "createopt=COMPRESS=DEFLATE",
        "createopt=TILED=YES",
        "--overwrite"
    ])
    _run([
        grass, mapset, "--exec",
        "r.out.gdal",
        "input=drain",
        f"output={out_drain_tif}",
        "format=GTiff",
        "createopt=COMPRESS=DEFLATE",
        "createopt=TILED=YES",
        "--overwrite"
    ])

    # Weighted accumulation per weight raster
    for key, w_tif in weight_rasters.items():
        out_tif = out_weighted_acc_tifs[key]
        w_name = f"w_{key}".replace(".", "_")
        acc_name = f"acc_w_{key}".replace(".", "_")

        _run([grass, mapset, "--exec", "r.in.gdal", f"input={w_tif}", f"output={w_name}", "--overwrite"])

        _run([
            grass, mapset, "--exec",
            "r.accumulate",
            "direction=drain",
            "format=auto",
            f"weight={w_name}",
            f"accumulation={acc_name}",
            "--overwrite"
        ])

        _run([
            grass, mapset, "--exec",
            "r.out.gdal",
            f"input={acc_name}",
            f"output={out_tif}",
            "format=GTiff",
            "createopt=COMPRESS=DEFLATE",
            "createopt=TILED=YES",
            "--overwrite"
        ])

# ----------------------------
# Zonal sums
# ----------------------------
def zonal_sum_by_polygons(
    polygons_path: str,
    gridspec: GridSpec,
    transform: rasterio.Affine,
    values: Dict[str, np.ndarray],
    id_field: Optional[str] = None,
) -> pd.DataFrame:
    gdf = gpd.read_file(polygons_path).to_crs(gridspec.crs)

    if id_field is None:
        for cand in ["NUTS_ID", "ADM1_ID", "STATE", "NAME_1", "NAME", "id", "ID"]:
            if cand in gdf.columns:
                id_field = cand
                break
    if id_field is None:
        id_field = gdf.columns[0]

    gdf = gdf.reset_index(drop=True)
    gdf["_zid"] = np.arange(1, len(gdf) + 1, dtype=np.int32)

    zid_raster = rasterize(
        [(geom, int(zid)) for geom, zid in zip(gdf.geometry, gdf["_zid"])],
        out_shape=(gridspec.height, gridspec.width),
        transform=transform,
        fill=0,
        dtype=np.int32,
    )

    out = pd.DataFrame([{"_zid": int(z), "zone_label": str(lbl)} for z, lbl in zip(gdf["_zid"], gdf[id_field])])

    max_id = int(zid_raster.max())
    flat_ids = zid_raster.ravel()

    for name, arr in values.items():
        flat_vals = np.nan_to_num(arr, nan=0.0).astype(np.float64).ravel()
        sums = np.bincount(flat_ids, weights=flat_vals, minlength=max_id + 1)
        out[name] = out["_zid"].map(lambda z: float(sums[z]))

    return out.drop(columns=["_zid"])

def main():
    maps_dir = os.path.join(OUTDIR, "maps")
    tables_dir = os.path.join(OUTDIR, "tables")
    tmpdir = os.path.join(OUTDIR, "tmp_grass")
    ensure_dir(maps_dir)
    ensure_dir(tables_dir)
    ensure_dir(tmpdir)

    target_crs = choose_target_crs_utm_from_aoi(PATHS["aoi"])
    print(f"[INFO] Target CRS: {target_crs.to_string()}")

    gridspec, lulc, lulc_profile = build_master_grid_from_lulc(PATHS["lulc"], PATHS["aoi"], target_crs)
    px_ha = pixel_area_ha(gridspec.transform)
    px_km2 = pixel_area_km2(gridspec.transform)
    print(f"[INFO] Master grid: {gridspec.width} x {gridspec.height}, pixel={math.sqrt(px_ha*10000):.2f} m, area={px_ha:.4f} ha")

    dem = warp_raster_to_grid(PATHS["dem"], gridspec, PATHS["aoi"], categorical=False, dst_dtype="float32", dst_nodata=np.nan).astype(np.float32)
    slope = warp_raster_to_grid(PATHS["slope"], gridspec, PATHS["aoi"], categorical=False, dst_dtype="float32", dst_nodata=np.nan).astype(np.float32)
    hydrosoil = warp_raster_to_grid(PATHS["hydrosoil"], gridspec, PATHS["aoi"], categorical=True, dst_dtype="int32", dst_nodata=0).astype(np.int32)
    imperv = warp_raster_to_grid(PATHS["impervious"], gridspec, PATHS["aoi"], categorical=False, dst_dtype="float32", dst_nodata=np.nan).astype(np.float32)
    riparian = warp_raster_to_grid(PATHS["riparian"], gridspec, PATHS["aoi"], categorical=True, dst_dtype="int32", dst_nodata=0).astype(np.int32)
    flood = warp_raster_to_grid(PATHS["floodplain"], gridspec, PATHS["aoi"],categorical=True, dst_dtype="float32", dst_nodata=np.nan).astype(np.float32)

    pop_density = warp_raster_to_grid(PATHS["pop_density"], gridspec, PATHS["aoi"], categorical=False, dst_dtype="float32", dst_nodata=np.nan).astype(np.float32)
    pop_count = pop_density * px_km2

    trans = read_translation_table(PATHS["translation"])
    cn_df = read_cn_table(PATHS["cn_table"])
    cn_lookup = build_cn_lookup(cn_df)

    lc2eco = dict(zip(trans["LANDCOVER_ID"].astype(int), trans["ECOTYPE_L2"].astype(float)))

    ecotype_l2 = np.full(lulc.shape, np.nan, dtype=np.float32)
    unique_lc = np.unique(lulc[lulc > 0])
    for lc in unique_lc:
        if int(lc) in lc2eco:
            ecotype_l2[lulc == lc] = float(lc2eco[int(lc)])

    ecocat = ecocat_from_ecotype(ecotype_l2)
    l1 = l1_from_l2(ecotype_l2)

    cn = map_cn(lulc, hydrosoil, cn_lookup, default_cn=85.0)
    retention = compute_retention(cn, imperv, slope)

    # Riparian boost for natural areas
    rip = (riparian > 0) & (ecocat == 3) & ~np.isnan(retention)
    if np.any(rip):
        retention[rip] = np.nanmax(retention[rip])

    float_profile = lulc_profile.copy()
    float_profile.update(dtype="float32", nodata=np.nan)

    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_potential_retention.tif"),
                  retention.astype(np.float32), float_profile, dtype="float32", nodata=np.nan)

    # Demand
    print(f"[INFO] Flood demand threshold: flood >= {FLOOD_DEPTH_MIN_M} m")
    flood_mask = (~np.isnan(flood)) & (flood >= FLOOD_DEPTH_MIN_M)
    demand_mask = flood_mask & ((ecocat == 1) | (ecocat == 2))

    demand_lc = np.zeros(lulc.shape, dtype=np.int32)
    demand_lc[demand_mask] = lulc[demand_mask]
    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_demand_LC.tif"),
                  demand_lc, lulc_profile, dtype="int32", nodata=0)

    # Population exposure (count)
    pop_exposure = np.zeros(lulc.shape, dtype=np.float32)
    pop_exposure[demand_mask] = np.nan_to_num(pop_count[demand_mask], nan=0.0).astype(np.float32)
    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_population_exposure_count.tif"),
                  pop_exposure, float_profile, dtype="float32", nodata=np.nan)

    # SPA thresholds (same heuristic)
    thresholds = {}
    for code, name in [(1, ARTIF), (2, AGRIC), (3, NATURAL)]:
        vals = retention[(ecocat == code) & ~np.isnan(retention)]
        if vals.size < 100:
            thresholds[name] = float("nan")
        else:
            mu = float(np.mean(vals))
            sd = float(np.std(vals))
            thresholds[name] = (mu + sd) if name in (ARTIF, AGRIC) else max(0.0, mu - sd)

    spa = np.zeros(lulc.shape, dtype=np.uint8)
    for code, name in [(1, ARTIF), (2, AGRIC), (3, NATURAL)]:
        thr = thresholds.get(name, np.nan)
        if np.isnan(thr):
            continue
        spa[(ecocat == code) & ~np.isnan(retention) & (retention >= thr)] = 1

    spa_profile = lulc_profile.copy()
    spa_profile.update(dtype="uint8", nodata=0)
    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_SPA.tif"),
                  spa.astype(np.uint8), spa_profile, dtype="uint8", nodata=0)

    pd.DataFrame([{"ecosystem_category": k, "threshold_retention": v} for k, v in thresholds.items()]).to_csv(
        os.path.join(tables_dir, "floodcontrol_table_SPA_thresholds.csv"), index=False
    )

    # ----------------------------
    # HYDROLOGY (GRASS)
    # ----------------------------
    print("[INFO] Computing flow accumulation (GRASS r.watershed + r.accumulate)...")

    dem_path = os.path.join(tmpdir, "dem_total.tif")
    dem_out = dem.astype(np.float32, copy=True)
    dem_out[np.isnan(dem_out)] = NODATA_FLOAT
    dem_prof = float_profile.copy()
    dem_prof.update(dtype="float32", nodata=NODATA_FLOAT, compress="deflate", tiled=True, bigtiff="yes")
    write_geotiff(dem_path, dem_out, dem_prof, dtype="float32", nodata=NODATA_FLOAT)

    supply_l1_types = sorted([int(x) for x in np.unique(l1[(l1 > 0) & (spa == 1)])])
    print(f"[INFO] SPA L1 ecosystem types present: {supply_l1_types}")

    weight_rasters: Dict[str, str] = {}
    weighted_out_tifs: Dict[str, str] = {}

    for t in supply_l1_types:
        w = np.zeros(lulc.shape, dtype=np.float32)
        w[(spa == 1) & (l1 == t)] = 1.0
        w_path = os.path.join(tmpdir, f"w_spa_l1_{t}.tif")
        w_prof = float_profile.copy()
        w_prof.update(dtype="float32", nodata=0.0, compress="deflate", tiled=True, bigtiff="yes")
        write_geotiff(w_path, w.astype(np.float32), w_prof, dtype="float32", nodata=0.0)

        key = f"spa_l1_{t}"
        weight_rasters[key] = w_path
        weighted_out_tifs[key] = os.path.join(tmpdir, f"acc_{key}.tif")

    acc_total_tif = os.path.join(tmpdir, "acc_total.tif")
    drain_tif = os.path.join(tmpdir, "drain_total.tif")

    # Clean old grassdb (avoids stale runs)
    grassdb = os.path.join(tmpdir, "grassdb")
    if os.path.isdir(grassdb):
        shutil.rmtree(grassdb, ignore_errors=True)

    grass_r_watershed_and_accumulate(
        dem_tif=dem_path,
        out_acc_total_tif=acc_total_tif,
        out_drain_tif=drain_tif,
        weight_rasters=weight_rasters,
        out_weighted_acc_tifs=weighted_out_tifs,
        workdir=tmpdir,
        memory_mb=8192,
    )

    with rasterio.open(acc_total_tif) as src:
        acc_total = src.read(1).astype(np.float32)

    # PATCH: handle GRASS sign conventions and NULLs
    acc_total = np.abs(acc_total)
    acc_total[~np.isfinite(acc_total)] = 0.0

    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_flow_accumulation_total.tif"),
                  acc_total, float_profile, dtype="float32", nodata=np.nan)

    acc_spa_sum = np.zeros_like(acc_total, dtype=np.float32)

    for t in supply_l1_types:
        key = f"spa_l1_{t}"
        with rasterio.open(weighted_out_tifs[key]) as src:
            acc_t = src.read(1).astype(np.float32)

        # PATCH: handle sign/NULLs
        acc_t = np.abs(acc_t)
        acc_t[~np.isfinite(acc_t)] = 0.0

        acc_spa_sum += acc_t

        write_geotiff(os.path.join(maps_dir, f"floodcontrol_map_flow_accumulation_SPA_L1_{t}.tif"),
                      acc_t, float_profile, dtype="float32", nodata=np.nan)

    ratio = np.zeros_like(acc_total, dtype=np.float32)
    valid_div = acc_total > 0
    ratio[valid_div] = acc_spa_sum[valid_div] / acc_total[valid_div]
    ratio = np.clip(ratio, 0.0, 1.0)

    demand_ha = np.zeros_like(acc_total, dtype=np.float32)
    demand_ha[demand_mask] = float(px_ha)

    use_ha = np.zeros_like(acc_total, dtype=np.float32)
    use_ha[demand_mask] = demand_ha[demand_mask] * ratio[demand_mask]

    unmet_ha = np.maximum(demand_ha - use_ha, 0.0)

    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_use_hectare.tif"),
                  use_ha, float_profile, dtype="float32", nodata=np.nan)
    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_unmet_hectare.tif"),
                  unmet_ha, float_profile, dtype="float32", nodata=np.nan)

    use_agri = np.zeros_like(use_ha, dtype=np.float32)
    use_artif = np.zeros_like(use_ha, dtype=np.float32)
    unmet_agri = np.zeros_like(use_ha, dtype=np.float32)
    unmet_artif = np.zeros_like(use_ha, dtype=np.float32)

    ag = demand_mask & (ecocat == 2)
    ar = demand_mask & (ecocat == 1)

    use_agri[ag] = use_ha[ag]
    unmet_agri[ag] = unmet_ha[ag]
    use_artif[ar] = use_ha[ar]
    unmet_artif[ar] = unmet_ha[ar]

    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_use_agricultural_hectare.tif"),
                  use_agri, float_profile, dtype="float32", nodata=np.nan)
    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_use_artificial_hectare.tif"),
                  use_artif, float_profile, dtype="float32", nodata=np.nan)
    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_unmet_agricultural_hectare.tif"),
                  unmet_agri, float_profile, dtype="float32", nodata=np.nan)
    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_unmet_artificial_hectare.tif"),
                  unmet_artif, float_profile, dtype="float32", nodata=np.nan)

    pop_use = np.zeros_like(pop_exposure, dtype=np.float32)
    pop_use[demand_mask] = pop_exposure[demand_mask] * ratio[demand_mask]
    pop_unmet = np.maximum(pop_exposure - pop_use, 0.0)

    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_use_population_count.tif"),
                  pop_use, float_profile, dtype="float32", nodata=np.nan)
    write_geotiff(os.path.join(maps_dir, "floodcontrol_map_unmet_population_count.tif"),
                  pop_unmet, float_profile, dtype="float32", nodata=np.nan)

    print("[INFO] Writing summary tables...")

    values_for_zonal = {
        "demand_ha": demand_ha,
        "use_ha": use_ha,
        "unmet_ha": unmet_ha,
        "pop_exposed": pop_exposure,
        "pop_use": pop_use,
        "pop_unmet": pop_unmet,
    }

    adm1_df = zonal_sum_by_polygons(PATHS["adm1"], gridspec, gridspec.transform, values_for_zonal)
    adm1_df.to_csv(os.path.join(tables_dir, "floodcontrol_summary_by_adm1.csv"), index=False)

    catch_df = zonal_sum_by_polygons(PATHS["catchments"], gridspec, gridspec.transform, values_for_zonal)
    catch_df.to_csv(os.path.join(tables_dir, "floodcontrol_summary_by_catchment.csv"), index=False)

    national = {k: float(np.nansum(v)) for k, v in values_for_zonal.items()}
    with open(os.path.join(tables_dir, "floodcontrol_summary_national.json"), "w", encoding="utf-8") as f:
        json.dump(national, f, indent=2)

    print("[DONE] Outputs written to:", OUTDIR)
    print("[INFO] National totals:", national)

def _fmt_duration(seconds: float) -> str:
    seconds = int(round(seconds))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    if h:
        return f"{h}h {m}m {s}s"
    if m:
        return f"{m}m {s}s"
    return f"{s}s"

if __name__ == "__main__":
    import time

    t0 = time.perf_counter()
    main()
    elapsed = time.perf_counter() - t0

    print(f"Flood control model ran in {_fmt_duration(elapsed)}.")

