# -*- coding: utf-8 -*-
"""Generate, calibrate, assign 2000 m petrophysics, hash, and QC all 120 formal static models
for prod_2000m_v1_20261223 (5 NTG x 3 ISBX x 8 pre-registered geological seeds).

Strictly adheres to Sections 2 & 6 of the 2026-12-23 execution manual:
  - Pre-registered matrix: NTG in (0.12, 0.24, 0.31, 0.40, 0.50) x ISBX in (20, 80, 160)
    x GEO_SEEDS (2101..2108) = 120 models.
  - Fixed thick FLUMY deposit zul=60.0 m, common frozen 45-layer elevation window
    z_center = [6.0, 50.0] m (z_iface = [5.5, 50.5] m, idx 16..61 of zb=-10..zt=75, dz=1.0 m).
  - Strictly ZERO code-255, ZERO UDF-0, ZERO padding, ZERO unrecognized facies codes.
  - NTG calibration strictly |NTG_actual - NTG_target| <= 0.006 on the frozen 45-layer window.
    Reports any calibration failure honestly; NEVER swaps seeds for well-sand or dynamic results.
  - Exact 2000 m heterogeneous petrophysics (phi_seed=2024, k_seed=77, kv/kh=0.1) with strict
    facies whitelist {1,2,3,5} sand, {7} levee, {4,6,8,9} fine_lowk; separately reports crevasse
    splay codes (4, 6) volume fraction and perforation intersection.
  - Refuses to overwrite existing model files (resumes completed verified models cleanly).
  - Runs 24 single-threaded workers pinned to Group 2 (24 physical cores; Group 0 100% free,
    Group 1 reserved for GEM) for maximum speed without interfering with GEM or Group 0.
"""
import contextlib
import ctypes as ct
import datetime
import hashlib
import io
import json
import os
import pathlib
import struct
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from ctypes import wintypes as wt

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, generate_binary_structure, label

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "config"))
import prod_config_v1 as C

SAND_ARR = np.array(C.SAND_CODES, dtype=np.uint8)
LEVEE_ARR = np.array(C.LEVEE_CODES, dtype=np.uint8)
FINE_ARR = np.array(C.FINE_LOWK_CODES, dtype=np.uint8)
CREV_ARR = np.array(C.CREVASSE_CODES, dtype=np.uint8)

MAX_WORKERS = 24
MAX_LAUNCHES_PER_PAIR = 55  # shared across all 5 NTG targets for one (seed, arch)

# Empirically centered initial NG probes per architecture for 5 targets [0.12, 0.24, 0.31, 0.40, 0.50]
INIT_PROBES = {
    "poor":     [10.0, 21.0, 28.0, 37.5, 48.5],
    "standard": [8.5,  19.0, 26.0, 34.5, 45.0],
    "good":     [7.0,  16.5, 22.5, 30.0, 41.0],
}

ii, jj = np.meshgrid(np.arange(C.NCORE), np.arange(C.NCORE), indexing="ij")
DIST_M = np.hypot((ii - C.CORE_WI) * C.CORE_DX, (jj - C.CORE_WJ) * C.CORE_DY)
MASK_30 = DIST_M <= 30.0 + 1e-9
MASK_60 = DIST_M <= 60.0 + 1e-9
MASK_90 = DIST_M <= 90.0 + 1e-9


def pin_current_process_to_group2():
    """Pin FLUMY worker process onto Group 2 (leaving Group 0 100% free & Group 1 for GEM)."""
    try:
        K = ct.WinDLL("kernel32", use_last_error=True)
        class GA(ct.Structure):
            _fields_ = [("Mask", ct.c_size_t), ("Group", ct.c_ushort), ("Reserved", ct.c_ushort * 3)]
        size = wt.DWORD()
        K.GetLogicalProcessorInformationEx(0, None, ct.byref(size))
        buf = ct.create_string_buffer(size.value)
        if not K.GetLogicalProcessorInformationEx(0, buf, ct.byref(size)):
            return
        groups = {}
        off = 0
        while off < size.value:
            _, step = struct.unpack_from("II", buf, off)
            mask, grp = struct.unpack_from("QH", buf, off + 32)
            groups.setdefault(grp, []).append(mask & -mask)
            off += step
        if 2 not in groups:
            return
        all_g2 = sum(sorted(set(groups[2])))
        ga = GA(Mask=all_g2, Group=2)
        prev = GA()
        K.SetThreadGroupAffinity.argtypes = [wt.HANDLE, ct.POINTER(GA), ct.POINTER(GA)]
        K.SetThreadGroupAffinity(K.GetCurrentThread(), ct.byref(ga), ct.byref(prev))
    except Exception:
        pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def nested_field(shape, rng):
    field = np.zeros(shape, dtype=np.float64)
    for sx, sz, w in C.PETRO_NESTS:
        z = rng.standard_normal(shape)
        z = gaussian_filter(z, sigma=(sx, sx, sz), mode="mirror")
        field += w * (z / z.std())
    return field / field.std()


def assign_petro_2000m(fac, grain):
    """Exact 2000 m heterogeneous petrophysics with strict facies whitelist validation."""
    uniq = set(int(x) for x in np.unique(fac))
    bad = uniq - C.ALL_VALID_FACIES_CODES
    if bad:
        raise ValueError(f"Unrecognized FLUMY facies codes: {sorted(bad)}")

    masks = {
        "sand": np.isin(fac, SAND_ARR),
        "levee": np.isin(fac, LEVEE_ARR),
        "fine_lowk": np.isin(fac, FINE_ARR),
    }
    assert np.all(masks["sand"] | masks["levee"] | masks["fine_lowk"])
    g = np.clip(grain.astype(np.float64), 0.0, 1.0)

    rng_phi = np.random.default_rng(C.PETRO_PHI_SEED)
    z_phi = nested_field(fac.shape, rng_phi)
    poro = np.zeros(fac.shape, dtype=np.float64)
    for key, m in masks.items():
        if not m.any():
            continue
        gc = g[m] - g[m].mean()
        phi = C.PHI_CENTER[key] + C.GRAIN_AMP * gc + C.SIG_PHI[key] * z_phi[m]
        lo, hi = C.PHI_BOUNDS[key]
        poro[m] = np.clip(phi, lo, hi)

    rng_k = np.random.default_rng(C.PETRO_K_SEED)
    z_k = np.clip(nested_field(fac.shape, rng_k), -C.Z_CAP, C.Z_CAP)
    kh = np.zeros(fac.shape, dtype=np.float64)
    for key, m in masks.items():
        if not m.any():
            continue
        zc = z_k[m] - z_k[m].mean()
        c_f = C.K_ANCHOR_MD[key] / (C.PHI_CENTER[key] ** C.POWER_N)
        kh[m] = c_f * (poro[m] ** C.POWER_N) * (10.0 ** (C.SIG_LOG[key] * zc))
    kv = kh * C.KV_KH_RATIO
    assert np.isfinite(poro).all() and np.isfinite(kh).all() and (kh > 0).all()
    return poro, kh, kv, masks


def launch_window(seed, isbx, ng):
    import flumy
    t0 = time.time()
    f = flumy.Flumy(C.NCORE, C.NCORE, C.CORE_DX, verbose=False)
    with contextlib.redirect_stdout(io.StringIO()):
        f.launch(seed=int(seed), hmax=float(C.FLUMY_HMAX), isbx=int(isbx), ng=float(ng), zul=float(C.FLUMY_ZUL))
        fac_blk, grain_blk, age_blk = f.getBlock(C.CORE_DZ, zb=float(C.FLUMY_ZB_COMMON), zt=float(C.FLUMY_ZT_COMMON))
    dt = time.time() - t0
    fac_arr = np.asarray(fac_blk, dtype=np.uint8)
    grain_arr = np.asarray(grain_blk, dtype=np.float32)
    age_arr = np.asarray(age_blk, dtype=np.int32)
    fw = fac_arr[:, :, C.WINDOW_IDX0:C.WINDOW_IDX1].copy()
    gw = grain_arr[:, :, C.WINDOW_IDX0:C.WINDOW_IDX1].copy()
    aw = age_arr[:, :, C.WINDOW_IDX0:C.WINDOW_IDX1].copy()
    assert fw.shape == (C.NCORE, C.NCORE, C.CORE_NZ)
    n255 = int((fw == 255).sum())
    n0 = int((fw == 0).sum())
    bad = set(int(x) for x in np.unique(fw)) - C.ALL_VALID_FACIES_CODES
    valid = (n255 == 0) and (n0 == 0) and (len(bad) == 0)
    ntg = float(np.isin(fw, SAND_ARR).mean()) if valid else np.nan
    return dict(valid=valid, n255=n255, n0=n0, bad_codes=sorted(bad), ntg=ntg, fw=fw, gw=gw, aw=aw, sec=round(dt, 2))


def model_path(arch, tgt, seed):
    tc = int(round(tgt * 100))
    return C.MODELS_DIR / f"prod2000m_v1_{arch}_t{tc:02d}_s{seed}.npz"


def calibrate_pair_worker(args):
    """Calibrate all 5 NTG targets for one (seed, arch, label, isbx) sharing a single NG cache."""
    seed, arch, label_name, isbx = args
    pin_current_process_to_group2()
    t_pair = time.time()
    cache = {}
    launch_count = [0]
    results = []

    def eval_ng(ng_val):
        ng_r = round(float(ng_val), 4)
        if ng_r in cache:
            return ng_r
        if launch_count[0] >= MAX_LAUNCHES_PER_PAIR:
            return None
        launch_count[0] += 1
        cache[ng_r] = launch_window(seed, isbx, ng_r)
        return ng_r

    def valid_pts():
        return sorted(p for p, rec in cache.items() if rec["valid"])

    def best_hit(tgt):
        hits = [p for p, rec in cache.items() if rec["valid"] and abs(rec["ntg"] - tgt) <= C.NTG_TOL]
        if not hits:
            return None
        return min(hits, key=lambda p: (abs(cache[p]["ntg"] - tgt), p))

    def best_valid(tgt):
        pts = valid_pts()
        if not pts:
            return None
        return min(pts, key=lambda p: (abs(cache[p]["ntg"] - tgt), p))

    # Check which targets still need building (resume without overwriting existing verified files)
    todo = []
    for tgt in C.TARGET_NTGS:
        mp = model_path(arch, tgt, seed)
        if mp.exists():
            d0 = np.load(mp)
            ntg0 = float(np.isin(d0["fac"], SAND_ARR).mean())
            assert abs(ntg0 - tgt) <= C.NTG_TOL, f"Existing file failed NTG check: {mp}"
            results.append(dict(seed=seed, arch=arch, label=label_name, isbx=isbx, target_ntg=tgt,
                                status="EXISTING_OK", ng=float(d0["ng"]), actual_ntg=ntg0,
                                ntg_err=ntg0 - tgt, n_invalid=0, path=str(mp)))
        else:
            todo.append(tgt)

    if todo:
        # Initial 5 targeted probes cover the full 0.12-0.50 range in 5 calls
        for ng_p in INIT_PROBES[arch]:
            eval_ng(ng_p)
        # Ensure upper/lower ends bracket 0.12 and 0.50
        for _ in range(4):
            pts = valid_pts()
            if not pts:
                break
            ntgs = [cache[p]["ntg"] for p in pts]
            if min(ntgs) > min(todo) and pts[0] > 1.5:
                eval_ng(max(1.5, pts[0] - 2.5))
            elif max(ntgs) < max(todo) and pts[-1] < 64.0:
                eval_ng(min(64.0, pts[-1] + 5.0))
            else:
                break

        local_offs = [0.6, -0.6, 0.3, -0.3, 0.15, -0.15, 0.08, -0.08, 1.2, -1.2, 2.0, -2.0]
        for tgt in todo:
            # Refine until hit or budget reached
            local_steps = 0
            while best_hit(tgt) is None and launch_count[0] < MAX_LAUNCHES_PER_PAIR and local_steps < 12:
                local_steps += 1
                pts = valid_pts()
                if not pts:
                    break
                cross = [(pts[i], pts[i + 1]) for i in range(len(pts) - 1)
                         if (cache[pts[i]]["ntg"] - tgt) * (cache[pts[i + 1]]["ntg"] - tgt) <= 0]
                tried = False
                if cross:
                    # Secant / midpoint inside tightest sign-change bracket
                    for lo, hi in sorted(cross, key=lambda ab: ab[1] - ab[0]):
                        ylo, yhi = cache[lo]["ntg"], cache[hi]["ntg"]
                        if abs(yhi - ylo) > 1e-6 and local_steps <= 4:
                            w = np.clip((tgt - ylo) / (yhi - ylo), 0.2, 0.8)
                            cand = round(lo + w * (hi - lo), 4)
                        else:
                            cand = round(0.5 * (lo + hi), 4)
                        if hi - lo >= 0.04 and cand not in cache:
                            eval_ng(cand)
                            tried = True
                            break
                if not tried:
                    b = best_valid(tgt)
                    for off in local_offs:
                        cand = round(b + off, 4)
                        if 1.5 <= cand <= 65.0 and cand not in cache:
                            eval_ng(cand)
                            tried = True
                            break
                if not tried:
                    break

            win_ng = best_hit(tgt)
            n_inv = sum(1 for r in cache.values() if not r["valid"])
            mp = model_path(arch, tgt, seed)
            if win_ng is None:
                b = best_valid(tgt)
                results.append(dict(
                    seed=seed, arch=arch, label=label_name, isbx=isbx, target_ntg=tgt,
                    status="CAL_FAIL", ng=b,
                    actual_ntg=cache[b]["ntg"] if b is not None else np.nan,
                    ntg_err=(cache[b]["ntg"] - tgt) if b is not None else np.nan,
                    n_invalid=n_inv, path="",
                ))
                continue

            rec = cache[win_ng]
            fw, gw, aw = rec["fw"], rec["gw"], rec["aw"]
            poro, kh, kv, _ = assign_petro_2000m(fw, gw)
            ntg_act = float(np.isin(fw, SAND_ARR).mean())
            assert abs(ntg_act - tgt) <= C.NTG_TOL
            assert not mp.exists(), f"Refusing overwrite: {mp}"
            np.savez_compressed(
                mp,
                fac=fw, grain=gw, age=aw,
                poro=poro.astype(np.float32), kh=kh.astype(np.float32), kv=kv.astype(np.float32),
                depth_centers_m=np.array([2000.0 - k for k in range(C.CORE_NZ)], dtype=np.float64),
                z_centers_flumy=np.array([C.FLUMY_ZB_COMMON + (C.WINDOW_IDX0 + k) * C.CORE_DZ for k in range(C.CORE_NZ)], dtype=np.float64),
                seed=int(seed), arch=arch, label=label_name, isbx=int(isbx),
                target_ntg=float(tgt), actual_ntg=float(ntg_act), ng=float(win_ng),
                zul=float(C.FLUMY_ZUL), window_idx0=int(C.WINDOW_IDX0), window_idx1=int(C.WINDOW_IDX1),
                phi_seed=int(C.PETRO_PHI_SEED), k_seed=int(C.PETRO_K_SEED),
                config_version=C.VERSION,
            )
            results.append(dict(
                seed=seed, arch=arch, label=label_name, isbx=isbx, target_ntg=tgt,
                status="OK", ng=float(win_ng), actual_ntg=ntg_act,
                ntg_err=ntg_act - tgt, n_invalid=n_inv, path=str(mp),
            ))

    return dict(seed=seed, arch=arch, launches=launch_count[0], elapsed_s=round(time.time() - t_pair, 1), results=results)


def compute_lh_cgeo(sand):
    sx = sand.sum() / max(1, int(sand[0, :, :].sum() + (sand[1:, :, :] & ~sand[:-1, :, :]).sum())) * C.CORE_DX
    sy = sand.sum() / max(1, int(sand[:, 0, :].sum() + (sand[:, 1:, :] & ~sand[:, :-1, :]).sum())) * C.CORE_DY
    lh_m = 0.5 * (sx + sy)
    tz_m = sand.sum() / max(1, int(sand[:, :, 0].sum() + (sand[:, :, 1:] & ~sand[:, :, :-1]).sum())) * C.CORE_DZ
    lab, _ = label(sand, structure=generate_binary_structure(3, 1))
    sizes = np.bincount(lab.ravel()); sizes[0] = 0
    c_geo = float(sizes.max() / max(1, int(sand.sum())))
    return float(lh_m), float(tz_m), float(c_geo)


def full_static_qc(cal_rows):
    """Cell-by-cell readback QC across all 120 formal static models (per-facies quantiles, crevasse 4/6, hashes)."""
    qc_rows = []
    petro_rows = []
    hash_rows = []

    for r in cal_rows:
        if r["status"] not in ("OK", "EXISTING_OK"):
            qc_rows.append(dict(
                tag=f"{r['arch']}_t{int(round(r['target_ntg']*100)):02d}_s{r['seed']}",
                arch=r["arch"], label=r["label"], isbx=r["isbx"], target_ntg=r["target_ntg"],
                seed=r["seed"], status=r["status"], ng=r["ng"], actual_ntg=r["actual_ntg"],
                ntg_err=r["ntg_err"],
            ))
            continue

        mp = pathlib.Path(r["path"])
        tag = f"{r['arch']}_t{int(round(r['target_ntg']*100)):02d}_s{r['seed']}"
        d = np.load(mp)
        fac = d["fac"]
        poro = d["poro"].astype(np.float64)
        kh = d["kh"].astype(np.float64)
        kv = d["kv"].astype(np.float64)

        assert fac.shape == (C.NCORE, C.NCORE, C.CORE_NZ)
        uniq = sorted(int(x) for x in np.unique(fac))
        bad = set(uniq) - C.ALL_VALID_FACIES_CODES
        assert len(bad) == 0, f"Bad codes {bad} in {mp}"
        assert np.isfinite(poro).all() and np.isfinite(kh).all() and np.isfinite(kv).all()
        assert np.allclose(kv, kh * C.KV_KH_RATIO, rtol=1e-5)

        sand = np.isin(fac, SAND_ARR)
        levee = np.isin(fac, LEVEE_ARR)
        fine = np.isin(fac, FINE_ARR)
        f4 = (fac == 4)
        f6 = (fac == 6)

        actual_ntg = float(sand.mean())
        lh_m, tz_m, c_geo = compute_lh_cgeo(sand)

        # Wellbore W1 perforation (k=15..29)
        wf = fac[C.CORE_WI, C.CORE_WJ, C.CORE_PERF_K0:C.CORE_PERF_K1]
        ws = sand[C.CORE_WI, C.CORE_WJ, C.CORE_PERF_K0:C.CORE_PERF_K1]
        wl = levee[C.CORE_WI, C.CORE_WJ, C.CORE_PERF_K0:C.CORE_PERF_K1]
        w_crev4 = (wf == 4)
        w_crev6 = (wf == 6)
        wkh = kh[C.CORE_WI, C.CORE_WJ, C.CORE_PERF_K0:C.CORE_PERF_K1]
        sp = sand[:, :, C.CORE_PERF_K0:C.CORE_PERF_K1]

        qc_rows.append(dict(
            tag=tag, arch=r["arch"], label=r["label"], isbx=r["isbx"],
            target_ntg=r["target_ntg"], seed=r["seed"], status=r["status"],
            ng=round(float(r["ng"]), 4),
            actual_ntg=actual_ntg,
            ntg_err=actual_ntg - r["target_ntg"],
            n_255=int((fac == 255).sum()),
            n_udf0=int((fac == 0).sum()),
            uniq_fac=",".join(map(str, uniq)),
            sand_pct=float(sand.mean() * 100.0),
            levee_pct=float(levee.mean() * 100.0),
            fine_lowk_pct=float(fine.mean() * 100.0),
            crevasse4_pct=float(f4.mean() * 100.0),
            crevasse6_pct=float(f6.mean() * 100.0),
            crevasse46_pct=float((f4 | f6).mean() * 100.0),
            perf_sand_m=int(ws.sum()),
            perf_levee_m=int(wl.sum()),
            perf_crev4_m=int(w_crev4.sum()),
            perf_crev6_m=int(w_crev6.sum()),
            perf_crev46_hit=bool((w_crev4 | w_crev6).any()),
            perf_kh_sum_mDm=float(wkh.sum()),
            fnw_30=float(sp[MASK_30, :].mean()),
            fnw_60=float(sp[MASK_60, :].mean()),
            fnw_90=float(sp[MASK_90, :].mean()),
            lh_m=lh_m, tz_m=tz_m, c_geo=c_geo,
            top_k44_sand_pct=float(sand[:, :, 44].mean() * 100.0),
            unbrok_fine_up_pct=float(fine[:, :, 30:45].all(axis=2).mean() * 100.0),
        ))

        for fk, m in (("sand", sand), ("levee", levee), ("fine_lowk", fine)):
            if not m.any():
                continue
            pv, kv_h = poro[m], kh[m]
            petro_rows.append(dict(
                tag=tag, target_ntg=r["target_ntg"], label=r["label"], seed=r["seed"], facies_group=fk,
                n_cells=int(m.sum()),
                phi_min=float(pv.min()), phi_p05=float(np.percentile(pv, 5)),
                phi_p50=float(np.percentile(pv, 50)), phi_p95=float(np.percentile(pv, 95)),
                phi_max=float(pv.max()),
                kh_min=float(kv_h.min()), kh_p05=float(np.percentile(kv_h, 5)),
                kh_p50=float(np.percentile(kv_h, 50)), kh_p95=float(np.percentile(kv_h, 95)),
                kh_max=float(kv_h.max()),
            ))

        hash_rows.append(dict(
            tag=tag, target_ntg=r["target_ntg"], label=r["label"], seed=r["seed"],
            source_path=str(mp), size_bytes=mp.stat().st_size, sha256=sha256_file(mp),
        ))

    return pd.DataFrame(qc_rows), pd.DataFrame(petro_rows), pd.DataFrame(hash_rows)


def main():
    C.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    C.LOGS_DIR.mkdir(parents=True, exist_ok=True)

    pairs = [(seed, arch, lbl, isbx) for seed in C.GEO_SEEDS for (arch, lbl, isbx) in C.ARCHITECTURES]
    print(f"=== BUILDING 120 FORMAL 2000 m STATIC MODELS (24 pairs x 5 NTGs, zul={C.FLUMY_ZUL} m, win_idx=[{C.WINDOW_IDX0},{C.WINDOW_IDX1})) ===", flush=True)
    print(f"Pre-registered seeds: {list(C.GEO_SEEDS)}", flush=True)
    print(f"Pre-registered NTGs:  {list(C.TARGET_NTGS)} (tol +/-{C.NTG_TOL})", flush=True)
    print(f"Concurrency: {MAX_WORKERS} single-threaded FLUMY workers pinned to Group 2", flush=True)

    t0 = time.time()
    all_cal = []
    pair_logs = []
    with ProcessPoolExecutor(max_workers=MAX_WORKERS) as ex:
        futs = {ex.submit(calibrate_pair_worker, p): p for p in pairs}
        done_n = 0
        for fut in as_completed(futs):
            res = fut.result()
            done_n += 1
            pair_logs.append(dict(seed=res["seed"], arch=res["arch"], launches=res["launches"], elapsed_s=res["elapsed_s"]))
            all_cal.extend(res["results"])
            n_ok_p = sum(1 for x in res["results"] if x["status"] in ("OK", "EXISTING_OK"))
            errs = [f"{x['target_ntg']:.2f}:{x['ntg_err']:+.4f}" if x["status"] != "CAL_FAIL" else f"{x['target_ntg']:.2f}:FAIL" for x in res["results"]]
            print(f"  [{done_n:2d}/24] seed={res['seed']} {res['arch']:<8s} ok={n_ok_p}/5 calls={res['launches']:2d} ({res['elapsed_s']:5.1f}s) | {' '.join(errs)}", flush=True)

    # Sort deterministically
    arch_ord = {"poor": 0, "standard": 1, "good": 2}
    all_cal.sort(key=lambda r: (r["target_ntg"], arch_ord[r["arch"]], r["seed"]))

    print("\n=== RUNNING CELL-BY-CELL STATIC QC & SHA-256 HASHING ON ALL 120 MODELS ===", flush=True)
    df_qc, df_petro, df_hash = full_static_qc(all_cal)

    df_qc.to_csv(C.TABLES_DIR / "static_models_120_qc.csv", index=False)
    df_petro.to_csv(C.TABLES_DIR / "static_models_120_petro_quantiles.csv", index=False)
    df_hash.to_csv(C.TABLES_DIR / "static_models_120_hashes.csv", index=False)

    # Group summary table (15 groups)
    ok_df = df_qc[df_qc["status"].isin(["OK", "EXISTING_OK"])]
    grp = ok_df.groupby(["target_ntg", "label"], sort=False).agg(
        n_ok=("seed", "count"),
        ntg_min=("actual_ntg", "min"),
        ntg_med=("actual_ntg", "median"),
        ntg_max=("actual_ntg", "max"),
        max_abs_err=("ntg_err", lambda s: float(np.abs(s).max())),
        crev46_pct_med=("crevasse46_pct", "median"),
        crev46_pct_max=("crevasse46_pct", "max"),
        n_perf_crev46_hit=("perf_crev46_hit", "sum"),
        n_perf_sand_zero=("perf_sand_m", lambda s: int((s == 0).sum())),
        fnw60_med=("fnw_60", "median"),
        lh_med_m=("lh_m", "median"),
        cgeo_med=("c_geo", "median"),
    ).reset_index()
    grp.to_csv(C.TABLES_DIR / "static_models_120_group_summary.csv", index=False)

    # Global facies quantile summary across all 120 models
    fac_sum = df_petro.groupby("facies_group").agg(
        phi_min=("phi_min", "min"), phi_p05_med=("phi_p05", "median"),
        phi_p50_med=("phi_p50", "median"), phi_p95_med=("phi_p95", "median"), phi_max=("phi_max", "max"),
        kh_min=("kh_min", "min"), kh_p05_med=("kh_p05", "median"),
        kh_p50_med=("kh_p50", "median"), kh_p95_med=("kh_p95", "median"), kh_max=("kh_max", "max"),
    ).reset_index()
    fac_sum.to_csv(C.TABLES_DIR / "static_models_120_facies_global_summary.csv", index=False)

    summary = dict(
        timestamp=datetime.datetime.now().isoformat(),
        version=C.VERSION,
        n_total=len(df_qc),
        n_ok=int(len(ok_df)),
        n_fail=int(len(df_qc) - len(ok_df)),
        wall_min=round((time.time() - t0) / 60.0, 2),
        zul=C.FLUMY_ZUL,
        window_idx=[C.WINDOW_IDX0, C.WINDOW_IDX1],
        window_z_center=[C.FLUMY_ZB_COMMON + C.WINDOW_IDX0, C.FLUMY_ZB_COMMON + C.WINDOW_IDX1 - 1],
        seeds=list(C.GEO_SEEDS),
        pair_logs=pair_logs,
    )
    (C.LOGS_DIR / "build_120_models_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== 15-GROUP STATIC MODEL ACCEPTANCE SUMMARY ===", flush=True)
    print(grp.to_string(index=False), flush=True)
    print("\n=== GLOBAL PER-FACIES PETROPHYSICS QUANTILES (ALL OK MODELS) ===", flush=True)
    print(fac_sum.to_string(index=False), flush=True)
    print(f"\nDONE: OK={summary['n_ok']}/{summary['n_total']}, FAIL={summary['n_fail']}, wall={summary['wall_min']} min", flush=True)


if __name__ == "__main__":
    main()
