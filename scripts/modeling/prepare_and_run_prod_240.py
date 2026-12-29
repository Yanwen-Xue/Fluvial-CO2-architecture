# -*- coding: utf-8 -*-
"""Assemble frozen 120-model set (96 x z=6-50m for NTG 0.12-0.40 + 24 x z=1-45m for NTG 0.50),
build all 240 production GEM decks (120 FR + 120 FP) with locked CPR-AMG PRECC 1e-6 & *REPEAT,
verify representative CHECKONLY, and execute all 240 runs at 8 parallel x 16 pinned physical cores
= 128 cores across Processor Groups 1-4 (leaving Group 0 100% free).

Strictly non-destructive:
  - Never modifies or deletes historical models/decks/runs.
  - Never uses shutil.rmtree on existing run directories (skips completed Normal Termination runs;
    raises FileExistsError on incomplete/dirty run directories).
"""
import ctypes as ct
import datetime
import json
import msvcrt
import os
import pathlib
import shutil
import struct
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import win32event as we
import win32process as wp
from ctypes import wintypes as wt
import numpy as np
import pandas as pd

for key in ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "8"
os.environ["OMP_DYNAMIC"] = "FALSE"

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "config"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import prod_config_v1 as C
import build_prod_deck as B

K = ct.WinDLL("kernel32", use_last_error=True)


class GROUP_AFFINITY(ct.Structure):
    _fields_ = [("Mask", ct.c_size_t), ("Group", ct.c_ushort), ("Reserved", ct.c_ushort * 3)]


K.GetThreadGroupAffinity.argtypes = [wt.HANDLE, ct.POINTER(GROUP_AFFINITY)]
K.SetThreadGroupAffinity.argtypes = [wt.HANDLE, ct.POINTER(GROUP_AFFINITY), ct.POINTER(GROUP_AFFINITY)]

FINAL_MODELS_DIR = C.PROD_ROOT / "models_final_120"
CAND_T50_DIR = C.PROD_ROOT / "candidate_t50_z1"
CHK_DIR = C.PROD_ROOT / "checkonly_240"

MAX_WORKERS = 30
CORES_PER_JOB = 8  # 30 x 8 = 240 physical cores on Groups 1-8 (Group 0 100% free)
DECK_BUILD_WORKERS = 16


def assemble_final_120_models():
    FINAL_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    C.TABLES_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    print("=== STEP 1: ASSEMBLING FROZEN 120-MODEL PRODUCTION SET ===", flush=True)
    for tgt in C.TARGET_NTGS:
        tc = int(round(tgt * 100))
        for arch, lbl, isbx in C.ARCHITECTURES:
            for seed in C.GEO_SEEDS:
                fname = f"prod2000m_v1_{arch}_t{tc:02d}_s{seed}.npz"
                src = (CAND_T50_DIR / fname) if tc == 50 else (C.MODELS_DIR / fname)
                if not src.exists():
                    raise FileNotFoundError(f"Missing required static model: {src}")
                dst = FINAL_MODELS_DIR / fname
                if not dst.exists():
                    shutil.copy2(src, dst)
                else:
                    assert B.sha256_file(src) == B.sha256_file(dst), f"Hash mismatch on existing {dst}"
                d = np.load(dst)
                fac = d["fac"]
                ntg = float(np.isin(fac, list(C.SAND_CODES)).mean())
                assert fac.shape == (C.NCORE, C.NCORE, C.CORE_NZ)
                assert abs(ntg - tgt) <= C.NTG_TOL, f"NTG out of tolerance on {dst}: {ntg}"
                z_c = d["z_centers_flumy"]
                rows.append(dict(
                    tag=f"{arch}_t{tc:02d}_s{seed}",
                    arch=arch, label=lbl, isbx=isbx, target_ntg=tgt, seed=seed,
                    actual_ntg=ntg, ntg_err=ntg - tgt,
                    win_z0=float(z_c[0]), win_ztop=float(z_c[-1]),
                    source_path=str(src), final_path=str(dst),
                    sha256=B.sha256_file(dst),
                ))
    assert len(rows) == 120
    df = pd.DataFrame(rows)
    df.to_csv(C.TABLES_DIR / "final_120_models_manifest.csv", index=False)
    print(f"  [OK] 120/120 models verified & locked in {FINAL_MODELS_DIR} (96 at z=6-50m + 24 at z=1-45m)", flush=True)
    return df


def _build_one_deck_worker(args):
    model_path, tag, mode, out_path = args
    out_p = pathlib.Path(out_path)
    if out_p.exists():
        return (out_p.name, "EXISTS", out_p.stat().st_size)
    B.build_prod_deck(model_path, tag, mode, out_p, checkonly=False)
    return (out_p.name, "BUILT", out_p.stat().st_size)


def build_all_240_decks(df_models):
    C.DECKS_DIR.mkdir(parents=True, exist_ok=True)
    CHK_DIR.mkdir(parents=True, exist_ok=True)
    tasks = []
    for _, r in df_models.iterrows():
        for mode in ("fr", "fp"):
            cname = f"{mode}_{r['tag']}"
            tasks.append((r["final_path"], r["tag"], mode, str(C.DECKS_DIR / f"{cname}.dat")))

    print(f"\n=== STEP 2: BUILDING ALL 240 PRODUCTION DECKS ({DECK_BUILD_WORKERS} workers) ===", flush=True)
    t0 = time.time()
    n_built = 0
    n_exist = 0
    with ProcessPoolExecutor(max_workers=DECK_BUILD_WORKERS) as ex:
        futs = [ex.submit(_build_one_deck_worker, t) for t in tasks]
        for fut in as_completed(futs):
            _, st, _ = fut.result()
            if st == "BUILT":
                n_built += 1
            else:
                n_exist += 1
    print(f"  [OK] 240 decks ready: built={n_built}, existing={n_exist} ({time.time()-t0:.1f}s)", flush=True)

    # Verify FR/FP byte-identity on t50 Ribbon and t12 Sheet
    for tag in ("poor_t50_s2101", "good_t12_s2101"):
        t_fr = (C.DECKS_DIR / f"fr_{tag}.dat").read_text(encoding="ascii")
        t_fp = (C.DECKS_DIR / f"fp_{tag}.dat").read_text(encoding="ascii")
        assert t_fr[t_fr.index("*GRID"):t_fr.index("*RUN")] == t_fp[t_fp.index("*GRID"):t_fp.index("*RUN")]
    print("  [VERIFIED] FR/FP *GRID..*NUMERICAL byte-identical on representative t50 and t12 pairs", flush=True)

    # Representative CHECKONLY on t50 FR and t50 FP
    print("\n=== STEP 3: RUNNING GEM CHECKONLY (2 REPRESENTATIVE t50 DECKS) ===", flush=True)
    for rep in ("fr_poor_t50_s2101", "fp_good_t50_s2101"):
        cdir = CHK_DIR / rep
        cdir.mkdir(parents=True, exist_ok=True)
        cdat = cdir / f"chk_{rep}.dat"
        txt = (C.DECKS_DIR / f"{rep}.dat").read_text(encoding="ascii")
        cdat.write_text(txt.replace("*INUNIT *SI\n", "*INUNIT *SI\n*CHECKONLY\n", 1), encoding="ascii")
        t1 = time.time()
        proc = subprocess.run([str(C.GEM_EXE), "-f", cdat.name, "-wd", str(cdir), "-parasol", "8", "-doms"],
                              cwd=str(cdir), capture_output=True, text=True)
        ot = cdat.with_suffix(".out").read_text(encoding="latin-1", errors="ignore")
        has_err = any(("ERROR" in ln and "0 ERROR" not in ln and "NO ERROR" not in ln) for ln in ot.splitlines())
        has_comb = "COMBINATIVE" in ot
        has_rep = "REPEAT" in ot
        print(f"  chk_{rep:<22s} rc={proc.returncode} err={has_err} COMBINATIVE={has_comb} REPEAT={has_rep} ({time.time()-t1:.1f}s)", flush=True)
        assert proc.returncode == 0 and not has_err and has_comb and has_rep


def get_disjoint_slots_groups_1_to_4(n_slots=MAX_WORKERS, cores_per_job=CORES_PER_JOB):
    size = wt.DWORD()
    K.GetLogicalProcessorInformationEx(0, None, ct.byref(size))
    buf = ct.create_string_buffer(size.value)
    assert K.GetLogicalProcessorInformationEx(0, buf, ct.byref(size))
    groups = {}
    off = 0
    while off < size.value:
        _, step = struct.unpack_from("II", buf, off)
        mask, grp = struct.unpack_from("QH", buf, off + 32)
        groups.setdefault(grp, []).append(mask & -mask)
        off += step
    slots = []
    for grp in sorted(g for g in groups if g >= 1):
        cores = sorted(set(groups[grp]))
        for i in range(len(cores) // cores_per_job):
            m = sum(cores[i * cores_per_job:(i + 1) * cores_per_job])
            assert m.bit_count() == cores_per_job
            slots.append((grp, m))
            if len(slots) == n_slots:
                return slots
    raise RuntimeError(f"Found only {len(slots)} disjoint slots in Groups >= 1")


def is_done(cdir, name):
    out_f = cdir / f"{name}.out"
    sr3_f = cdir / f"{name}.sr3"
    if not (out_f.exists() and sr3_f.exists()):
        return False
    txt = out_f.read_text(encoding="latin-1", errors="ignore")
    return ("Normal Termination" in txt) or ("NORMAL TERMINATION" in txt) or ("End of simulation" in txt)


def spawn_pinned(name, slot):
    grp, mask = slot
    cdir = C.RUNS_DIR / name
    if cdir.exists():
        raise FileExistsError(f"Refusing to overwrite existing non-completed run directory: {cdir}")
    cdir.mkdir(parents=True, exist_ok=False)
    dat = cdir / f"{name}.dat"
    shutil.copyfile(C.DECKS_DIR / f"{name}.dat", dat)
    args = [str(C.GEM_EXE), "-f", dat.name, "-wd", str(cdir), "-parasol", str(CORES_PER_JOB), "-doms"]
    si = wp.STARTUPINFO()
    si.dwFlags = 0x100
    with open(os.devnull, "rb") as fin, (cdir / "console.txt").open("wb") as fout:
        for f in (fin, fout):
            os.set_handle_inheritable(msvcrt.get_osfhandle(f.fileno()), True)
        si.hStdInput = msvcrt.get_osfhandle(fin.fileno())
        si.hStdOutput = si.hStdError = msvcrt.get_osfhandle(fout.fileno())
        hp, ht, pid, _ = wp.CreateProcess(
            str(C.GEM_EXE), subprocess.list2cmdline(args), None, None, True,
            0x08000000 | 0x4, None, str(cdir), si
        )
    try:
        ga = GROUP_AFFINITY(Mask=mask, Group=grp)
        prev = GROUP_AFFINITY()
        assert K.SetThreadGroupAffinity(int(ht), ct.byref(ga), ct.byref(prev))
        if prev.Group == grp:
            wp.SetProcessAffinityMask(hp, mask)
        chk = GROUP_AFFINITY()
        assert K.GetThreadGroupAffinity(int(ht), ct.byref(chk))
        assert chk.Group == grp and chk.Mask == mask
        wp.ResumeThread(ht)
    except BaseException:
        wp.TerminateProcess(hp, 1)
        raise
    finally:
        ht.Close()
    print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] START {name:<26s} pid={pid} grp={grp} mask={mask:#x}", flush=True)
    return dict(name=name, hp=hp, pid=pid, cdir=cdir, slot=slot, t0=time.time())


def main():
    df_models = assemble_final_120_models()
    build_all_240_decks(df_models)
    C.RUNS_DIR.mkdir(parents=True, exist_ok=True)

    # Order queue heaviest-first (high NTG FP & FR first, low NTG last) for optimal tail balance
    queue = []
    for tgt in (0.50, 0.40, 0.31, 0.24, 0.12):
        tc = int(round(tgt * 100))
        for mode in ("fp", "fr"):
            for arch, _, _ in C.ARCHITECTURES:
                for seed in C.GEO_SEEDS:
                    queue.append(f"{mode}_{arch}_t{tc:02d}_s{seed}")
    assert len(queue) == 240

    free_slots = get_disjoint_slots_groups_1_to_4(MAX_WORKERS, CORES_PER_JOB)
    print(f"\n=== STEP 4: RUNNING 240 FORMAL CPR-AMG SIMULATIONS ({MAX_WORKERS}x{CORES_PER_JOB} = {MAX_WORKERS*CORES_PER_JOB} PINNED CORES, GROUPS 1-8; GROUP 0 FREE) ===", flush=True)
    print(f"Disjoint slots: {[(g, hex(m)) for g, m in free_slots]}", flush=True)

    active = []
    results = []
    t_all = time.time()
    n_done = 0

    while queue or active:
        while queue and free_slots:
            name = queue.pop(0)
            cdir = C.RUNS_DIR / name
            if is_done(cdir, name):
                n_done += 1
                results.append(dict(name=name, status="SKIP_DONE", rc=0, min=0.0))
                print(f"  [{n_done:3d}/240] SKIP_DONE {name}", flush=True)
                continue
            active.append(spawn_pinned(name, free_slots.pop(0)))

        for job in active[:]:
            if we.WaitForSingleObject(job["hp"], 0) == 0:
                rc = wp.GetExitCodeProcess(job["hp"])
                job["hp"].Close()
                active.remove(job)
                free_slots.append(job["slot"])
                el_min = (time.time() - job["t0"]) / 60.0
                ok = (rc == 0) and is_done(job["cdir"], job["name"])
                st = "OK" if ok else "FAIL"
                n_done += 1
                results.append(dict(name=job["name"], status=st, rc=int(rc), min=round(el_min, 2)))
                print(f"  [{datetime.datetime.now().strftime('%H:%M:%S')}] [{n_done:3d}/240] DONE  {job['name']:<26s} {st:<5s} rc={rc} ({el_min:.1f} min)", flush=True)
                # Periodically flush progress JSON
                if n_done % 8 == 0 or not (queue or active):
                    prog = dict(
                        updated=datetime.datetime.now().isoformat(),
                        done=n_done, total=240,
                        n_ok=sum(1 for r in results if r["status"] in ("OK", "SKIP_DONE")),
                        n_fail=sum(1 for r in results if r["status"] == "FAIL"),
                        wall_min=round((time.time() - t_all) / 60.0, 2),
                        results=results,
                    )
                    (C.TABLES_DIR / "prod_240_run_summary.json").write_text(json.dumps(prog, indent=2), encoding="utf-8")
        if active:
            time.sleep(5)

    wall_min = round((time.time() - t_all) / 60.0, 2)
    n_ok = sum(1 for r in results if r["status"] in ("OK", "SKIP_DONE"))
    n_fail = sum(1 for r in results if r["status"] == "FAIL")
    print(f"\nALL 240 DONE: OK={n_ok}/240, FAIL={n_fail}, wall={wall_min} min ({wall_min/60:.2f} h)", flush=True)


if __name__ == "__main__":
    main()
