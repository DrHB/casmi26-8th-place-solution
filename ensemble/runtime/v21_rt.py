"""CASMI 2026 `fm-2026-12-10-v21-hybrid` Fail-Closed Kaggle Runtime Entrypoint (`v21_rt.py`)."""
import hashlib
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")

WORKING = Path("/kaggle/working")
VRAM_LIMIT_GB = 11.5


def sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def verify_manifest(root_dir: Path, man_name: str, pin: str) -> dict:
    man_path = Path(root_dir) / man_name
    assert man_path.is_file(), f"missing {man_path}"
    got = sha(man_path)
    assert got == pin, f"{man_name} sha mismatch: {got} != {pin}"
    man = json.loads(man_path.read_text())
    root_res = Path(root_dir).resolve()
    for item in man["files"]:
        p = (root_res / item["path"]).resolve()
        assert p.is_relative_to(root_res) and p.is_file() and (not (root_res / item["path"]).is_symlink()), item["path"]
        assert p.stat().st_size == item["bytes"], item["path"]
        if item["path"].startswith("code/") or item["bytes"] <= 20_000_000:
            assert sha(p) == item["sha256"], item["path"]
    return man


def stage_code(
    roots_and_mans: list[tuple[str, Path, dict, bool]],
    dst_base: Path,
    rec: dict,
) -> list[Path]:
    dsts = []
    staged = {}
    for tag, root_d, man_d, keep_sc in roots_and_mans:
        d = Path(dst_base) / f"{tag}_py"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=False)
        staged[tag] = {}
        for item in man_d["files"]:
            if not item["path"].startswith("code/"):
                continue
            name = Path(item["path"]).name
            if (not keep_sc) and name == "sitecustomize.py":
                continue
            if tag == "v10" and name in ("v10_rt.py", "v10_round.py"):
                continue
            shutil.copyfile(Path(root_d) / item["path"], d / name)
            staged[tag][name] = sha(d / name)
            assert staged[tag][name] == item["sha256"], (tag, name)
        dsts.append(d)

    cur_pp = [os.environ["PYTHONPATH"]] if os.environ.get("PYTHONPATH") else []
    os.environ["PYTHONPATH"] = os.pathsep.join([str(d) for d in dsts] + cur_pp)
    rec["staged_code_counts"] = {k: len(v) for k, v in staged.items()}
    return dsts


def _assert_v21_applied(work_dir: Path, stage2_dir: Path, vram_limit_gb: float = VRAM_LIMIT_GB, tag: str = "full") -> dict:
    kr_p = work_dir / "kaggle_report.json"
    jc_p = work_dir / "jointfast_completed.json"
    sub_w = work_dir / "submission.csv"
    sub_s2 = stage2_dir / "submission.csv"
    sb_p = stage2_dir / "stepb_report.json"
    vr_p = stage2_dir / "v21_report.json"
    for p in (kr_p, jc_p, sub_w, sub_s2, sb_p, vr_p):
        assert p.is_file(), f"[{tag}] Missing {p}!"
    kr = json.loads(kr_p.read_text())
    jc = json.loads(jc_p.read_text())
    assert kr.get("used") == "stage2", f"[{tag}] kaggle_report used={kr.get('used')!r} != 'stage2'"
    assert jc.get("status") == "passed_visible_input_runtime_qualification", f"[{tag}] jc status={jc.get('status')!r}"
    sha_w, sha_s2 = sha(sub_w), sha(sub_s2)
    assert sha_w == sha_s2, f"[{tag}] submission.csv SHA mismatch ({sha_w[:12]} != {sha_s2[:12]})!"
    sb = json.loads(sb_p.read_text())
    vr = json.loads(vr_p.read_text())
    assert sb.get("status") == "applied", f"[{tag}] stepb status={sb.get('status')!r}"
    assert vr.get("status") == "applied", f"[{tag}] v21 status={vr.get('status')!r}"
    assert int(vr.get("stage_skips", 999)) == 0, f"[{tag}] v21 stage_skips={vr.get('stage_skips')}!"
    if int(vr.get("nonlib_queries", 0)) > 0:
        assert vr.get("formula_v12", {}).get("status") == "applied"
        assert vr.get("tier0_v21", {}).get("status") == "applied"
        t1a_r = vr.get("tier1a_fast24_v21", {})
        assert t1a_r.get("status") == "applied" and t1a_r.get("stage_b_qmap") is False and t1a_r.get("stage_b_rescue_use_b") is False, t1a_r
        assert vr.get("dreams_graphalign_v5", {}).get("status") == "applied"
        assert vr.get("dreams_msalign_v2", {}).get("status") == "applied"
        assert vr.get("dreams_isofrnet_v3", {}).get("status") == "applied"
        assert vr.get("subformduel_v35", {}).get("status") == "applied"
        assert vr.get("specset_v75_v80", {}).get("status") == "applied"
        assert vr.get("joint_tier_v21", {}).get("status") == "applied"
        st21 = vr.get("settf_v21", {})
        assert st21.get("status") == "applied" and st21.get("missing_experts") == [], st21
    pk_res = float(vr.get("gpu_peak_reserved_gb", 0.0))
    assert pk_res < float(vram_limit_gb), f"[{tag}] VRAM reserved {pk_res:.3f} GB >= {vram_limit_gb:.1f} GB!"
    return vr


def _run_12q_save_qualification(work_dir: Path, rec: dict) -> None:
    comp_dir = Path("/kaggle/input/enveda-CASMI26-molecule-id-mass-spectra")
    tp_hits = list(comp_dir.rglob("test.parquet")) if comp_dir.is_dir() else []
    if not tp_hits:
        tp_hits = list(Path("/kaggle/input").rglob("test.parquet"))
    assert tp_hits, "Cannot find test.parquet for 12-query T4 save-run qualification!"
    src_tp = tp_hits[0]
    tmp_root = Path(tempfile.mkdtemp(prefix="v21_probe12_"))
    try:
        in_dir = tmp_root / "input"; in_dir.mkdir(parents=True)
        out_dir = tmp_root / "out"; out_dir.mkdir(parents=True)
        cmd = [
            sys.executable, "-c",
            "import json, sys; from pathlib import Path; import v21_round; "
            "r = v21_round.run_save_probe12(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])); "
            "Path(sys.argv[4]).write_text(json.dumps(r, indent=2) + '\\n'); "
            "assert r.get('ok') is True, r; "
            "print('V21_T4_PROBE12_PASS ' + json.dumps(r), flush=True)",
            str(src_tp), str(in_dir), str(out_dir), str(work_dir / "v21_t4_probe12.json"),
        ]
        subprocess.run(cmd, check=True)
        rec["t4_probe12"] = json.loads((work_dir / "v21_t4_probe12.json").read_text())
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


def main(
    boot_path,
    boost_root, boost_pin,
    frontier_root, frontier_pin,
    v10_root, v10_pin,
    probe_v11a_root, probe_v11a_pin,
    v101_root, v101_pin,
    probe_v11b_root, probe_v11b_pin,
    probe_v12_root, probe_v12_pin,
    c3_v13_root, c3_v13_pin,
    c3_v14_root, c3_v14_pin,
    w11_root, w11_pin,
    v21_root, v21_pin,
) -> None:
    t0 = time.time()
    rec: dict = {"version": "fm-2026-12-10-v21-hybrid", "status": "starting"}
    try:
        b_man = verify_manifest(Path(boost_root), "boost_manifest.json", boost_pin)
        f_man = verify_manifest(Path(frontier_root), "frontier_manifest.json", frontier_pin)
        v10_man = verify_manifest(Path(v10_root), "v10_manifest.json", v10_pin)
        p11a_man = verify_manifest(Path(probe_v11a_root), "probe_v11a_manifest.json", probe_v11a_pin)
        v101_man = verify_manifest(Path(v101_root), "v101_manifest.json", v101_pin)
        p11b_man = verify_manifest(Path(probe_v11b_root), "probe_v11b_manifest.json", probe_v11b_pin)
        p12_man = verify_manifest(Path(probe_v12_root), "probe_v12_manifest.json", probe_v12_pin)
        c13_man = verify_manifest(Path(c3_v13_root), "c3_v13_manifest.json", c3_v13_pin)
        c14_man = verify_manifest(Path(c3_v14_root), "c3_v14_manifest.json", c3_v14_pin)
        verify_manifest(Path(w11_root), "w11_manifest.json", w11_pin)
        v21_man = verify_manifest(Path(v21_root), "v21_manifest.json", v21_pin)

        stage_specs = [
            ("v21", Path(v21_root), v21_man, True),
            ("c3_v14", Path(c3_v14_root), c14_man, False),
            ("c3_v13", Path(c3_v13_root), c13_man, False),
            ("probe_v12", Path(probe_v12_root), p12_man, False),
            ("probe_v11b", Path(probe_v11b_root), p11b_man, False),
            ("v101", Path(v101_root), v101_man, False),
            ("probe_v11a", Path(probe_v11a_root), p11a_man, False),
            ("v10", Path(v10_root), v10_man, False),
            ("frontier", Path(frontier_root), f_man, False),
            ("boost", Path(boost_root), b_man, False),
        ]
        dsts = stage_code(stage_specs, WORKING / "v21_staged_py", rec)

        os.environ["CASMI_BOOST_ROOT"] = str(Path(boost_root).resolve())
        os.environ["CASMI_FRONTIER_ROOT"] = str(Path(frontier_root).resolve())
        os.environ["CASMI_V10_ROOT"] = str(Path(v10_root).resolve())
        os.environ["CASMI_PROBE_ROOT"] = str(Path(probe_v11a_root).resolve())
        os.environ["CASMI_V101_ROOT"] = str(Path(v101_root).resolve())
        os.environ["CASMI_PROBE_V11B_ROOT"] = str(Path(probe_v11b_root).resolve())
        os.environ["CASMI_PROBE_V12_ROOT"] = str(Path(probe_v12_root).resolve())
        os.environ["CASMI_C3_V13_ROOT"] = str(Path(c3_v13_root).resolve())
        os.environ["CASMI_C3_V14_ROOT"] = str(Path(c3_v14_root).resolve())
        os.environ["CASMI_W11_ROOT"] = str(Path(w11_root).resolve())
        os.environ["CASMI_V21_ROOT"] = str(Path(v21_root).resolve())

        sys.path[:0] = [str(d) for d in dsts]
        g = runpy.run_path(str(boot_path), run_name="v21_bootstrap")
        g["main"]()
        rec["status"] = "bootstrap_done"

        gate_p = WORKING / "stepb_gate.json"
        gate_mode = json.loads(gate_p.read_text()).get("mode") if gate_p.is_file() else None
        rec["gate_mode"] = gate_mode
        is_rerun = bool(os.environ.get("KAGGLE_IS_COMPETITION_RERUN"))

        if is_rerun or gate_mode == "full":
            vr = _assert_v21_applied(WORKING, WORKING / "stage2", VRAM_LIMIT_GB, tag="full")
            rec["v21_full_ok"] = True
            rec["gpu_peak_reserved_gb"] = vr.get("gpu_peak_reserved_gb")
            rec["stage_skips"] = vr.get("stage_skips")
        elif gate_mode == "cache" and not is_rerun:
            st_cmd = [
                sys.executable, "-c",
                "import json; import v21_round; r = v21_round.v21_t4_selftest(); "
                "assert r.get('imports_ok') is True, r; print('V21_T4_SELFTEST ' + json.dumps(r), flush=True)",
            ]
            subprocess.run(st_cmd, check=True)
            _run_12q_save_qualification(WORKING, rec)
    except BaseException as e:
        rec.update(status="bootstrap_error", error=f"{type(e).__name__}: {e}", traceback=traceback.format_exc()[-3000:])
        raise
    finally:
        for name in ("stage2/v21_report.json", "stage2/stepb_report.json", "stepb_gate.json"):
            p = WORKING / name
            if p.is_file():
                try:
                    rec[name] = {k: v for k, v in json.loads(p.read_text()).items() if k != "traceback"}
                except Exception:
                    pass
        rec["seconds"] = round(time.time() - t0, 1)
        (WORKING / "v21_receipt.json").write_text(json.dumps(rec, indent=1, default=str) + "\n")
        print("V21 RECEIPT " + json.dumps({k: v for k, v in rec.items() if k != "traceback"}, default=str), flush=True)


if __name__ == "__main__":
    assert len(sys.argv) == 24, f"Expected 23 args, got {len(sys.argv) - 1}"
    main(*sys.argv[1:])
