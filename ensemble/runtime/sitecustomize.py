"""CASMI 2026 `fm-2026-12-10-v21-hybrid` Clean Fail-Closed `sitecustomize.py`."""
import importlib.abc
import importlib.machinery
import importlib.util
import os
import sys

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("NUMBA_NUM_THREADS", "1")
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")


class _StepBLoader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, mod):
        self.inner.exec_module(mod)
        orig_admit = mod.admit
        orig_rescore = mod.rescore_topk
        orig_run = mod.run

        def admit(m, L, root, c):
            import boost_round
            return boost_round.admit_hook(orig_admit, m, L, root, c)

        def rescore_topk(m2, root, c, L, out, clock, T):
            m2 = orig_rescore(m2, root, c, L, out, clock, T)
            import v21_round
            return v21_round.rescore_hook(m2, root, c, L, out, clock, T)

        def run_v21(m, L):
            n_mols = len(L.get("ids", []))
            if n_mols > 10:
                K_mod = L.get("K")
                if K_mod is not None and not getattr(K_mod, "V21_FINALIZE_HOOK", False):
                    orig_fin = K_mod.finalize
                    w_fin = max(1, min(int(L.get("W", 4)), 4))
                    out_dir_ref = L.get("out")

                    def finalize_v21(best, fill, roster, metric=False):
                        if not metric or len(roster) <= 10:
                            return orig_fin(best, fill, roster, metric=metric)
                        import json as _json_fin
                        from pathlib import Path as _Path_fin
                        from rdkit import Chem, RDLogger
                        import v10_edge_rt as E10

                        RDLogger.DisableLog("rdApp.*")
                        v21_tcache = getattr(K_mod, "_V13_TAUT14_CACHE", None)
                        if v21_tcache is None:
                            v21_tcache = {}
                            K_mod._V13_TAUT14_CACHE = v21_tcache
                        if out_dir_ref is not None:
                            cache_p = _Path_fin(out_dir_ref) / "v21_exact_taut14_cache.json"
                            if cache_p.is_file():
                                try:
                                    disk_c = _json_fin.loads(cache_p.read_text())
                                    if isinstance(disk_c, dict):
                                        for _k, _v in disk_c.items():
                                            if isinstance(_v, (list, tuple)) and len(_v) == 2 and _v[1]:
                                                _tup = (str(_v[0]), str(_v[1]))
                                                v21_tcache.setdefault(_k, _tup)
                                                E10._TAUT_EXACT_CACHE.setdefault(_k, _tup)
                                except Exception:
                                    pass
                        for _k, _v in v21_tcache.items():
                            E10._TAUT_EXACT_CACHE.setdefault(_k, _v)
                        K_lim = int(getattr(K_mod, "K", 25))
                        to_batch, canon_cache = [], {}
                        for mid in roster:
                            ml = list(best.get(mid, []))
                            for s in ml[:K_lim]:
                                if s not in canon_cache:
                                    canon_cache[s] = K_mod.canon_key(s, Chem)
                                cs = canon_cache[s][0]
                                if cs is not None:
                                    to_batch.append(cs)
                            if len(ml) < K_lim:
                                for s in list(fill.get(mid, []))[:30]:
                                    if s not in canon_cache:
                                        canon_cache[s] = K_mod.canon_key(s, Chem)
                                    cs = canon_cache[s][0]
                                    if cs is not None:
                                        to_batch.append(cs)
                        to_batch.extend(["CCO", "CC(=O)O", "c1ccccc1"])
                        tmap = E10.canon_taut14_batch(to_batch, workers=w_fin, exact_default=True)
                        for _k, _v in tmap.items():
                            if _v and _v[1]:
                                v21_tcache[_k] = _v

                        overflow = []
                        for mid in roster:
                            ml = list(best.get(mid, []))
                            seen0 = set()
                            for s in ml[:K_lim]:
                                cs = canon_cache.get(s, (None, None))[0]
                                if cs is not None:
                                    tk0 = tmap.get(cs, ("", ""))[1]
                                    if tk0:
                                        seen0.add(tk0)
                            if len(seen0) < K_lim:
                                for s in ml[K_lim : K_lim + 24] + list(fill.get(mid, []))[:30]:
                                    if s not in canon_cache:
                                        canon_cache[s] = K_mod.canon_key(s, Chem)
                                    cs = canon_cache[s][0]
                                    if cs is not None and cs not in tmap:
                                        overflow.append(cs)
                        if overflow:
                            ov_m = E10.canon_taut14_batch(overflow, workers=w_fin, exact_default=True)
                            tmap.update(ov_m)
                            for _k, _v in ov_m.items():
                                if _v and _v[1]:
                                    v21_tcache[_k] = _v

                        rows_out = []
                        st = {"filled_rows": 0, "fallback_only_rows": 0, "dropped_dup_ik14": 0, "dropped_unparsable": 0}
                        for mid in roster:
                            out_l, seen, main_l = [], set(), list(best.get(mid, []))
                            for src_i, lst in ((0, main_l), (1, fill.get(mid, [])), (2, ["CCO", "CC(=O)O", "c1ccccc1"])):
                                if len(out_l) >= K_lim:
                                    break
                                if src_i == 1 and out_l:
                                    st["filled_rows"] += 1
                                for s in lst:
                                    if s not in canon_cache:
                                        canon_cache[s] = K_mod.canon_key(s, Chem)
                                    cs, _ = canon_cache[s]
                                    if cs is None:
                                        st["dropped_unparsable"] += int(src_i == 0)
                                        continue
                                    if cs not in tmap:
                                        tmap[cs] = E10.canon_taut14_batch([cs], workers=1, exact_default=True).get(cs, ("", ""))
                                    tk = tmap[cs][1]
                                    if not tk:
                                        st["metric_key_failures"] = st.get("metric_key_failures", 0) + 1
                                        continue
                                    if tk in seen:
                                        st["dropped_dup_ik14"] += int(src_i == 0)
                                        continue
                                    seen.add(tk)
                                    out_l.append(cs)
                                    if len(out_l) >= K_lim:
                                        break
                            st["fallback_only_rows"] += int(not main_l)
                            rows_out.append((mid, ";".join(out_l)))
                        return rows_out, st

                    K_mod.finalize = finalize_v21
                    K_mod.V21_FINALIZE_HOOK = True

            m_out, rec = orig_run(m, L)
            if n_mols > 10 and isinstance(rec, dict):
                status = str(rec.get("status", ""))
                allow_budget_skip = bool(os.environ.get("CASMI_V21_ALLOW_BUDGET_SKIP") == "1")
                if status != "applied" and not (status == "skipped" and allow_budget_skip):
                    sys.stderr.write(
                        f"\n[V21_FAIL_CLOSED] stepb_hook.run status={status!r} reason={rec.get('reason')!r}\n"
                        f"{rec.get('traceback', '')}\n"
                    )
                    sys.stderr.flush()
                    raise SystemExit(2)
            return m_out, rec

        mod.admit = admit
        mod.rescore_topk = rescore_topk
        mod.run = run_v21
        mod.BOOST_HOOK = True
        mod.FRONTIER_HOOK = True
        mod.V21_HOOK = True


class _GenRRLoader(importlib.abc.Loader):
    def __init__(self, inner):
        self.inner = inner

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, mod):
        self.inner.exec_module(mod)
        orig_decode = mod.decode
        _GLOBAL_TAUT_K: dict[str, str] = {}

        class TautV21:
            def __init__(self, workers):
                self.w = max(1, min(int(workers), 4))
                self.C = {}
                self.K = _GLOBAL_TAUT_K
                self.n = 0

            def keys(self, smiles):
                import numpy as np
                import v10_edge_rt as E10
                smis = [str(s) if s is not None else "" for s in smiles]
                need = list(dict.fromkeys(s for s in smis if s and s not in _GLOBAL_TAUT_K))
                if need:
                    tmap = E10.canon_taut14_batch(need, workers=self.w, exact_default=(len(need) <= 256))
                    for s, (_, t14) in tmap.items():
                        _GLOBAL_TAUT_K[s] = t14 or ""
                    self.n += len(need)
                return np.array([_GLOBAL_TAUT_K.get(s, "") for s in smis], object)

        mod.Taut = TautV21

        def decode(model, tok, unk, SPw, rows, qm, xfp, top3, beams_fn, dev, amp, workers, budget=1024, qbs=32, log=print):
            import a2_rt
            from pathlib import Path

            if hasattr(a2_rt, "discover_fms_ckpts") and not getattr(a2_rt, "_V21_DISCOVER_PATCHED", False):
                _orig_disc = a2_rt.discover_fms_ckpts

                def _discover_v21(broot):
                    ck = dict(_orig_disc(broot))
                    v10_r = os.environ.get("CASMI_V10_ROOT", "")
                    if v10_r:
                        fdir = Path(v10_r) / "formulams"
                        for k_nm, fn in (("a2s45", "fms_a2s45.pt"), ("cs35", "fms_cs35.pt")):
                            p_ck = fdir / fn
                            if k_nm not in ck and p_ck.is_file():
                                ck[k_nm] = p_ck
                    return ck

                a2_rt.discover_fms_ckpts = _discover_v21
                a2_rt._V21_DISCOVER_PATCHED = True

            if top3 is not None and len(rows) > 10:
                try:
                    a2_rt._STASH["top3"] = top3.copy() if hasattr(top3, "copy") else top3
                except Exception:
                    pass
            return a2_rt.decode_hook(
                orig_decode, model, tok, unk, SPw, rows, qm, xfp, top3, beams_fn, dev, amp, workers,
                budget=budget, qbs=qbs, log=log,
            )

        mod.decode = decode
        mod.BOOST_A2_HOOK = True
        mod.V21_A2_HOOK = True


_FM_SHIM_FILES = {
    "fm.formulams": "fm_formulams.py",
    "fm.peak_ann": "fm_peak_ann.py",
}


class _V21Finder(importlib.abc.MetaPathFinder):
    _ACTIVE = False

    def find_spec(self, fullname, path, target=None):
        if self._ACTIVE:
            return None
        if fullname in _FM_SHIM_FILES:
            self._ACTIVE = True
            try:
                spec = importlib.machinery.PathFinder.find_spec(fullname, path)
            finally:
                self._ACTIVE = False
            if spec is not None:
                return spec
            fname = _FM_SHIM_FILES[fullname]
            here = os.path.dirname(os.path.abspath(__file__))
            pp = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
            seen_d = set()
            for d in [here] + pp + list(sys.path):
                da = os.path.abspath(d or ".")
                if da in seen_d:
                    continue
                seen_d.add(da)
                fp = os.path.join(da, fname)
                if os.path.isfile(fp):
                    return importlib.util.spec_from_file_location(fullname, fp)
            return None
        if fullname not in ("stepb_hook", "fm.genrr"):
            return None
        self._ACTIVE = True
        try:
            sp = importlib.machinery.PathFinder.find_spec(fullname, path)
            if sp is not None and sp.loader is not None:
                sp.loader = _StepBLoader(sp.loader) if fullname == "stepb_hook" else _GenRRLoader(sp.loader)
            return sp
        finally:
            self._ACTIVE = False


if not any(isinstance(f, _V21Finder) for f in sys.meta_path):
    sys.meta_path.insert(0, _V21Finder())


def _chain():
    here = os.path.dirname(os.path.abspath(__file__))
    skip_dirs = {
        "boost_py", "frontier_py", "v10_py", "v101_py",
        "probe_v11b_py", "probe_v12_py", "c3_v13_py", "c3_v14_py",
        "v15_py", "v16_py", "v17_py", "v18_py", "v19_py", "v20_py",
    }
    for p in sys.path:
        d = os.path.abspath(p or ".")
        f = os.path.join(d, "sitecustomize.py")
        if d != here and os.path.basename(d) not in skip_dirs and os.path.isfile(f):
            spec = importlib.util.spec_from_file_location("_sitecustomize_next", f)
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            return f
    return None


_NEXT = _chain()
