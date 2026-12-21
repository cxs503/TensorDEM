#!/usr/bin/env python3
"""Four-gate machine check for the dem-granular-gas-sound-speed manuscript.

Gates (all must pass; verdict written to data/manuscript_gate.json):
  G1 anti-fabrication hard gate
     G1a every EV row re-derived from its declared source (100% hit rate)
     G1b every manifest entry: display present in manuscript, raw == EV value,
         display is a correctly rounded rendering of raw
     G1c every numeric token in the manuscript is in the manifest or in the
         declared structural allowlist (a number without provenance = FAIL)
  G2 evidence-first gate
     evidence_pack.md/json consistent; every ledger EV cited in the manuscript;
     every cited EV id exists in the ledger
  G3 figure iron rule
     figures exist, referenced bidirectionally, comparison-curve figures present,
     figure generator hash matches the ledger
  G4 disclosure iron rule
     the T2 worst-case honest FAIL (32.331% published / 16.691% correct 2-D),
     the formula-mismatch disclosure and the explicit <3% answer are present

Exit code 0 = all gates PASS, 2 = at least one gate FAIL.
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
REPO = HERE.parents[1]

T1 = "t1_multiseed.json"
T1A = "t1_audit.json"
T2 = "t2_phi_sweep.json"

# ---------------------------------------------------------------------------
# structural allowlist: numeric tokens that are not data-derived.
# Each entry: token -> reason.  Kept deliberately small and explicit.
STRUCTURAL = {
    "2": "dimension label '2-D'",
    "3": "dimension label '3-D' / '3 seeds' / '<3%' threshold",
    "4": "figure index / 'four gates'",
    "6": "section cross-reference (§6)",
    "8": "figure index / section count",
    "95": "95% confidence-interval level",
    "2.5": "bootstrap percentile (2.5-97.5)",
    "97.5": "bootstrap percentile (2.5-97.5)",
    "100": "100% hit-rate criterion",
    "1e-12": "audit.py recompute tolerance (cited in §3)",
    "33754": "current manuscript mission id (task assignment m33754)",
    "98": "W98 wave label (task assignment)",
}

NUM_RE = re.compile(r"[-+]?\d+\.?\d*(?:[eE][-+]?\d+)?")
EV_RE = re.compile(r"EV-\d{3}")
HEX_RE = re.compile(r"[0-9a-fA-F]{40,}")
FIG_RE = re.compile(r"figures/[A-Za-z0-9_./-]+\.png")


def rel(a: float, b: float) -> float:
    if a == 0 and b == 0:
        return 0.0
    return abs(a - b) / max(abs(a), abs(b))


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def split_path(path: str):
    parts, depth, cur = [], 0, []
    for ch in path:
        if ch == "[":
            depth += 1
            cur.append(ch)
        elif ch == "]":
            depth -= 1
            cur.append(ch)
        elif ch == "." and depth == 0:
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def resolve(doc, path: str):
    cur = doc
    for part in split_path(path):
        if not part:
            continue
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\[(.+)\])?$", part)
        if not m:
            raise ValueError(f"bad path part {part!r}")
        name, spec = m.group(1), m.group(2)
        if spec is None:
            cur = cur[name]
            continue
        if spec.isdigit():
            cur = cur[name][int(spec)]
            continue
        conds = [c.split("=", 1) for c in spec.split(",")]
        items = cur[name]
        if isinstance(items, dict):
            items = [items[k] for k in sorted(items, key=lambda x: int(x))]
        found = []
        for it in items:
            ok = True
            for k, v in conds:
                iv = it[k]
                if isinstance(iv, (int, float)) and not isinstance(iv, bool):
                    ok = ok and abs(float(iv) - float(v)) <= 1e-15 * max(1.0, abs(float(v)))
                else:
                    ok = ok and str(iv) == v
            if ok:
                found.append(it)
        if len(found) != 1:
            raise ValueError(f"lookup {name}[{spec}] matched {len(found)} items")
        cur = found[0]
    return cur


# ---------------------------------------------------------------------------
# derived closed forms (declared in the ledger; recomputed here independently)
def henderson_2d_z(phi: float) -> float:
    return (1.0 + phi * phi / 8.0) / (1.0 - phi) ** 2


def henderson_2d_cs_ratio(phi: float, delta: float = 1e-6) -> float:
    dz = (henderson_2d_z(phi + delta) - henderson_2d_z(phi - delta)) / (2.0 * delta)
    z = henderson_2d_z(phi)
    term = 1.0 + phi * dz / z
    return term ** 0.5 if term > 0 else 0.0


def derived_value(formula: str, note: str, docs: dict):
    t2 = docs[T2]
    if formula == "henderson_2d_z(phi)":
        phi = float(re.search(r"phi=([\d.eE+-]+)", note).group(1))
        return henderson_2d_z(phi)
    if formula == "t2_z_err_2d(phi)":
        phi = float(re.search(r"phi=([\d.eE+-]+)", note).group(1))
        stats = [t2["stats"][str(i)] for i in range(len(t2["stats"]))]
        zm = next(s["Z_mean"] for s in stats if abs(s["phi"] - phi) < 1e-15)
        z2d = henderson_2d_z(phi)
        return abs(zm - z2d) / z2d
    if formula == "henderson_2d_cs_ratio(phi)":
        phi = float(re.search(r"phi=([\d.eE+-]+)", note).group(1))
        return henderson_2d_cs_ratio(phi)
    if formula == "t2_theta_min":
        return min(r["theta"] for r in t2["results"])
    if formula == "t2_theta_max":
        return max(r["theta"] for r in t2["results"])
    if formula == "ledger_count":
        return len(json.loads((DATA / "evidence_pack.json").read_text()))
    raise ValueError(f"unknown derived formula {formula!r}")


def main() -> int:
    docs = {
        T1: json.loads((DATA / T1).read_text()),
        T1A: json.loads((DATA / T1A).read_text()),
        T2: json.loads((DATA / T2).read_text()),
    }
    evs = json.loads((DATA / "evidence_pack.json").read_text())
    manifest = json.loads((DATA / "manuscript_manifest.json").read_text())
    ms = (HERE / "manuscript.md").read_text()
    pack_md = (HERE / "evidence_pack.md").read_text()
    ev_by_id = {e["id"]: e for e in evs}

    report = {"gates": {}, "verdict": "FAIL"}

    # ------------------------------------------------------------------ G1a
    hits, g1a_fail = 0, []
    for e in evs:
        src = e["source"]
        try:
            if src.startswith("json:"):
                file, path = src[len("json:"):].split("#", 1)
                got = resolve(docs[file], path)
                if isinstance(e["value"], str):
                    ok = got == e["value"]
                else:
                    ok = rel(float(got), float(e["value"])) <= 1e-12
            elif src.startswith("string:"):
                file, path = src[len("string:"):].split("#", 1)
                ok = resolve(docs[file], path) == e["value"]
            elif src.startswith("filetext:"):
                relpath = src[len("filetext:"):]
                f = HERE / relpath if (HERE / relpath).exists() else REPO / relpath
                ok = e["value"] in f.read_text()
            elif src.startswith("filehash:"):
                relpath = src[len("filehash:"):]
                f = HERE / relpath if (HERE / relpath).exists() else REPO / relpath
                ok = sha256(f) == e["value"]
            elif src.startswith("derived:"):
                formula = src[len("derived:"):]
                ok = rel(derived_value(formula, e.get("note", ""), docs), float(e["value"])) <= 1e-9
            else:
                ok = False
            if ok:
                hits += 1
            else:
                g1a_fail.append(e["id"])
        except Exception as exc:  # noqa: BLE001
            g1a_fail.append(f"{e['id']} ({exc})")
    g1a = hits == len(evs)
    report["gates"]["G1a_ev_source_100pct"] = {
        "pass": g1a, "hits": hits, "total": len(evs),
        "hit_rate": (hits / len(evs)) if evs else 0.0, "failures": g1a_fail,
    }

    # ------------------------------------------------------------------ G1b
    g1b_fail = []
    for i, m in enumerate(manifest):
        if m.get("kind") == "string":
            if m["display"] not in ms:
                g1b_fail.append(f"manifest[{i}] string display missing in manuscript")
            continue
        e = ev_by_id.get(m["ev_id"])
        if e is None:
            g1b_fail.append(f"manifest[{i}] unknown ev_id {m['ev_id']}")
            continue
        if m["display"] not in ms:
            g1b_fail.append(f"manifest[{i}] display {m['display']!r} missing in manuscript")
        if rel(float(m["raw"]), float(e["value"])) > 1e-12:
            g1b_fail.append(f"manifest[{i}] raw != EV value")
        pct = m.get("pct")
        if pct is None:
            if rel(float(m["display"]), float(m["raw"])) > 1e-10:
                g1b_fail.append(f"manifest[{i}] display not a rounded rendering of raw")
        else:
            if abs(float(m["display"]) - 100.0 * float(m["raw"])) > 0.5 * 10.0 ** (-pct) + 1e-15:
                g1b_fail.append(f"manifest[{i}] pct display not a rounded rendering of 100*raw")
    report["gates"]["G1b_manifest_traceable"] = {
        "pass": not g1b_fail, "entries": len(manifest), "failures": g1b_fail[:20],
    }

    # ------------------------------------------------------------------ G1c
    masked = ms
    for m in manifest:
        if m.get("kind") == "string":
            masked = masked.replace(m["display"], " ")
    masked = HEX_RE.sub(" ", masked)
    masked = EV_RE.sub(" ", masked)
    masked = masked.replace("SHA-256", " ")
    masked = re.sub(r"(?m)^\s*\d+\.\s", " ", masked)
    masked = re.sub(r"(?m)^##\s*\d+\.\s", " ", masked)
    displays = {m["display"] for m in manifest if m.get("kind") != "string"}
    raws = [float(m["raw"]) for m in manifest if m.get("kind") != "string"]
    g1c_fail = []
    for tok in NUM_RE.findall(masked):
        if tok in displays:
            continue
        if tok in STRUCTURAL:
            continue
        tv = float(tok)
        if any(rel(tv, r) <= 1e-9 for r in raws):
            continue
        g1c_fail.append(tok)
    report["gates"]["G1c_no_unprovenanced_number"] = {
        "pass": not g1c_fail, "unprovenanced_tokens": sorted(set(g1c_fail)),
    }

    # ------------------------------------------------------------------ G2
    ledger_ids = set(ev_by_id)
    cited = set(EV_RE.findall(ms))
    pack_rows = len(re.findall(r"^\| EV-\d{3} \|", pack_md, flags=re.M))
    g2 = {
        "pack_md_rows": pack_rows,
        "pack_json_rows": len(evs),
        "ledger_rows_match": pack_rows == len(evs),
        "uncited_ledger_evs": sorted(ledger_ids - cited),
        "cited_unknown_evs": sorted(cited - ledger_ids),
    }
    g2["pass"] = g2["ledger_rows_match"] and not g2["uncited_ledger_evs"] and not g2["cited_unknown_evs"]
    report["gates"]["G2_evidence_first"] = g2

    # ------------------------------------------------------------------ G3
    figs = sorted(p.name for p in (HERE / "figures").glob("*.png"))
    refs = set(FIG_RE.findall(ms))
    ref_names = {Path(r).name for r in refs}
    g3 = {
        "figures": figs,
        "referenced": sorted(ref_names),
        "missing_referenced": sorted(ref_names - set(figs)),
        "unreferenced": sorted(set(figs) - ref_names),
        "comparison_curve_figs_present": {"fig2_seed_statistics.png", "fig4_t2_phi_sweep.png"} <= set(figs),
        "generator_hash_ok": any(
            e["claim"] == "SHA-256 of make_figures.py" and e["value"] == sha256(HERE / "make_figures.py")
            for e in evs
        ),
    }
    g3["pass"] = (
        len(figs) >= 4
        and not g3["missing_referenced"]
        and not g3["unreferenced"]
        and g3["comparison_curve_figs_present"]
        and g3["generator_hash_ok"]
    )
    report["gates"]["G3_figure_iron_rule"] = g3

    # ------------------------------------------------------------------ G4
    g4 = {
        "worst_case_32pct_disclosed": "32.331" in ms,
        "correct_2d_16pct_disclosed": "16.691" in ms,
        "formula_mismatch_disclosed": "Carnahan-Starling" in ms,
        "honest_fail_wording": "honest FAIL" in ms,
        "explicit_lt3pct_answer": "<3%" in ms,
    }
    g4["pass"] = all(g4.values())
    report["gates"]["G4_disclosure_iron_rule"] = g4

    all_pass = all(g["pass"] for g in report["gates"].values())
    report["verdict"] = "PASS" if all_pass else "FAIL"
    (DATA / "manuscript_gate.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    for name, g in report["gates"].items():
        print(f"{name}: {'PASS' if g['pass'] else 'FAIL'}")
    print(f"VERDICT: {report['verdict']}")
    return 0 if all_pass else 2


if __name__ == "__main__":
    sys.exit(main())
