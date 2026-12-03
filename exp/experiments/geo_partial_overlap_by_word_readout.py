"""h_partial_overlap_by_word_readout を確かめる: 述語が一部だけ重なる組を状態に置く規則は、一語の読みとも合うか。

仮説（exp.yaml、#1169）: v_depend(syntax.identifier, [midpoint_membership, syntax.expression_part, syntax.number, syntax.concept_expression])。
  #1168 で、重心と近傍の読みでは、述語が一部だけ重なる組（P）の 49/50 が状態だった。
  その組は一語の読みを外して選んだので、一語の読み（最も近い一語、#1145）で同じ規則が合うかを確かめる。

手順（モデルは走らせない。記録済みの結果と、#1148 の版の体系を読むだけ。#1168 のスクリプトを写し、読みの列だけを替える）:
  読み: #1159 の geo_region_place_across_readouts.json の組ごとの行のうち、一語の読みの 2 列（word_M1・word_M2）。
  組の集まり W: C（#1159 の揺れない 35 組。#1165 の事後の形の出どころ）に入らない組のうち、
    2 列の割合がどちらも 0.8 以上、かつ 2 列の多い方の読みが同じ組。y = その読み（鎖 = 1、状態 = 0）。
  量: J と P は #1168 と同じ（holds・pre・post の述語の集合の Jaccard、P = 0 < J < 1）。
  統計: W の中で、P の状態の割合 sP、P でない組の状態の割合 sQ、差 g = sP - sQ、並べ替えの p（10000 回、seed 0、片側）。
  記録: |W|、|P ∩ W|、sP、sQ、g、p、W の鎖の割合、W と #1168 の D の重なりの数、組ごとの (J, y)。
判定（事前に決める。#1168 と同じ閾）:
  |P ∩ W| < 5 なら mixed。
  sP ≥ 0.8 かつ g ≥ 0.2 かつ p ≤ 0.05 なら支持。
  sP < 0.6、または g < 0.1 なら反証。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - 一語の読みは鎖に寄る（#1145 の V_all で鎖 0.73 前後、#1159 の T で 0.660）。sP ≥ 0.8 は、この読みには厳しい閾になる。
    寄りを引いた差 g も判定に入れているが、sP の閾は #1168 と同じに置いた（規則が読み方に依らないかを問うため）。
  - W の組の多くは #1168 の D と重なりうる。D では一語の読みを見ていない。重なりの数を記録する。
  - |W|、|P ∩ W|、W の中の y は、まだ見ていない。
使い方:
  python exp/experiments/geo_partial_overlap_by_word_readout.py
"""
import contextlib
import importlib
import io
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "exp/experiments/results"
OUT = RES / "geo_partial_overlap_by_word_readout.json"
ACROSS = RES / "geo_region_place_across_readouts.json"
GENUS = RES / "geo_region_place_by_genus.json"
STABLE = 0.8
MIN_P = 5
HIGH = 0.8
LOW = 0.6
GAP = 0.2
WEAK = 0.1
ALPHA = 0.05
PERMS = 10000
FIELDS = ("holds", "pre", "post")
USE = ("word_M1", "word_M2")
OTHER = ("genus_M1", "genus_M2", "neighbors_M1", "neighbors_M2")


def atoms(n):
    out = set()

    def walk(e):
        if isinstance(e, dict):
            if "is" in e:
                out.add((str(e["is"]), bool(e.get("neg"))))
            for v in e.values():
                walk(v)
        elif isinstance(e, list):
            for v in e:
                walk(v)
    for f in FIELDS:
        walk(n.get(f))
    return out


def gap(inP, y):
    p = [1 - t for t, m in zip(y, inP) if m]
    q = [1 - t for t, m in zip(y, inP) if not m]
    if not p or not q:
        return None, None, None
    sp, sq = sum(p) / len(p), sum(q) / len(q)
    return sp, sq, sp - sq


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    across = json.loads(ACROSS.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    grev = json.loads(GENUS.read_text(encoding="utf-8"))["rev"]
    tree = Path(tempfile.mkdtemp(prefix="pow_"))
    arc = subprocess.run(["git", "archive", grev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, _, _ = tc.build()
    N = T.N
    cols = list(next(iter(across.values())).keys())
    assert all(c in cols for c in USE + OTHER), cols
    C = {k for k in across if all(across[k][c][1] >= STABLE for c in cols) and len({across[k][c][0] for c in cols}) == 1}
    J = {}
    for k in across:
        a, b = k.split(" + ")
        sa, sb = atoms(N[a]), atoms(N[b])
        J[k] = len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0
    outside = sorted(k for k in across if k not in C)
    D = {k for k in outside if all(across[k][c][1] >= STABLE for c in OTHER) and len({across[k][c][0] for c in OTHER}) == 1}
    W = [k for k in outside if all(across[k][c][1] >= STABLE for c in USE) and len({across[k][c][0] for c in USE}) == 1]
    y = [across[k][USE[0]][0] for k in W]
    inP = [0 < J[k] < 1 for k in W]
    sp, sq, g = gap(inP, y)
    p = None
    if g is not None:
        rng = random.Random(0)
        yy = list(y)
        ge = 0
        for _ in range(PERMS):
            rng.shuffle(yy)
            if gap(inP, yy)[2] >= g - 1e-12:
                ge += 1
        p = ge / PERMS
    nP = sum(inP)
    s = {"n_C": len(C), "n_outside": len(outside), "n_W": len(W), "n_P_W": nP, "n_W_in_D": sum(1 for k in W if k in D),
         "chain_W": (sum(y) / len(y)) if y else None, "state_P": sp, "state_Q": sq, "gap": g, "perm_p": p}
    if nP < MIN_P or g is None:
        verdict = "mixed"
    elif sp >= HIGH and g >= GAP and p <= ALPHA:
        verdict = "support"
    elif sp < LOW or g < WEAK:
        verdict = "refute"
    else:
        verdict = "mixed"
    s["verdict_support"] = {"support": 1, "refute": 0}.get(verdict)
    rows = {"summary 要約": s, "verdict 判定": verdict,
            "pairs 組": {k: {"J": J[k], "chain": yy, "in_D": int(k in D)} for k, yy in zip(W, y)}}
    OUT.write_text(json.dumps({"rev": rev, "genus_rev": grev, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
