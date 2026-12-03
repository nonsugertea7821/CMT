"""h_region_place_by_partial_overlap を確かめる: 状態の欄の述語が一部だけ重なる組は、区画の読みで状態に置かれるか。

仮説（exp.yaml、#1166）: v_depend(syntax.identifier, [midpoint_membership, syntax.expression_part, syntax.number])。
  #1165 の事後の表で、揺れない 35 組（C）のうち、述語が一部だけ重なる 7 組がすべて状態だった。その形を C の外で確かめる。

手順（モデルは走らせない。記録済みの結果と、#1148 の版の体系を読むだけ）:
  読み: #1159 の geo_region_place_across_readouts.json の組ごとの行（6 列 = 3 読み方 × 2 モデル、各列に [多い方の読み, 割合]）。
  組の集まり D: C に入らない組のうち、重心（genus）と近傍（neighbors）の 4 列（× M1・M2）で、
    割合がすべて 0.8 以上、かつ 4 列の多い方の読みがすべて同じ組。y = その読み（鎖 = 1、状態 = 0）。
    一語の読みの列は使わない（#1159 で、重心と近傍は 0.887 合い、一語は他と合いにくかった）。
  量: J = 二つの動詞の holds・pre・post に現れる原子式の述語（is の値と neg の有無の対）の集合の Jaccard 係数（#1165 と同じ作り）。
    P = 0 < J < 1 の組（一部だけ重なる）。
  統計: D の中で、P の状態の割合 sP と、P でない組の状態の割合 sQ、差 g = sP - sQ。
    偶然の基準: D の中で y を並べ替え（10000 回、seed 0）、差が実際以上になる割合を p とする（片側。向きは事前に決めてある）。
  記録: |D|、|P ∩ D|、sP、sQ、g、p、D の鎖の割合、組ごとの (J, y)。参考: C の外の全組で P の数。
判定（事前に決める）:
  |P ∩ D| < 5 なら mixed（確かめる組が足りない）。
  sP ≥ 0.8 かつ g ≥ 0.2 かつ p ≤ 0.05 なら支持。
  sP < 0.6、または g < 0.1 なら反証。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - 仮説の形は、C の結果を見てから作った（事後の形）。C は D から除いてある。
  - #1159 で、揺れない 53 組（T）の鎖の割合は、重心で 0.434、近傍で 0.340。重心と近傍の読みは状態に寄る。
    そのため D の状態の割合は高めになりうる。sP だけでなく、sQ との差 g も判定に入れたのはそのため。
  - |D| と |P ∩ D|、D の中の J の分布は、まだ見ていない。
  - 閾 0.8・0.6・0.2・0.1・0.05 と 5 組は手で置いた。
使い方:
  python exp/experiments/geo_region_place_by_partial_overlap.py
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
OUT = RES / "geo_region_place_by_partial_overlap.json"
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
USE = ("genus_M1", "genus_M2", "neighbors_M1", "neighbors_M2")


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
    tree = Path(tempfile.mkdtemp(prefix="rpx_"))
    arc = subprocess.run(["git", "archive", grev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, _, _ = tc.build()
    N = T.N
    cols = list(next(iter(across.values())).keys())
    assert all(c in cols for c in USE), cols
    C = {k for k in across if all(across[k][c][1] >= STABLE for c in cols) and len({across[k][c][0] for c in cols}) == 1}
    J = {}
    for k in across:
        a, b = k.split(" + ")
        sa, sb = atoms(N[a]), atoms(N[b])
        J[k] = len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0
    outside = sorted(k for k in across if k not in C)
    D = [k for k in outside if all(across[k][c][1] >= STABLE for c in USE) and len({across[k][c][0] for c in USE}) == 1]
    y = [across[k][USE[0]][0] for k in D]
    inP = [0 < J[k] < 1 for k in D]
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
    s = {"n_C": len(C), "n_outside": len(outside), "n_P_outside": sum(1 for k in outside if 0 < J[k] < 1),
         "n_D": len(D), "n_P_D": nP, "chain_D": (sum(y) / len(y)) if y else None,
         "state_P": sp, "state_Q": sq, "gap": g, "perm_p": p}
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
            "pairs 組": {k: {"J": J[k], "chain": yy} for k, yy in zip(D, y)}}
    OUT.write_text(json.dumps({"rev": rev, "genus_rev": grev, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
