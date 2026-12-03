"""h_region_place_same_predicates を確かめる: 状態の欄の述語の集合が同じ組は、区画の読みで鎖に置かれるか。

仮説（exp.yaml、#1169、issue #1171）: v_depend(syntax.identifier, [midpoint_membership, syntax.expression_part])。
  #1168 の D（重心と近傍の 4 列で揺れない組）で、述語の集合が同じ組（J = 1）は 5/5 が鎖だった。事後に見た形なので、まだ使っていない組で確かめる。

手順（モデルは走らせない。記録済みの結果と、#1148 の版の体系を読むだけ）:
  読み: #1159 の geo_region_place_across_readouts.json の組ごとの行のうち、重心と近傍の 4 列（genus_M1・genus_M2・neighbors_M1・neighbors_M2）。
  組の集まり R: 411 組のうち、C（#1159 の揺れない 35 組）にも D（#1168 の 93 組）にも入らない組。これまでの判定で y を見ていない組。
  量: J は #1168 と同じ（holds・pre・post の述語の集合の Jaccard）。S = J が 1 の組（集合が同じ。両方が空の組も 1 に入れる、#1165 と同じ）。
  y: 組ごとに、4 列の多い方の読み（鎖 = 1、状態 = 0）の平均（0〜1。R の組は列の間で揺れるので、割合で持つ）。
  統計: R の中で、S の y の平均 cS、S でない組の y の平均 cQ、差 g = cS - cQ、並べ替えの p（10000 回、seed 0、片側。向きは事前に決めてある）。
  記録: |R|、|S ∩ R|、cS、cQ、g、p、列ごとの S と S でない組の鎖の割合、参考に一語の 2 列での同じ量（判定に使わない）、組ごとの (J, y)。
判定（事前に決める）:
  |S ∩ R| < 5 なら mixed。
  cS ≥ 0.6 かつ g ≥ 0.2 かつ p ≤ 0.05 なら支持。
  cS < 0.4、または g < 0.1 なら反証。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - y を見ずに数えた J の分け方: C は J=0 が 21・一部 8・J=1 が 6、D は 38・50・5、R は 159・100・24（|R| = 283、|S ∩ R| = 24）。
    #1165 の要約で C の一部重なりを 7 組と書いたが、いま同じ作りで数えると 8 組だった。どちらが正しいかは、この PR で結果ファイルと照らして書く。
  - #1159 の T で、重心と近傍の読みは状態に寄る（鎖の割合 0.434・0.340）。cS ≥ 0.6 は、この寄りに逆らう閾として置いた。
  - R の組は、4 列の読みが揺れる組（D に入らなかった組）なので、y は 0 と 1 の間に散りやすい。
  - 閾 0.6・0.4・0.2・0.1・0.05 と 5 組は手で置いた。
使い方:
  python exp/experiments/geo_region_place_same_predicates.py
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
OUT = RES / "geo_region_place_same_predicates.json"
ACROSS = RES / "geo_region_place_across_readouts.json"
GENUS = RES / "geo_region_place_by_genus.json"
STABLE = 0.8
MIN_S = 5
HIGH = 0.6
LOW = 0.4
GAP = 0.2
WEAK = 0.1
ALPHA = 0.05
PERMS = 10000
FIELDS = ("holds", "pre", "post")
USE = ("genus_M1", "genus_M2", "neighbors_M1", "neighbors_M2")
REF = ("word_M1", "word_M2")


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


def gap(inS, y):
    s = [t for t, m in zip(y, inS) if m]
    q = [t for t, m in zip(y, inS) if not m]
    if not s or not q:
        return None, None, None
    cs, cq = sum(s) / len(s), sum(q) / len(q)
    return cs, cq, cs - cq


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    across = json.loads(ACROSS.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    grev = json.loads(GENUS.read_text(encoding="utf-8"))["rev"]
    tree = Path(tempfile.mkdtemp(prefix="rsp_"))
    arc = subprocess.run(["git", "archive", grev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, _, _ = tc.build()
    N = T.N
    cols = list(next(iter(across.values())).keys())
    assert all(c in cols for c in USE + REF), cols
    C = {k for k in across if all(across[k][c][1] >= STABLE for c in cols) and len({across[k][c][0] for c in cols}) == 1}
    D = {k for k in across if k not in C and all(across[k][c][1] >= STABLE for c in USE)
         and len({across[k][c][0] for c in USE}) == 1}
    J = {}
    for k in across:
        a, b = k.split(" + ")
        sa, sb = atoms(N[a]), atoms(N[b])
        J[k] = len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0
    R = sorted(k for k in across if k not in C and k not in D)
    inS = [J[k] == 1.0 for k in R]
    y = [sum(across[k][c][0] for c in USE) / len(USE) for k in R]
    cs, cq, g = gap(inS, y)
    p = None
    if g is not None:
        rng = random.Random(0)
        yy = list(y)
        ge = 0
        for _ in range(PERMS):
            rng.shuffle(yy)
            if gap(inS, yy)[2] >= g - 1e-12:
                ge += 1
        p = ge / PERMS
    nS = sum(inS)
    s = {"n_C": len(C), "n_D": len(D), "n_R": len(R), "n_S_R": nS,
         "n_partial_C": sum(1 for k in C if 0 < J[k] < 1),
         "chain_S": cs, "chain_Q": cq, "gap": g, "perm_p": p}
    for c in USE + REF:
        yc = [across[k][c][0] for k in R]
        a, b, d = gap(inS, yc)
        s[f"{c}_chain_S"] = a
        s[f"{c}_chain_Q"] = b
        s[f"{c}_gap"] = d
    if nS < MIN_S or g is None:
        verdict = "mixed"
    elif cs >= HIGH and g >= GAP and p <= ALPHA:
        verdict = "support"
    elif cs < LOW or g < WEAK:
        verdict = "refute"
    else:
        verdict = "mixed"
    s["verdict_support"] = {"support": 1, "refute": 0}.get(verdict)
    rows = {"summary 要約": s, "verdict 判定": verdict,
            "pairs 組": {k: {"J": J[k], "chain": yy} for k, yy in zip(R, y)}}
    OUT.write_text(json.dumps({"rev": rev, "genus_rev": grev, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
