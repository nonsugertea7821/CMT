"""h_region_place_by_genus_size を確かめる: 区画の読みが鎖か状態かは、組の上位の大きさで決まるか。

仮説（exp.yaml、#1160）: v_depend(syntax.identifier, [midpoint_membership, syntax.extends, syntax.number])。

手順（モデルは走らせない。記録済みの結果と、記録した版の体系を読むだけ）:
  組: #1159 の geo_region_place_across_readouts.json の組ごとの行から、
    C = 6 列（一語・重心・近傍 × M1・M2）すべてで多い方の読みの割合が 0.8 以上で、6 列の読みがすべて同じ組（|C| = 35）。
    目的変数 y = その組の読み（鎖 = 1、状態 = 0）。
  量: 組 (a, b) の上位 G = a の extends（a と b は同じ extends を持つ組だけが対象）。
    大きさ = #1148 の geo_region_place_by_genus.json に記録した「上位の大きさ」の G の値（G を extends に持つ語彙の節点の数、a と b を含む）。
    G は、#1148 の結果ファイルの rev の体系を git archive で写し、型検査の build で節点を読んで決める（#1148 と同じ読み方）。
  統計: 大きさで y を分ける AUC（Mann-Whitney、同点は 0.5）。偏り d = |AUC - 0.5|。
    偶然の基準: C の中で y を並べ替え（10000 回、seed 0）、d が実際以上になる割合を p とする（向きを決めない両側）。
  記録: |C|、鎖と状態の数、C の中の上位の種類の数、AUC、d、p、組ごとの (G, 大きさ, y)。
    参考（判定に使わない）: T（6 列すべてで揺れない 53 組）で、列ごとの読みに対する AUC。
判定（事前に決める）:
  鎖と状態がそれぞれ 5 組以上あり、d ≥ 0.2（AUC ≥ 0.7 か ≤ 0.3）かつ p ≤ 0.05 なら支持。
  d < 0.1、または p > 0.2 なら反証。
  そのほかは mixed。鎖か状態が 5 組未満なら mixed（分けられない）。

開示（結果を見る前に分かっていること）:
  - #1159 で、C は 35 組、鎖の割合は 0.486（鎖 17・状態 18）と分かっている。
  - 組ごとの上位と大きさは、まだ見ていない。#1148 の記録では、上位は 200 種、最大は ontology.quality の 110、extends のない節点が 36。
  - 同じ上位の組は同じ大きさになり、組は独立でない。上位の種類が少ないと、実際に分けているのは上位そのものでありうる。種類の数を記録する。
  - 重心の読みは成員の多いまとまりに引かれうると #1148 で開示した。大きさと読みの関係は、その読み方の作りから来る部分を含みうる。
  - 閾 0.2・0.1・0.05・0.2 と 5 組は手で置いた。
使い方:
  python exp/experiments/geo_region_place_by_genus_size.py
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
OUT = RES / "geo_region_place_by_genus_size.json"
ACROSS = RES / "geo_region_place_across_readouts.json"
GENUS = RES / "geo_region_place_by_genus.json"
STABLE = 0.8
MIN_CLASS = 5
STRONG = 0.2
WEAK = 0.1
ALPHA = 0.05
LOOSE = 0.2
PERMS = 10000


def auc(x, y):
    pos = [v for v, t in zip(x, y) if t == 1]
    neg = [v for v, t in zip(x, y) if t == 0]
    if not pos or not neg:
        return None
    s = 0.0
    for u in pos:
        for v in neg:
            s += 1.0 if u > v else 0.5 if u == v else 0.0
    return s / (len(pos) * len(neg))


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    across = json.loads(ACROSS.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    gres = json.loads(GENUS.read_text(encoding="utf-8"))
    sizes = gres["rows"]["genus sizes 上位の大きさ"]
    tree = Path(tempfile.mkdtemp(prefix="rgz_"))
    arc = subprocess.run(["git", "archive", gres["rev"]], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, _, _ = tc.build()
    N = {q: n for q, n in T.N.items() if isinstance(n, dict) and isinstance(n.get("display"), str)}
    cols = list(next(iter(across.values())).keys())
    gof, size = {}, {}
    for k in across:
        a, b = k.split(" + ")
        g = str(N[a].get("extends"))
        assert g == str(N[b].get("extends")), k
        gof[k] = g
        size[k] = sizes[g]
    Tset = [k for k in sorted(across) if all(across[k][c][1] >= STABLE for c in cols)]
    C = [k for k in Tset if len({across[k][c][0] for c in cols}) == 1]
    x = [size[k] for k in C]
    y = [across[k][cols[0]][0] for k in C]
    a = auc(x, y)
    d = abs(a - 0.5) if a is not None else None
    p = None
    if a is not None:
        rng = random.Random(0)
        ge = 0
        yy = list(y)
        for _ in range(PERMS):
            rng.shuffle(yy)
            if abs(auc(x, yy) - 0.5) >= d - 1e-12:
                ge += 1
        p = ge / PERMS
    n_chain = sum(y)
    n_state = len(y) - n_chain
    s = {"n_C": len(C), "n_chain": n_chain, "n_state": n_state, "n_genus_C": len({gof[k] for k in C}),
         "auc": a, "dev": d, "perm_p": p, "n_T": len(Tset)}
    for c in cols:
        s[f"auc_T_{c}"] = auc([size[k] for k in Tset], [across[k][c][0] for k in Tset])
    if min(n_chain, n_state) < MIN_CLASS or a is None:
        verdict = "mixed"
    elif d < WEAK or p > LOOSE:
        verdict = "refute"
    elif d >= STRONG and p <= ALPHA:
        verdict = "support"
    else:
        verdict = "mixed"
    s["verdict_support"] = {"support": 1, "refute": 0}.get(verdict)
    rows = {"summary 要約": s, "verdict 判定": verdict,
            "pairs 組": {k: {"genus": gof[k], "size": size[k], "chain": across[k][cols[0]][0]} for k in C}}
    OUT.write_text(json.dumps({"rev": rev, "genus_rev": gres["rev"], "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
