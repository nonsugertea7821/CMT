"""h_region_place_by_state_fields を確かめる: 揺れない組の鎖・状態は、二つの動詞の状態の欄の違いで決まるか。

仮説（exp.yaml、#1163、issue #1164）: v_depend(syntax.identifier, [midpoint_membership, syntax.holds, syntax.pre, syntax.post])。

手順（モデルは走らせない。記録済みの結果と、#1148 の版の体系を読むだけ）:
  組: #1162 と同じ C（#1159 の 6 列すべてで多い方の読みの割合が 0.8 以上で、6 列の読みがすべて同じ 35 組）。
    目的変数 y = 読み（鎖 = 1、状態 = 0）。
  体系: #1148 の結果ファイルの rev を git archive で写し、型検査の build で節点を読む（#1162 と同じ）。
  量（組ごとに値が変わるもの、二つ）:
    K（種の食い違い）: 一方が静的（holds を持ち pre・post を持たない）で、他方が動的（pre か post を持つ）なら 1、同じ種なら 0。
    J（述語の重なり）: 二つの動詞の holds・pre・post に現れる原子式の述語（is の値と neg の有無の対）の集合の Jaccard 係数。
  ばらつきの前提（結果を見る前に決める）:
    K は、C の中で 0 と 1 がそれぞれ 5 組以上あるときだけ判定に使う。
    J は、C の中央値で分けたとき、少ない側が 5 組以上あるときだけ判定に使う（同点は中央値以下に入れる）。
  統計: 量ごとに、y を分ける AUC（同点 0.5）と d = |AUC - 0.5|、並べ替えの p（10000 回、seed 0、両側）。
  記録: |C|、鎖と状態の数、K の 0/1 の数、J の分け方の両側の数、量ごとの AUC・d・p、判定に使えた量の数、組ごとの (K, J, y)。
判定（事前に決める。二つの量を試すので、有意の閾を 0.025 に下げる）:
  判定に使える量が一つもなければ mixed（#1162 のように量が動かないとき）。
  使える量のどれかで d ≥ 0.2 かつ p ≤ 0.025 なら支持。
  使える量のすべてで d < 0.1 か p > 0.2 なら反証。
  そのほかは mixed。

開示（結果を見る前に分かっていること）:
  - #1159・#1162 で、C は 35 組（鎖 17・状態 18）、34 組が ontology.occurrent の下、1 組が syntax.v_refer の下（鎖）と分かっている。
  - #1148 の版の体系で、ontology.occurrent の下の 57 節点の状態の欄の持ち方を、y を見ずに数えた:
    holds だけ 33、pre・post・new_kind 16、pre・post 5、holds・new_kind 2、なし 1。C の 35 組それぞれの K と J は、まだ見ていない。
  - 組は #1138 の「二つ同時に外すと衝突する」組なので、状態の欄の違いで区別される組に偏っている。K がほとんど 0 になる見込みもある（そのときは J だけで判定する）。
  - 閾 0.2・0.1・0.025・0.2 と 5 組は手で置いた（0.2・0.1・0.2 と 5 組は #1162 と同じ）。
使い方:
  python exp/experiments/geo_region_place_by_state_fields.py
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
OUT = RES / "geo_region_place_by_state_fields.json"
ACROSS = RES / "geo_region_place_across_readouts.json"
GENUS = RES / "geo_region_place_by_genus.json"
STABLE = 0.8
MIN_SIDE = 5
STRONG = 0.2
WEAK = 0.1
ALPHA = 0.025
LOOSE = 0.2
PERMS = 10000
FIELDS = ("holds", "pre", "post")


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


def perm_p(x, y, d):
    rng = random.Random(0)
    yy = list(y)
    ge = 0
    for _ in range(PERMS):
        rng.shuffle(yy)
        if abs(auc(x, yy) - 0.5) >= d - 1e-12:
            ge += 1
    return ge / PERMS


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


def dynamic(n):
    return 1 if ("pre" in n or "post" in n) else 0


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    across = json.loads(ACROSS.read_text(encoding="utf-8"))["rows"]["pairs 組"]
    grev = json.loads(GENUS.read_text(encoding="utf-8"))["rev"]
    tree = Path(tempfile.mkdtemp(prefix="rsf_"))
    arc = subprocess.run(["git", "archive", grev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, _, _ = tc.build()
    N = T.N
    cols = list(next(iter(across.values())).keys())
    Tset = [k for k in sorted(across) if all(across[k][c][1] >= STABLE for c in cols)]
    C = [k for k in Tset if len({across[k][c][0] for c in cols}) == 1]
    y = [across[k][cols[0]][0] for k in C]
    K, J = [], []
    for k in C:
        a, b = k.split(" + ")
        K.append(1 if dynamic(N[a]) != dynamic(N[b]) else 0)
        sa, sb = atoms(N[a]), atoms(N[b])
        J.append(len(sa & sb) / len(sa | sb) if (sa | sb) else 1.0)
    s = {"n_C": len(C), "n_chain": sum(y), "n_state": len(y) - sum(y),
         "K_n1": sum(K), "K_n0": len(K) - sum(K)}
    med = sorted(J)[len(J) // 2] if J else None
    lo = sum(1 for v in J if v <= med) if J else 0
    s["J_median"] = med
    s["J_n_low"] = lo
    s["J_n_high"] = len(J) - lo
    usable = {"K": min(s["K_n1"], s["K_n0"]) >= MIN_SIDE, "J": min(lo, len(J) - lo) >= MIN_SIDE}
    res = {}
    for name, x in (("K", K), ("J", J)):
        a = auc(x, y)
        d = abs(a - 0.5) if a is not None else None
        p = perm_p(x, y, d) if a is not None else None
        res[name] = (a, d, p)
        s[f"{name}_auc"] = a
        s[f"{name}_dev"] = d
        s[f"{name}_perm_p"] = p
        s[f"{name}_usable"] = int(usable[name])
    use = [n for n in ("K", "J") if usable[n] and res[n][0] is not None]
    s["n_usable"] = len(use)
    if not use:
        verdict = "mixed"
    elif any(res[n][1] >= STRONG and res[n][2] <= ALPHA for n in use):
        verdict = "support"
    elif all(res[n][1] < WEAK or res[n][2] > LOOSE for n in use):
        verdict = "refute"
    else:
        verdict = "mixed"
    s["verdict_support"] = {"support": 1, "refute": 0}.get(verdict)
    rows = {"summary 要約": s, "verdict 判定": verdict,
            "pairs 組": {k: {"K": kk, "J": jj, "chain": yy} for k, kk, jj, yy in zip(C, K, J, y)}}
    OUT.write_text(json.dumps({"rev": rev, "genus_rev": grev, "rows": rows}, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
