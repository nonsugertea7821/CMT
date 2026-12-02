"""h_differentia_place_needs_pairs を確かめる: 種差が動詞の状態にだけ置かれている組は、体系の中にいくつあるか。

仮説（exp.yaml）: v_depend(midpoint_membership, [syntax.identifier, syntax.holds, syntax.extends, syntax.number])。
  読み: 種差の置き場（動詞の状態か、上位の鎖か）を区画との合い方で選ぶ測り（h_differentia_place_by_region）は、
  置き場が二通りある組の数に依る。#1122 では承認/入金の1組しかなく、モデルで測っても偶然と分けられなかった。
  この実験は、体系の写しの上で、そういう組の候補がいくつあるかを数える。

手順:
  main の体系を git archive で展開し、その写しで型検査を組み立てる（tc.build()）。リポジトリの体系は変えない。
  分割の細分は sys_identifier_by_genus_chain（#1122）の partition と同じ（関数をそのまま写した。display・gloss を除いて構造だけで分ける）。
  土台: 写しの T.N をそのまま細分し、衝突の類（2 つ以上の節点が同じ類）を数える。
  外し: 状態の欄（holds・pre・post・new_kind）を自分で持つ節点（登録の前に数えて 63）の一つずつについて、
        T.N を写し、その節点から状態の欄だけを除いて細分する。土台になかった衝突の類を、その節点の「新しい衝突」とする。
  集計:
    n_sites: 新しい衝突を一つ以上生む節点の数（種差がその節点の状態にだけ置かれている場所の数）。
    n_pairs: 新しい衝突の類から作れる、順序のない組の数（すべての節点にわたって、重なりは一度だけ数える）。
    各節点の新しい衝突の類の一覧、土台の衝突の類の数、型検査の誤りの数。
判定（事前に決める）:
  土台で型検査の誤りが 0 でないか、土台に衝突の類があれば、判定しない（not_judged）。
  n_sites ≥ 5 なら支持（片側の符号検定で p ≤ 0.05 に届く最小の数。置き場が二通りある組の候補が、測りが立つほどある）。
  n_sites < 5 なら反証（写しの上で状態を外すやり方では、組が足りない）。

開示（結果を見る前に分かっていること）:
  - 数えるのは「状態を外すと名前でしか分かれなくなる」場所まで。その組に上位の鎖の書き方（#1122 の money_process のような中間の概念）が
    実際に書けるかは確かめない。#1122 では手で一つ書いた。上位の鎖を機械的につくる決まりはまだない。
  - 外した節点が動詞なら、その動詞を to に持つ名詞の組も一緒に衝突する見込み（#1122 で承認/入金と承認する/入金する）。
    n_sites は場所の数、n_pairs は組の数で、二つを分けて記録する。
  - 状態の欄を他の節点から受け継ぐ（継承する）場合は数えない。T.N の節点が自分で持つ欄だけを外す。
  - 仮説の式は「区画の測りが組の数に依る」と言う。この実験はその前段で、組の候補の数を数える。
使い方:
  python exp/experiments/sys_differentia_place_pairs.py
"""
import contextlib
import copy
import importlib
import io
import json
import subprocess
import sys
import tempfile
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/sys_differentia_place_pairs.json"
DROP = ("display", "gloss")
STATE = ("holds", "pre", "post", "new_kind")
MIN_SITES = 5


def partition(N):
    names = sorted(N)
    cls = {q: 0 for q in names}

    def canon(x):
        if isinstance(x, str):
            return f"<{cls[x]}>" if x in N else json.dumps(x, ensure_ascii=False)
        if isinstance(x, dict):
            return "{" + ",".join(f"{json.dumps(k)}:{canon(v)}" for k, v in sorted(x.items())) + "}"
        if isinstance(x, list):
            return "[" + ",".join(sorted(canon(v) for v in x)) + "]"
        return json.dumps(x)

    rounds, n = 0, 1
    while True:
        rounds += 1
        keys = {q: (cls[q], canon({k: v for k, v in N[q].items() if k not in DROP})) for q in names}
        ids = {k: i for i, k in enumerate(sorted(set(keys.values())))}
        cls = {q: ids[keys[q]] for q in names}
        m = len(ids)
        if m == n:
            break
        n = m
    by = {}
    for q in names:
        by.setdefault(cls[q], []).append(q)
    return names, by, rounds


def collisions(N):
    _, by, _ = partition(N)
    return {tuple(sorted(v)) for v in by.values() if len(v) > 1}


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = Path(tempfile.mkdtemp(prefix="dpp_"))
    arc = subprocess.run(["git", "archive", rev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, O, _ = tc.build()
    base_errors = len(tc.errors)
    N = {q: n for q, n in T.N.items() if isinstance(n, dict)}
    base = collisions(N)
    holders = sorted(q for q, n in N.items() if any(k in n for k in STATE))
    sites = {}
    pairs = set()
    for q in holders:
        M = copy.deepcopy(N)
        for k in STATE:
            M[q].pop(k, None)
        new = sorted(c for c in collisions(M) if c not in base)
        if new:
            sites[q] = {"stripped": [k for k in STATE if k in N[q]], "classes": [list(c) for c in new]}
            for c in new:
                pairs.update(combinations(c, 2))
    s = {"n_nodes": len(N), "n_holders": len(holders), "base_errors": base_errors, "n_base_collide": len(base),
         "n_sites": len(sites), "n_pairs": len(pairs)}
    if base_errors or base:
        s["verdict_support"] = None
    else:
        s["verdict_support"] = 1 if len(sites) >= MIN_SITES else 0
    rows = {"summary 要約": s, "sites 場所": sites, "base 土台の衝突": [list(c) for c in sorted(base)],
            "errors 誤り": {"list": [str(e) for e in tc.errors][:50]}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    for q, v in sites.items():
        print(q, v["stripped"], v["classes"])
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
