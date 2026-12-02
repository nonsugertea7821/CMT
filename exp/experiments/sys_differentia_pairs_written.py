"""h_differentia_pairs_by_written_pairs を確かめる: 置き場が二通りある組の数は、体系に書き足す式で増やせるか。

仮説（claims.yaml、825ecfc）: v_depend(syntax.number, [syntax.concept_expression, syntax.holds, syntax.extends])。
  読み: 種差が動詞の状態（holds など）にだけある組の数は、概念の式（extends と状態の欄）を書き足すことで増やせる。
  #1129 では、状態の欄を一つずつ外すと、新しい衝突を生む場所は 入金する の 1 つだけだった（n_sites 1）。

手順:
  main の体系を git archive で展開し、その写しで型検査を組み立てる（tc.build()）。リポジトリの体系は変えない。
  細分と衝突は sys_differentia_place_pairs（#1129）の partition・collisions をそのまま写した。
  状態の欄は holds・pre・post・new_kind。状態を自分で持つ節点を「持ち手」とする（#1129 で 63）。
  (A) 二つ同時に外す（記録だけ。判定に使わない）:
      持ち手の順序のない組ごとに、二つの節点から状態の欄を同時に除いて細分する。
      土台にも、どちらか一つだけを外したときにもなかった衝突の類を、その組の「同時の衝突」とする。
      n_joint_sites: 同時の衝突を一つ以上生む組の数。
  (B) 書き足す（判定に使う）:
      写しの yaml で、持ち手ごとに、その節点を定める行の直前に、双子の節点を一行で書き足す。
      双子の名前は <名前>_tw。中身は持ち手の欄から状態の欄を除いたもの。display があれば <display>（双） にする。
      持ち手の節点を定める行が見つからない（domain と nodes の名前で照らして一つに決まらない）ものは書かず、n_unwritten に数える。
      書き足した写しで型検査を組み立て直し（sys.modules から type_checker を除いて読み直す）、誤りの数を written_errors に記録する。
      書き足した写しの上で、#1129 と同じ一つずつの外し（持ち手は書き足す前と同じ集合）を行い、
      書き足した写しの土台になかった衝突の類を生む持ち手の数を n_sites_written とする。
判定（事前に決める）:
  書き足す前の土台で型検査の誤りが 0 でないか、土台に衝突の類があれば、判定しない（not_judged）。
  written_errors が 0 でなければ反証（この書き方の式は、体系が受け入れない）。
  n_sites_written ≥ 5 なら支持（#1129 と同じ基準。書き足した式で、測りが立つだけの組の候補ができる）。
  n_sites_written < 5 なら反証。

開示（結果を見る前に分かっていること）:
  - 双子は機械的に作る。持ち手と双子は状態の欄だけが違うので、持ち手の状態を外せば二つは衝突する見込みが高い。
    つまり細分の上では、ほぼ作りから組ができる。この実験で本当に確かめるのは、
    (1) 型検査が、状態だけが違う二つの節点を受け入れるか（名前・一意・層の法則）、
    (2) 双子どうしや、ほかの節点との衝突で、組がつぶれないか、の二つ。
  - 双子が意味のある概念か（その表示語の概念が実在するか）は確かめない。意味のある組を書けるかは、この実験の外に残る。
  - 状態の欄が同じでない二つの持ち手の双子どうしが、状態以外の欄で同じなら、書き足した写しの土台で衝突の類になる。
    その数は n_base_collide_written に記録し、判定はその土台に対する新しい衝突で数える。
  - 持ち手の状態を外したとき、双子の名詞（mod の of）は書かないので、#1129 の承認/入金のような名詞の組は増えない。
  - (A) の組の数は 63 から作る 1953。時間がかかるときは、途中で止めずに最後まで走らせる。
使い方:
  python exp/experiments/sys_differentia_pairs_written.py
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

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/sys_differentia_pairs_written.json"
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


def strip(N, qs):
    M = copy.deepcopy(N)
    for q in qs:
        for k in STATE:
            M[q].pop(k, None)
    return M


def build(tree):
    sys.modules.pop("type_checker", None)
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, O, _ = tc.build()
    return tc, T


def single_sites(N, holders, base):
    sites = {}
    for q in holders:
        new = sorted(c for c in collisions(strip(N, [q])) if c not in base)
        if new:
            sites[q] = [list(c) for c in new]
    return sites


def write_twins(tree, N, holders):
    files = {}
    for p in sorted(tree.rglob("*.yaml")):
        try:
            y = yaml.safe_load(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(y, dict) and isinstance(y.get("domain"), str) and isinstance(y.get("nodes"), dict):
            files.setdefault(y["domain"], []).append((p, y["nodes"]))
    written, unwritten = [], []
    for q in holders:
        dom, _, name = q.rpartition(".")
        hits = [p for p, nodes in files.get(dom, []) if name in nodes]
        if len(hits) != 1:
            unwritten.append(q)
            continue
        p = hits[0]
        lines = p.read_text(encoding="utf-8").split("\n")
        at = [i for i, l in enumerate(lines) if l.startswith(f"  {name}:")]
        if len(at) != 1:
            unwritten.append(q)
            continue
        src = yaml.safe_load(p.read_text(encoding="utf-8"))["nodes"][name]
        tw = {k: v for k, v in src.items() if k not in STATE}
        if isinstance(tw.get("display"), str):
            tw["display"] = tw["display"] + "（双）"
        lines.insert(at[0], f"  {name}_tw: " + json.dumps(tw, ensure_ascii=False))
        p.write_text("\n".join(lines), encoding="utf-8")
        written.append(q)
    return written, unwritten


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = Path(tempfile.mkdtemp(prefix="dpw_"))
    arc = subprocess.run(["git", "archive", rev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    tc, T = build(tree)
    base_errors = len(tc.errors)
    N = {q: n for q, n in T.N.items() if isinstance(n, dict)}
    base = collisions(N)
    holders = sorted(q for q, n in N.items() if any(k in n for k in STATE))

    singles = {q: {c for c in collisions(strip(N, [q])) if c not in base} for q in holders}
    joint = {}
    for a, b in combinations(holders, 2):
        new = sorted(c for c in collisions(strip(N, [a, b])) if c not in base and c not in singles[a] and c not in singles[b])
        if new:
            joint[f"{a} + {b}"] = [list(c) for c in new]

    written, unwritten = write_twins(tree, N, holders)
    tc2, T2 = build(tree)
    written_errors = len(tc2.errors)
    N2 = {q: n for q, n in T2.N.items() if isinstance(n, dict)}
    base2 = collisions(N2)
    sites2 = single_sites(N2, [q for q in holders if q in N2], base2)

    s = {"n_nodes": len(N), "n_holders": len(holders), "base_errors": base_errors, "n_base_collide": len(base),
         "n_single_sites": sum(1 for v in singles.values() if v), "n_joint_sites": len(joint),
         "n_written": len(written), "n_unwritten": len(unwritten), "written_errors": written_errors,
         "n_nodes_written": len(N2), "n_base_collide_written": len(base2), "n_sites_written": len(sites2)}
    if base_errors or base:
        s["verdict_support"] = None
    elif written_errors:
        s["verdict_support"] = 0
    else:
        s["verdict_support"] = 1 if len(sites2) >= MIN_SITES else 0
    rows = {"summary 要約": s, "joint 同時の衝突": joint, "sites_written 書き足した後の場所": sites2,
            "base_written 書き足した後の土台の衝突": [list(c) for c in sorted(base2)],
            "unwritten 書けなかった": unwritten,
            "errors 誤り": {"base": [str(e) for e in tc.errors][:50], "written": [str(e) for e in tc2.errors][:50]}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
