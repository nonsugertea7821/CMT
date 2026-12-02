"""h_law_given_by_formula（#1076）: 名で検査器に書かれた law_given の 5 法則は、名の選びによらず式で結べるか。

仮説（exp.yaml）:
  h_law_given_by_formula: lang.v_not_depend(syntax.law_given, lang.name_choice)

前の測り（sys_check_free_of_dictionary、#1073）:
  名を意味のない名に替えると誤りが 10 出た。すべて、検査器（type_checker.py）の LAWS_RUN が名で持つ
  5 法則（unique_names・step・frame・halt・no_confusion）から、「当てはめる検査がない」と
  「検査が当てはめているが law_given の個体として書かれていない」の対で出た。

問い: この 5 法則を、名でなく式で結べるか。二つに分ける。
  (a) 数で結ぶ: 検査器の名の照合を、式の照合（runtime.run に掛かる law_given の数が、実行の検査が当てはめる法則の数と同じ）に
      替えれば、名を替えても誤りが出ないか。
  (b) 一つずつ結ぶ: 5 法則が、式だけで互いに見分けられるか（どの法則がどの実行の検査に当たるかを、式から決められるか）。

木（今の main の写しにだけ手を入れる。sys_error_kind_is_law_now の copy_now と probe を使う。モデルは走らせない）:
  base: 手を入れない。誤りが 0 であることを前提として確かめる。
  opaque: 体系の yaml で、5 法則の名だけを n_lg1… に替える（字の上で、前後が英数字と _ でない所）。
  opaque_formula: opaque と同じに名を替え、写しの type_checker.py の名の照合（「当てはめる検査がない」と
    「law_given の個体として書かれていない」の 2 か所）を、式の照合 1 か所に替える:
    v_govern で runtime.run に掛かる law_given の数が len(LAWS_RUN) と違えば誤り。
見分け（(b)）: 各 law_given について、その個体の定義から display を除いたものと、その名を項に持つ事実（名を X に替えたもの）の
  並びを「式の形」とする。形の種類の数 n_distinct を数える。

判定（事前に決める）:
  前提: base の誤りが 0 で落ちない。opaque の誤りが 1 以上（#1073 の再現）。そうでなければ判定しない。
  h_law_given_by_formula: opaque_formula の誤りが 0 で落ちず、かつ n_distinct = 5 なら支持。
    n_distinct < 5 なら反証（数では結べても、どの法則かは名と表示語だけが運んでいる）。
    n_distinct = 5 で opaque_formula に誤りが出るなら、決まらない。

開示（結果を見る前に分かっていること）:
  - runtime.yaml を読んだ。5 法則はどれも {is: law_given, display: …} と {is: v_govern, from: <名>, to: runtime.run} だけで、
    display を除くと式が同じに見える。だから n_distinct = 1 で反証になる見込みが高い。
    それでも測るのは、(a) 数の照合で名への依存が消えるか、(b) 他の事実（体系の他のファイル）がどれかを見分けていないか、を確かめるため。
  - 実行の検査（cscl/bootstrap/runtime/runtime.py）は、法則の中身をコードで当てはめる。そのコードが名を読むかは、この測りの外。
  - 検査器のコードを写しの上で変えるのは opaque_formula だけ。リポジトリの検査器は変えない。
出力: results/sys_law_given_by_formula.json
使い方:
  python exp/experiments/sys_law_given_by_formula.py
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_error_kind_is_law_now as now
import sys_check_free_of_dictionary as cfd

RES = now.RES
OUT = RES / "sys_law_given_by_formula.json"
TC = "cscl/bootstrap/type_checker/type_checker.py"
NAME_CHECK = """                if lid not in LAWS_RUN:
                    err(f"{where}: 当てはめる検査がない")
        for lid in LAWS_RUN - {k for k, l in L.items() if l["kind"] == "law_given"}:
            err(f"法則 {lid} を検査が当てはめているが、law_given の個体として書かれていない")
"""
FORMULA_CHECK = """        n_run = sum(1 for k, l in L.items() if l["kind"] == "law_given" and any(short(t) == "run" for t in l["govern"]))
        if n_run != len(LAWS_RUN):
            err(f"実行に掛かる law_given の数 {n_run} が、実行の検査が当てはめる法則の数 {len(LAWS_RUN)} と違う")
"""


def given_names(tree):
    names = []
    for p in cfd.system_files(tree):
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if isinstance(d, dict):
            names += [k for k, v in (d.get("individuals") or {}).items() if isinstance(v, dict) and str(v.get("is", "")).split(".")[-1] == "law_given"]
    return sorted(set(names))


def subst(x, name):
    if isinstance(x, dict):
        return {k: subst(v, name) for k, v in x.items()}
    if isinstance(x, list):
        return [subst(v, name) for v in x]
    return "X" if x == name else x


def mentions(x, name):
    if isinstance(x, dict):
        return any(mentions(v, name) for v in x.values())
    if isinstance(x, list):
        return any(mentions(v, name) for v in x)
    return x == name


def shapes(tree, names):
    out = {n: {"def": None, "facts": []} for n in names}
    for p in cfd.system_files(tree):
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(d, dict):
            continue
        for n in names:
            v = (d.get("individuals") or {}).get(n)
            if isinstance(v, dict):
                out[n]["def"] = {k: x for k, x in v.items() if k != "display"}
            out[n]["facts"] += [json.dumps(subst(f, n), sort_keys=True, ensure_ascii=False) for f in d.get("facts") or [] if mentions(f, n)]
    return {n: json.dumps({"def": s["def"], "facts": sorted(s["facts"])}, sort_keys=True, ensure_ascii=False) for n, s in out.items()}


def main():
    out = {}
    with tempfile.TemporaryDirectory() as td:
        trees = {}
        for side in ("base", "opaque", "opaque_formula"):
            trees[side] = Path(td) / side
            trees[side].mkdir()
            now.copy_now(trees[side])
        names = given_names(trees["base"])
        sh = shapes(trees["base"], names)
        mapping = {n: f"n_lg{i}" for i, n in enumerate(names, 1)}
        for side in ("opaque", "opaque_formula"):
            cfd.rename(trees[side], mapping)
        f = trees["opaque_formula"] / TC
        s = f.read_text(encoding="utf-8")
        assert s.count(NAME_CHECK) == 1
        f.write_text(s.replace(NAME_CHECK, FORMULA_CHECK), encoding="utf-8")
        for side, t in trees.items():
            out[side] = cfd.summarize(now.probe(t))
            print(side, "crashed" if out[side]["crashed"] else out[side]["n_errors"], flush=True)

    def broke(x):
        return out[x]["crashed"] or out[x]["n_errors"] > 0

    n_distinct = len(set(sh.values()))
    if broke("base") or not broke("opaque"):
        verdict = "not_judged"
    elif n_distinct < len(names):
        verdict = "refute"
    elif not broke("opaque_formula"):
        verdict = "support"
    else:
        verdict = "undecided"
    summary = {"n_given": len(names), "given": names, "n_distinct": n_distinct,
               **{f"{x}_crashed": out[x]["crashed"] for x in out}, **{f"{x}_errors": out[x]["n_errors"] for x in out}}
    OUT.write_text(json.dumps({"summary": summary, "judgment": {"h_law_given_by_formula": verdict}, "shapes": sh, "trees": out},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
