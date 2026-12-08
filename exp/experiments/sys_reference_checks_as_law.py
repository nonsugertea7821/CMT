"""h_reference_checks_as_law（#1064）: 参照先の検査も、規則の法則で名指せるか。

仮説（exp.yaml）:
  h_reference_checks_as_law: v_depend(type_check_result, [syntax.law_rule, syntax.extends])

前の測り（sys_error_kind_is_law_now、#1062）:
  E37 の書いた行 59 を今の木で検査し、落ちなかった 41 行の誤り 182 のうち 167 が法則を名指した。
  名指さない誤り（単位）は 15:「X は動詞でない」7（すべて mod[i] の of の動詞）、「上位がない、または未定義」4、
  「位置 True が grammar.position に書かれていない」1、「軸 status が未定義」1、「語 amount が grammar.mod に書かれていない」1、
  「根拠となる定義が特定されていない」1。

手（足す法則。syntax.yaml の写しにだけ足す。検査器のコードは変えない）:
  mod_verb_two_ends: mod(var1,var2), of(var2,var3), of(var2,is) でない を前提に、r_two_ends(var3) を求める。
    （限定の動詞は、始点と終点の種類を持つ。is は体系のノードでない語なので前提で外す）
  extends_exists: extends(var1,var2) を前提に、exists(var2) を求める。
    （上位の指定の先は、体系にある）
  どちらの名も、登録の前に体系の yaml で使われていないことを grep で確かめた。
  使う関係（mod・of・extends・exists・r_two_ends）は、すべて今の syntax.yaml の法則がすでに使っている。

材料（モデルは走らせない）: #1062 と同じ。results/e37_writing_checker_version.json の cases のうち kind が written のもの。
  同じ (key, line) は1つに数える。手順の行の置き換えと検査は #1062（sys_error_kind_is_law_now.py）の probe を使う。
  before は今の木、after は今の木に上の法則を足した写し。

数え方:
  単位: before で、検査器が落ちず、法則を名指さない誤り（named が空）。
  単位のノード: 誤りの文の「:」の前から「.mod[...]」などの添えを除いたもの（例 subj.absent_person）。
  覆う（covered）: 同じ行の after に、足した法則のどちらかを名指し、文に「var1=<単位のノード>」を含む誤りがある。
  C = 覆う単位 / 単位。参考に、単位の種類（動詞・上位・その他）ごとの C も書く。
  対照:
    base_new = 置き換える前の after の木で、足した法則を名指す誤りの数（0 であるべき）。
    over = before で受け入れ、after で退けた行の数（0 であるべき）。

判定（事前登録）:
  前提: before の置き換える前の木の誤りが 0。after の検査器が落ちる（読み込みで止まる）なら判定しない（書き方の誤り）。
  base_new > 0 なら判定しない（足した法則が今の体系を退ける。法則の書き方の誤りで、参照の検査を測っていない）。
  h_reference_checks_as_law: over = 0 かつ C ≥ 0.9 なら支持。C < 0.5 なら反証。その間は決まらない。

開示（結果を見る前に分かっていること）:
  - #1062 の結果ファイルを読み、上の 15 の単位とその文をすべて見た。
  - 足す 2 つの法則が届くのは、動詞 7 と上位 4 の 11 まで、と読んでいる。残る 4（位置・軸・限定の語・根拠）は、
    参照先が体系のノードでなく文法の語（grammar.position・grammar.mod の語・軸）で、法則が当てはまる文（syntax_facts）に
    その語の一覧が入っていない。だから C は 11/15 ≈ 0.73 を超えない見込みで、決まらないに落ちる見込みが高い。
    それでも測るのは、(1) 11 が本当に法則で名指せるか（ノードへの参照）、(2) 足した法則が今の体系を退けないか、を確かめるため。
    決まらないなら、ノードへの参照と文法の語への参照を分けた仮説を対で立てる。
  - 「上位がない」の 4 つが、上位の指定が未定義の先を指すのか、上位の指定がそもそもないのかは読んでいない。
    ないなら extends_exists は届かない。
  - 検査器のコードの検査は残したまま足す。コードが先に誤りを積んで、その節点の法則の当てはめを飛ばすことがあれば、覆わない。

出力: results/sys_reference_checks_as_law.json
使い方:
  python exp/experiments/sys_reference_checks_as_law.py
"""
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_error_kind_is_law_now as now

RES = now.RES
OUT = RES / "sys_reference_checks_as_law.json"
SYN = "cscl/library/syntax/syntax.yaml"
NEW_LAWS = ("mod_verb_two_ends", "extends_exists")
NODES = """  mod_verb_two_ends: {is: law_rule, display: 限定の動詞は、始点と終点の種類を持つ}
  extends_exists: {is: law_rule, display: 上位の指定の先は、体系にある}
"""
FACTS = """  - {is: v_assume, from: mod_verb_two_ends, to: {is: mod, from: var1, to: var2}}
  - {is: v_assume, from: mod_verb_two_ends, to: {is: of, from: var2, to: var3}}
  - {is: v_assume, from: mod_verb_two_ends, to: {is: of, from: var2, to: is, neg: true}}
  - {is: v_require, from: mod_verb_two_ends, to: {is: r_two_ends, from: var3}}
  - {is: v_assume, from: extends_exists, to: {is: extends, from: var1, to: var2}}
  - {is: v_require, from: extends_exists, to: {is: exists, from: var2}}
"""


def patch(tree):
    f = tree / SYN
    s = f.read_text(encoding="utf-8")
    node_anchor = next(ln for ln in s.split("\n") if ln.startswith("  below_any:"))
    fact_anchor = next(ln for ln in s.split("\n") if "from: below_any, to: {is: r_below" in ln)
    assert s.count(node_anchor + "\n") == 1 and s.count(fact_anchor + "\n") == 1
    s = s.replace(node_anchor + "\n", node_anchor + "\n" + NODES)
    s = s.replace(fact_anchor + "\n", fact_anchor + "\n" + FACTS)
    f.write_text(s, encoding="utf-8")


def unit_node(text):
    head = text.split(":", 1)[0].strip()
    return re.sub(r"(\.(mod|cmp)\[\d+\]).*$", "", head)


def kind_of(text):
    if "は動詞でない" in text:
        return "verb"
    if "上位がない、または未定義" in text:
        return "parent"
    return "other"


def new_errs(r):
    return [e for e in (r.get("errors") or []) if e["named"] in NEW_LAWS]


def main():
    e37 = json.loads((RES / "e37_writing_checker_version.json").read_text(encoding="utf-8"))
    cases = {}
    for c in e37["cases"]:
        if c["kind"] == "written":
            cases.setdefault((c["key"], c["line"]), c)
    with tempfile.TemporaryDirectory() as td:
        trees = {}
        for side in ("before", "after"):
            trees[side] = Path(td) / side
            trees[side].mkdir()
            now.copy_now(trees[side])
        patch(trees["after"])
        base = {side: now.probe(t) for side, t in trees.items()}
        if base["before"].get("crashed") or base["before"]["errors"]:
            OUT.write_text(json.dumps({"base": base}, ensure_ascii=False, indent=1), encoding="utf-8")
            sys.exit("before base tree has errors")
        rows = []
        if not base["after"].get("crashed"):
            for (key, line), c in sorted(cases.items()):
                r = {side: now.probe(t, key, line) for side, t in trees.items()}
                rows.append({"key": key, "line": line, "src": c["src"], **r})
                print(key, *("crashed" if r[s].get("crashed") else "missing" if r[s].get("missing") else len(r[s]["errors"])
                             for s in ("before", "after")), flush=True)

    after_broke = bool(base["after"].get("crashed"))
    base_new = None if after_broke else len(new_errs(base["after"]))
    units = []
    over = 0
    for r in rows:
        b, a = r["before"], r["after"]
        if b.get("missing") or a.get("missing") or b.get("crashed") or a.get("crashed"):
            continue
        if not b["errors"] and a["errors"]:
            over += 1
        hits = [e["text"] for e in new_errs(a)]
        for e in b["errors"]:
            if e["named"]:
                continue
            node = unit_node(e["text"])
            cov = any(f"var1={node}," in t or t.rstrip().endswith(f"var1={node}") for t in hits)
            units.append({"key": r["key"], "text": e["text"], "node": node, "kind": kind_of(e["text"]), "covered": cov})
    n = len(units)
    C = sum(u["covered"] for u in units) / n if n else None
    by_kind = {k: {"n": sum(1 for u in units if u["kind"] == k),
                   "covered": sum(1 for u in units if u["kind"] == k and u["covered"])} for k in ("verb", "parent", "other")}

    if after_broke or base_new or C is None:
        verdict = "not_judged"
    elif over == 0 and C >= 0.9:
        verdict = "support"
    elif C < 0.5:
        verdict = "refute"
    else:
        verdict = "undecided"
    summary = {
        "n_cases": len(rows),
        "after_base_broke": after_broke,
        "base_new": base_new,
        "n_units": n,
        "n_covered": sum(u["covered"] for u in units),
        "coverage": C,
        "n_over": over,
        "n_verb": by_kind["verb"]["n"], "n_verb_covered": by_kind["verb"]["covered"],
        "n_parent": by_kind["parent"]["n"], "n_parent_covered": by_kind["parent"]["covered"],
        "n_other": by_kind["other"]["n"], "n_other_covered": by_kind["other"]["covered"],
        "new_law_hits": dict(Counter(e["named"] for r in rows if not r["after"].get("crashed") and not r["after"].get("missing")
                                     for e in new_errs(r["after"]))),
    }
    out = {"summary": summary, "judgment": {"h_reference_checks_as_law": verdict}, "units": units,
           "base_after_new": None if after_broke else new_errs(base["after"]),
           "base_after_crash": base["after"] if after_broke else None, "rows": rows}
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(out["judgment"]))


if __name__ == "__main__":
    main()
