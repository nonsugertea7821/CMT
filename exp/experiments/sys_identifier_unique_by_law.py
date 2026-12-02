"""h_identifier_unique_by_law を確かめる（#980）: 識別子が式で一つに決まることを、規則で書いた法則が守るか。

仮説（claims.yaml）:
  v_not_depend(syntax.identifier, name_choice)
  v_depend(syntax.identifier, syntax.law_rule)
  読み: 式を最後まで展開して同じになる二つの名前を、規則で書いた法則が誤りとすれば、
  識別子の一意は、名前の付け方に依らず、検査で守られる。
  前段（#986, h_same_by_structure 支持）: いまの法則 one_name は、一段深い別名を 37 個のうち 0 個しか見抜かない。

変える部品（この手順の後の commit で足す。結果の前に置く）:
  - 型検査（type_checker.py）: 体系のノードを、分割の細分（#981・#986 と同じ関数。display と gloss を落とす）で類に分け、
    文法の文 sig_class(ノード, 類の番号) を足す。類の番号は式の正規形の並びで決まり、名前に依らない。
  - 文法（syntax.yaml）: 関係 sig_class と、法則 one_structure を足す。
      one_structure: 仮定 sig_class(var1, var3), sig_class(var2, var3)。求める same(var1, var2)。
      （法則 one_form と同じ書き方。同じ類の二つは、同じ名前でなければならない）
手順（別名の足し方は #986 と同じ。体系の写しに足し、本物の体系には触らない）:
  段は三つ。base（足さない）・d0（名前まで同じ式の別名）・d1（限定の動詞を、動詞の別名に置き換えた別名）。
  対象の名詞は subj の、mod の of の動詞が subj の動詞のもの（37 個）。d1 は動詞の別名（16 個）も足す。
  見るもの（段ごと）:
    n_alias, n_alias_verbs: 足した名詞・動詞の別名の数。
    law_caught: 法則 one_structure が (X, X_alias) の組で反したと言った名詞の別名の数。
    law_caught_verbs（d1）: 同じく動詞の別名の数。
    law_false: one_structure が、{n, n_alias} の組でない組で反したと言った数。
    name_caught: 法則 one_name が見抜いた名詞の別名の数（#986 との比べ）。
    base_errors: 型検査の誤りの数。n_structure_errors: そのうち one_structure の数。
判定（事前に決める）:
  base で base_errors = 0 でなければ、変えた部品が本物の体系を壊しているので反証（誤りの中身を記録する）。
  支持: base_errors(base) = 0、d0 と d1 で law_caught = n_alias、d1 で law_caught_verbs = n_alias_verbs、どの段も law_false = 0。
  反証: それ以外。
開示:
  - 類は #986 の d1 で、37 個すべての別名を同じ類にし、別のものを同じにした類は 0 だった。だから法則が見抜くことは、
    類を正しく文に直せていれば、ほぼ作りから従う。確かめるのは、類を文に直して法則で読む道が通ること、
    本物の体系で誤りを出さないこと、法則の評価（層に分けること）が壊れないこと。
  - one_structure は組の両向きで反するので、誤りの件数は組の数の2倍になる見込み。組は向きを除いて数える。
使い方:
  python exp/experiments/sys_identifier_unique_by_law.py base
  python exp/experiments/sys_identifier_unique_by_law.py d0
  python exp/experiments/sys_identifier_unique_by_law.py d1
"""
import contextlib
import copy
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("base", "d0", "d1")
SUF = "_alias"


def flow(d):
    return yaml.safe_dump(d, allow_unicode=True, default_flow_style=True, sort_keys=False, width=100000).strip()


def targets(nodes):
    verbs = {k for k in nodes if k.startswith("v_")}
    return [k for k, v in nodes.items()
            if isinstance(v.get("mod"), dict) and isinstance(v["mod"].get("of"), list) and v["mod"]["of"][0] in verbs]


def aliases(nodes, stage):
    xs = targets(nodes)
    add, verbs = {}, []
    if stage == "d1":
        for x in xs:
            v = nodes[x]["mod"]["of"][0]
            if v not in verbs:
                verbs.append(v)
        for v in verbs:
            a = copy.deepcopy(nodes[v])
            a["display"] = a["display"] + "（別名）"
            add[v + SUF] = a
    if stage in ("d0", "d1"):
        for x in xs:
            a = copy.deepcopy(nodes[x])
            a["display"] = a["display"] + "（別名）"
            if stage == "d1":
                a["mod"]["of"][0] = a["mod"]["of"][0] + SUF
            add[x + SUF] = a
    return xs, verbs, add


def inject(text, add):
    lines = text.split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("individuals:"))
    new = [f"  {k}: {flow(v)}" for k, v in add.items()]
    return "\n".join(lines[:i] + new + lines[i:])


def pair_of(e, law):
    m = re.search(r"法則 (\S*?)" + law + r"（.*?）に反する: (.*)$", e)
    if not m:
        return None
    b = dict(p.split("=", 1) for p in m.group(2).split(", ") if "=" in p)
    return frozenset(s.split(".")[-1] for s in (b.get("var1"), b.get("var2")) if s)


def main():
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    assert stage in STAGES, f"段は {STAGES} のどれか"
    out = ROOT / f"exp/experiments/results/sys_identifier_unique_by_law_{stage}.json"
    assert not out.exists(), f"{out.name} はもう記録してある（走らせ直さない）"
    src = ROOT / "exp/src/subj.yaml"
    text = src.read_text(encoding="utf-8")
    nodes = yaml.safe_load(text)["nodes"]
    xs, verbs, add = aliases(nodes, stage)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        shutil.copy(ROOT / "cscl.yaml", tmp / "cscl.yaml")
        shutil.copytree(ROOT / "cscl", tmp / "cscl", ignore=shutil.ignore_patterns("__pycache__"))
        (tmp / "exp").mkdir()
        shutil.copytree(ROOT / "exp/src", tmp / "exp/src", ignore=shutil.ignore_patterns("__pycache__"))
        shutil.copytree(ROOT / "exp/tests", tmp / "exp/tests")
        (tmp / "exp/experiments/results").mkdir(parents=True)
        if add:
            (tmp / "exp/src/subj.yaml").write_text(inject(text, add), encoding="utf-8")
        sys.path[:0] = [str(tmp / "cscl/bootstrap/type_checker")]
        with contextlib.redirect_stdout(io.StringIO()):
            import type_checker as tc
            T, O, _ = tc.build()
        errs = list(tc.errors)
        N = {k: v for k, v in T.N.items()}
    name_pairs = {p for p in (pair_of(e, "one_name") for e in errs) if p}
    law_pairs = {p for p in (pair_of(e, "one_structure") for e in errs) if p}
    alias_set = {frozenset({a, a + SUF}) for a in list(xs) + list(verbs)} if add else set()
    alias_x = [x for x in xs if f"subj.{x}{SUF}" in N]
    s = {"n_alias": len(alias_x), "n_alias_verbs": len(verbs),
         "law_caught": sum(1 for x in alias_x if frozenset({x, x + SUF}) in law_pairs),
         "law_caught_verbs": sum(1 for v in verbs if frozenset({v, v + SUF}) in law_pairs),
         "law_false": len(law_pairs - alias_set),
         "name_caught": sum(1 for x in alias_x if frozenset({x, x + SUF}) in name_pairs),
         "n_nodes": len(N), "base_errors": len(errs),
         "n_structure_errors": sum(1 for e in errs if pair_of(e, "one_structure") is not None)}
    if stage == "base":
        s["verdict_ok"] = 1 if s["base_errors"] == 0 and s["law_false"] == 0 else 0
    else:
        ok = s["law_caught"] == s["n_alias"] and s["law_false"] == 0
        if stage == "d1":
            ok = ok and s["law_caught_verbs"] == s["n_alias_verbs"]
        s["verdict_ok"] = 1 if ok else 0
    rows = {"aliases": {"nouns": xs, "verbs": verbs},
            "missed_by_law": {"items": [x for x in alias_x if frozenset({x, x + SUF}) not in law_pairs]},
            "false_pairs": {"items": sorted(sorted(p) for p in law_pairs - alias_set)},
            "errors": {"items": errs[:200]},
            "summary 要約": s}
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    out.write_text(json.dumps({"rev": rev, "stage": stage, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))


if __name__ == "__main__":
    main()
