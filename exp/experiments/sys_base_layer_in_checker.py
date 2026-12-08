"""h_base_layer_in_checker（issue #1137）を確かめる: 基礎の語の層を、型検査の法則で守れるか。

仮説（claims.yaml、#1136）: v_depend(syntax.base, [syntax.domain, syntax.law_rule])。
  読み: 基礎の語にも層の文（domain）と参照の文（refer）を型検査が書けば、法則（layered ほか）が基礎の語まで守る。
  前段 #1135（h_base_layer_by_use、支持）: 写しの上で above を syntax の base から ontology の base に移すと、
  基礎の語 8 に層の文を足しても、使う場所 101 のすべてで layered に合った（土台の写しでは ontology.v_above の 1 か所が反した）。

変える物（この事前登録の後の commit で、体系そのものを変える）:
  1. cscl/library/syntax/syntax.yaml の base から above の行を除き、cscl/library/ontology/ontology.yaml の base の先頭に同じ行を足す。
  2. 型検査（cscl/bootstrap/type_checker/type_checker.py）:
     - 層のファイルを読むとき、base の語ごとに、書いた層（domain）を O["_bdom"] に記録する。
     - syntax_facts() で、基礎の語 w ごとに {exists, w}・{domain, w, 層} を書き、
       各節点が自分で持つ holds・pre・post・always・sometime の要素で、is の点の後ろの名前が基礎の語であるものに {refer, 節点, w} を書く。
       （#1135 の写しで足した文と同じ作り。）

手順（変えた後の HEAD で走らせる。リポジトリの体系は読むだけ）:
  HEAD を git archive で展開し、その写しの型検査を組む（tc.build()、check_laws を含む）。誤りを記録する。
  写しの syntax_facts() から、基礎の語についての domain の文の数（n_base_domain）と、基礎の語への refer の文の数（n_base_refer）を数える。
  法則の違反のうち、束縛に基礎の語を含むもの（n_base_violations）を、法則ごとに数える。

判定（事前に決める）:
  n_base_domain が基礎の語の数に満たないか、n_base_refer が 0 なら、判定しない（not_judged: 型検査が変更を読んでいない）。
  型検査の誤りが 1 つ以上あれば反証（基礎の語を法則に載せると、体系が検査を通らない）。
  誤りが 0 なら支持（基礎の語の層が、法則で守られたうえで通る）。

開示（結果を見る前に分かっていること）:
  - #1135 の移動の写しで、同じ文を足して layered ほかの新しい違反は 0 だった。だから支持の見込みは高い。
    違いは、#1135 は文を外から足して法則を当てはめ直したのに対し、ここでは型検査そのものが書くので、CI の tc が守り続ける点。
  - #1135 の後に main へ入った変更（基礎の語を使う節点の増減）で、違反が出る見込みはある。出れば反証として記録する。
  - 規則の事実（v_assume 等）の中で基礎の語を使う場所は、節点の holds ではないので、refer に数えない（#1132・#1135 と同じ）。
  - 型検査を変えるので、自動マージには乗らない。手で見る。
出力: results/sys_base_layer_in_checker.json
使い方:
  python exp/experiments/sys_base_layer_in_checker.py
"""
import contextlib
import importlib
import io
import json
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/sys_base_layer_in_checker.json"


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
    tree = Path(tempfile.mkdtemp(prefix="blc_"))
    arc = subprocess.run(["git", "archive", rev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path.insert(0, str(tree / "cscl/bootstrap/type_checker"))
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, O, _ = tc.build()
        F = T.syntax_facts()
    errors = [str(e) for e in tc.errors]
    base = set(O["base"])
    bdom = O.get("_bdom", {})
    n_base_domain = sum(1 for r, xs in F if r == "domain" and xs[0] in base)
    refer = [xs for r, xs in F if r == "refer" and len(xs) == 2 and xs[1] in base]
    law_err = [e for e in errors if e.startswith("法則 ")]
    base_viol = Counter(e.split("（", 1)[0].removeprefix("法則 ") for e in law_err
                        if any(f"={w}" in e.split("に反する:", 1)[-1].replace(" ", "") for w in base))
    if n_base_domain < len(base) or not refer:
        verdict = "not_judged"
    elif errors:
        verdict = "refute"
    else:
        verdict = "support"
    s = {"n_errors": len(errors), "n_base_words": len(base), "n_base_domain": n_base_domain,
         "n_base_refer": len(refer), "n_base_violations": sum(base_viol.values()),
         "verdict_support": {"support": 1, "refute": 0}.get(verdict)}
    rows = {"summary 要約": s, "verdict 判定": verdict, "layer 層": bdom,
            "base_violations 基礎の語の違反": dict(base_viol),
            "refer_by_word 語ごとの参照": dict(Counter(w for _, w in refer)),
            "errors 誤り": errors[:50]}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))
    print(json.dumps({"h_base_layer_in_checker": verdict}))


if __name__ == "__main__":
    main()
