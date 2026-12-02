"""h_layer_by_formula を確かめる: 基礎の語（base の語）がどの領域（層）に属するかは、syntax.domain の文と法則 layered で書けるか。

仮説（claims.yaml、3fe794b）: v_depend(syntax.base, syntax.domain)。
  読み: 基礎の語の層は、名詞や動詞の節点と同じく、{is: domain, from: 語, to: 領域} の文で書け、
  その文を足しても、法則 layered（参照できるのは自分の領域と使う領域だけ）に反しない。

手順:
  main の体系を git archive で展開し、その写しで型検査を組み立てる（tc.build()）。リポジトリの体系は変えない。
  基礎の語: 写しの cscl の下の yaml のうち、節 base を持つファイルの base の語。その語の領域は、そのファイルの domain。
  使う場所: T.N の各節点が自分で持つ holds・pre・post・always・sometime の要素（辞書）で、is の値（点の後ろの名前）が基礎の語であるもの。
            （節点, 基礎の語）の組を数える。
  土台の文: 写しの T.syntax_facts()。この中に、基礎の語を from とする domain の文がいくつあるか（n_base_domain_main）を記録する。
  足した文: 土台の文に、基礎の語ごとに {domain, 語, 領域} と {exists, 語} を、使う場所ごとに {refer, 節点, 語} を足す。
  法則の当てはめ: 写しの evaluate(law_rules(O), Facts(文), variables(O)) を、土台の文と足した文の両方に当てはめる。
            足した文でだけ出る違反を「新しい違反」とし、法則ごとに数える。
判定（事前に決める）:
  土台で型検査の誤りが 0 でなければ、判定しない（not_judged）。
  基礎の語のどれかの領域が一つに決まらない（二つのファイルに出る、または domain がない）なら反証。
  使う場所が 0 なら mixed（層は書けるが、layered が確かめる参照がない）。
  新しい違反が layered に 1 つ以上あれば反証（層を書くと、法則に反する参照がある）。
  新しい違反が layered に 0 で、ほかの法則に新しい違反があれば mixed（層は layered と合うが、文を足すと別の法則に触れる）。
  新しい違反がどの法則にもなければ支持。

開示（結果を見る前に分かっていること）:
  - 型検査のコード（syntax_facts）は、nodes と individuals の語には domain の文を書くが、base の語には書かない（main の 957 行あたり）。
    n_base_domain_main はおそらく 0。仮説は「書ける」と言うので、0 は判定に使わない。記録だけする。
  - 基礎の語は 8 つ（ontology に 6、signature に 1、syntax に 1）と、登録の前に数えた。
  - is の値は、点の前の領域名を見ずに、点の後ろの名前で基礎の語と照らす。base の語の名前は、型検査が層をまたいで重ならないよう検査している。
  - 足した refer の文は、節点から基礎の語への参照だけ。基礎の語どうしや、事実の節（facts）からの参照は足さない。
  - 足した文が、layered 以外の法則（たとえば名前や一意の法則）に触れるかは分からない。触れたときは mixed とし、どの法則かを記録する。
訂正（実行の後に書き足す。最初の結果は sys_layer_by_formula.json にそのまま残す）:
  - 手順は「cscl の下の yaml」を読んだが、登録の前に 8 と数えたのは cscl/library の下だけだった。
    cscl/trial の試しのファイル（full3〜6、domain を持たない）にも ontology と同じ base の語 6 つがあり、
    その 6 つは領域が一つに決まらない（n_unresolved 6）として、層の文を足さず、layered で確かめなかった。
  - 最初の結果は、手順どおりに反証（決まらない語があり、layered にも新しい違反が 1 つ）。
    layered の違反（ontology.v_above が syntax の above を参照する）は、決まった 2 語の側にあり、この読み違いと関わらない。
  - 訂正: --scope library で、cscl/library の下だけを読む。結果は sys_layer_by_formula_library.json に書き、判定の基準は同じ。
    訂正の判定は、最初の判定を置き換えない。二つを並べて記録する。
使い方:
  python exp/experiments/sys_layer_by_formula.py
  python exp/experiments/sys_layer_by_formula.py --scope library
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

import yaml

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "exp/experiments/results/sys_layer_by_formula.json"
SIDES = ("holds", "pre", "post", "always", "sometime")


def tail(w):
    return w.rsplit(".", 1)[-1] if isinstance(w, str) else None


def main():
    lib = sys.argv[1:] == ["--scope", "library"]
    out = OUT.with_name("sys_layer_by_formula_library.json") if lib else OUT
    assert not out.exists(), f"{out.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    tree = Path(tempfile.mkdtemp(prefix="lbf_"))
    arc = subprocess.run(["git", "archive", rev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    with contextlib.redirect_stdout(io.StringIO()):
        tc = importlib.import_module("type_checker")
        assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
        T, O, _ = tc.build()
    base_errors = len(tc.errors)

    owner = {}
    for p in sorted((tree / ("cscl/library" if lib else "cscl")).rglob("*.yaml")):
        y = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(y, dict) and isinstance(y.get("base"), dict):
            for w in y["base"]:
                owner.setdefault(w, []).append({"file": str(p.relative_to(tree)), "domain": y.get("domain")})
    layer = {w: v[0]["domain"] for w, v in owner.items() if len(v) == 1 and isinstance(v[0]["domain"], str)}
    unresolved = sorted(w for w in owner if w not in layer)

    uses = set()
    for nid, n in T.N.items():
        if not isinstance(n, dict):
            continue
        for k in SIDES:
            for h in n.get(k) or []:
                if isinstance(h, dict) and tail(h.get("is")) in owner:
                    uses.add((nid, tail(h["is"])))
    uses = sorted(uses)

    with contextlib.redirect_stdout(io.StringIO()):
        F0 = T.syntax_facts()
    n_base_domain_main = sum(1 for r, xs in F0 if r == "domain" and xs and xs[0] in owner)
    F1 = list(F0)
    for w, d in layer.items():
        F1.append(("domain", (w, d)))
        F1.append(("exists", (w,)))
    for nid, w in uses:
        F1.append(("refer", (nid, w)))

    V = tc.variables(O)
    rules = tc.law_rules(O)

    def violations(F):
        out = set()
        for lid, b, _ in tc.evaluate(rules, tc.Facts(F), V):
            out.add((lid, tuple(sorted((k, str(v)) for k, v in b.items()))))
        return out

    with contextlib.redirect_stdout(io.StringIO()):
        v0, v1 = violations(F0), violations(F1)
    new = sorted(v1 - v0)
    by_law = Counter(tc.short(lid) for lid, _ in new)
    n_layered = by_law.get("layered", 0)
    n_other = sum(c for l, c in by_law.items() if l != "layered")

    if base_errors:
        verdict = "not_judged"
    elif unresolved:
        verdict = "refute"
    elif not uses:
        verdict = "mixed"
    elif n_layered:
        verdict = "refute"
    elif n_other:
        verdict = "mixed"
    else:
        verdict = "support"
    s = {"base_errors": base_errors, "n_base": len(owner), "n_unresolved": len(unresolved),
         "n_base_domain_main": n_base_domain_main, "n_uses": len(uses), "n_base_violations": len(v0),
         "n_new_layered": n_layered, "n_new_other": n_other,
         "verdict_support": {"support": 1, "refute": 0}.get(verdict)}
    rows = {"summary 要約": s, "verdict 判定": verdict, "layer 層": layer, "owner 宣言": owner,
            "unresolved 決まらない": unresolved, "uses 使う場所": [list(u) for u in uses],
            "new 新しい違反": [{"law": lid, "binding": dict(b)} for lid, b in new][:100],
            "new_by_law 法則ごと": dict(by_law), "errors 誤り": {"list": [str(e) for e in tc.errors][:50]}}
    out.write_text(json.dumps({"rev": rev, "scope": "library" if lib else "cscl", "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))
    print(json.dumps({"h_layer_by_formula": verdict}))


if __name__ == "__main__":
    main()
