"""h_base_layer_by_use を確かめる: 基礎の語を、それを使うすべての領域から見える層に置けば、法則 layered に合うか。

仮説（claims.yaml、#1133）: v_depend(syntax.base, [syntax.domain, syntax.use_word])。
  読み: 基礎の語の層は、使う側の領域と、領域どうしの「使う」の宣言から決まる。
  #1132（h_layer_by_formula、反証）では、基礎の語 8 に層の文を足すと、使う場所 101 のうち
  ontology.v_above が syntax の基礎の語 above を参照する 1 か所だけが layered に反した（ontology は syntax を使わない。syntax は ontology を使う）。
  above を使う領域は ontology（v_above）と syntax（法則の規則）で、両方から見える層は ontology。

手順:
  main の体系を git archive で二つ展開する（土台と移動）。リポジトリの体系は変えない。
  移動: 写しの cscl/library/syntax/syntax.yaml の base から above の行を除き、cscl/library/ontology/ontology.yaml の base の先頭に同じ行を足す（文字列の置き換え。ほかは変えない）。
  それぞれの写しで型検査を組み立てる（tc.build()）。誤りの数を記録する。
  層の文: #1132 の訂正した読みと同じ。cscl/library の下の yaml で節 base を持つファイルから、基礎の語とその領域を取る。
    T.N の各節点が自分で持つ holds・pre・post・always・sometime の要素で、is の点の後ろの名前が基礎の語であるものを、使う場所とする。
    T.syntax_facts() に、{domain, 語, 領域}・{exists, 語}・{refer, 節点, 語} を足す。
    写しの evaluate(law_rules(O), Facts(文), variables(O)) を、足す前と足した後に当てはめ、足した後にだけ出る違反を数える。
  土台の写しでも同じ数を取り、#1132 の再現（layered の新しい違反 1）を対照として記録する。
判定（事前に決める。移動の写しで）:
  土台の写しで型検査の誤りが 0 でなければ、判定しない（not_judged）。
  移動の写しで型検査の誤りが 1 つ以上あれば反証（使う側から決めた置き場に移すと、検査が通らない）。
  移動の写しで layered の新しい違反が 1 つ以上あれば反証。
  layered の新しい違反が 0 で、ほかの法則に新しい違反があれば mixed。
  どれもなければ支持。

開示（結果を見る前に分かっていること）:
  - 型検査は base の節を層をまたいで一つに合わせる（O["base"]）。どのファイルに書いたかは、型検査の誤りには、名前の重なりの検査のほか効かない見込み。
    だから移動の写しで誤りが 0 になるのは、ほぼ作りから決まる。判定に効くのは layered の数。
  - 置き場を決める規則（使うすべての領域から見える層）は、above の 1 語にだけ当てはめる。ほかの 7 語は、#1132 で違反がなかったので動かさない。
    規則を全部の語に機械的に当てはめた置き場が、いまの置き場と同じかは、記録として数える（n_rule_differs: 規則が選ぶ層と宣言の層が違う語の数。規則は「使う場所の領域すべてから見える領域のうち、ほかのどれからも見えるもの（いちばん下）」）。
  - syntax の法則の規則（v_assume 等の事実）が above を使う場所は、節点の holds ではないので、使う場所に数えない（#1132 と同じ）。
    syntax は ontology を使うので、移した後も syntax から above は見える見込みだが、この実験はそれを layered では確かめない。
使い方:
  python exp/experiments/sys_base_layer_by_use.py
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
OUT = ROOT / "exp/experiments/results/sys_base_layer_by_use.json"
SIDES = ("holds", "pre", "post", "always", "sometime")
LINE = "  above: {display: 上位である, arity: 2}\n"


def tail(w):
    return w.rsplit(".", 1)[-1] if isinstance(w, str) else None


def extract(rev):
    tree = Path(tempfile.mkdtemp(prefix="blu_"))
    arc = subprocess.run(["git", "archive", rev], cwd=ROOT, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(tree)], input=arc, check=True)
    return tree


def move(tree):
    sy = tree / "cscl/library/syntax/syntax.yaml"
    on = tree / "cscl/library/ontology/ontology.yaml"
    s, o = sy.read_text(encoding="utf-8"), on.read_text(encoding="utf-8")
    assert s.count(LINE) == 1 and o.count("\nbase:\n") == 1, "移す行か、移す先が一つでない"
    sy.write_text(s.replace(LINE, ""), encoding="utf-8")
    on.write_text(o.replace("\nbase:\n", "\nbase:\n" + LINE, 1), encoding="utf-8")


def measure(tree):
    for m in [k for k in sys.modules if k == "type_checker" or k.startswith("type_checker.")]:
        del sys.modules[m]
    sys.path[:0] = [str(tree / "cscl/bootstrap/type_checker")]
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            tc = importlib.import_module("type_checker")
            assert Path(tc.__file__).resolve().is_relative_to(tree.resolve()), "写しの型検査を読んでいない"
            T, O, _ = tc.build()
    finally:
        sys.path.remove(str(tree / "cscl/bootstrap/type_checker"))
    errors = [str(e) for e in tc.errors]

    owner = {}
    for p in sorted((tree / "cscl/library").rglob("*.yaml")):
        y = yaml.safe_load(p.read_text(encoding="utf-8"))
        if isinstance(y, dict) and isinstance(y.get("base"), dict):
            for w in y["base"]:
                owner.setdefault(w, []).append(y.get("domain"))
    layer = {w: v[0] for w, v in owner.items() if len(v) == 1 and isinstance(v[0], str)}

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
    dom_of = {xs[0]: xs[1] for r, xs in F0 if r == "domain" and len(xs) == 2}
    F1 = list(F0)
    for w, d in layer.items():
        F1.append(("domain", (w, d)))
        F1.append(("exists", (w,)))
    for nid, w in uses:
        F1.append(("refer", (nid, w)))
    V, rules = tc.variables(O), tc.law_rules(O)

    def violations(F):
        return {(lid, tuple(sorted((k, str(v)) for k, v in b.items()))) for lid, b, _ in tc.evaluate(rules, tc.Facts(F), V)}

    with contextlib.redirect_stdout(io.StringIO()):
        v0, v1 = violations(F0), violations(F1)
    new = sorted(v1 - v0)
    by_law = Counter(tc.short(lid) for lid, _ in new)

    doms = O["domains"]

    def sees(a):
        seen, todo = {a}, [a]
        while todo:
            for u in doms.get(todo.pop(), {}).get("uses", []):
                if u not in seen:
                    seen.add(u)
                    todo.append(u)
        return seen

    rule = {}
    for w in layer:
        users = {dom_of.get(nid) for nid, x in uses if x == w}
        users.discard(None)
        if not users:
            continue
        common = set.intersection(*(sees(u) for u in users))
        low = [d for d in common if all(d in sees(e) for e in common)]
        rule[w] = sorted(low)
    differs = sorted(w for w, c in rule.items() if c and layer[w] not in c)
    return {"errors": errors, "layer": layer, "uses": [list(u) for u in uses],
            "new": [{"law": lid, "binding": dict(b)} for lid, b in new][:100], "by_law": dict(by_law),
            "rule": rule, "rule_differs": differs}


def main():
    assert not OUT.exists(), f"{OUT.name} はもう記録してある（走らせ直さない）"
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    base_tree, moved_tree = extract(rev), extract(rev)
    move(moved_tree)
    b, m = measure(base_tree), measure(moved_tree)
    nl = lambda r: r["by_law"].get("layered", 0)
    no = lambda r: sum(c for l, c in r["by_law"].items() if l != "layered")
    if b["errors"]:
        verdict = "not_judged"
    elif m["errors"] or nl(m):
        verdict = "refute"
    elif no(m):
        verdict = "mixed"
    else:
        verdict = "support"
    s = {"base_errors": len(b["errors"]), "moved_errors": len(m["errors"]),
         "base_n_uses": len(b["uses"]), "moved_n_uses": len(m["uses"]),
         "base_new_layered": nl(b), "base_new_other": no(b),
         "moved_new_layered": nl(m), "moved_new_other": no(m),
         "base_rule_differs": len(b["rule_differs"]), "moved_rule_differs": len(m["rule_differs"]),
         "verdict_support": {"support": 1, "refute": 0}.get(verdict)}
    rows = {"summary 要約": s, "verdict 判定": verdict,
            "base 土台": {k: b[k] for k in ("layer", "new", "by_law", "rule", "rule_differs")},
            "moved 移動": {k: m[k] for k in ("layer", "new", "by_law", "rule", "rule_differs")},
            "errors 誤り": {"base": b["errors"][:50], "moved": m["errors"][:50]}}
    OUT.write_text(json.dumps({"rev": rev, "rows": rows}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(s, ensure_ascii=False))
    print(json.dumps({"h_base_layer_by_use": verdict}))


if __name__ == "__main__":
    main()
