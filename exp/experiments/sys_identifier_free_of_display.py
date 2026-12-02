"""h_identifier_free_of_display（#1077）: 表示語を必ず書く規則を辞書の側へ移せば、識別子は表示語によらないか。

仮説（exp.yaml）:
  h_identifier_free_of_display: lang.v_not_depend(syntax.identifier, syntax.display)

前の測り（sys_check_free_of_dictionary、#1073）:
  体系の yaml から display を除くと、誤りが 804 出た。798 は「X: 表示語がない」（type_checker.py の、表示語を必ず書く規則）。
  残る 6 は「語 X がノードになっていない」4 と「法則 X の … が関係と項で書かれていない」2。最初の 40 しか記録せず、個々の文は残っていない。

読み直し（この事前登録を書く前に、#1073 のスクリプトを読んで分かったこと）:
  #1073 の strip_display は、どの dict からも鍵 display を除いた。だから、属性の display だけでなく、
  syntax.yaml の nodes の鍵 display（ノード syntax.display そのもの。grammar.base の語）も消していた。
  残る 6 は、このノードが消えたことから来た可能性がある（確かめていない。この測りで分かる）。

手（今の main の写しにだけ手を入れる。sys_error_kind_is_law_now の copy_now と probe を使う。モデルは走らせない）:
  base: 手を入れない。誤りが 0 であることを前提として確かめる。
  attr_strip: 体系の yaml（cscl.yaml の root・library・include・runs が指すもの）から、属性としての display だけを除く。
    属性とは、値が文字列か文字列の並びである鍵 display。値が dict の鍵 display（ノードの定義）は残し、その中の属性だけを除く。
    yaml.safe_dump で書き直す（コメントと書式は消える。読んだ結果が、属性を除いたものに一致することを確かめる）。
  attr_strip_rule_moved: attr_strip と同じに除き、写しの type_checker.py から、表示語を必ず書く規則
    （「if not ja: err(f"{nid}: 表示語がない")」の 2 行）だけを除く。表示語を辞書の側で確かめることにした、という手に当たる。

判定（事前に決める）:
  前提: base の誤りが 0 で落ちない。そうでなければ判定しない。
  h_identifier_free_of_display: attr_strip_rule_moved の誤りが 0 で落ちなければ支持。誤りが 1 以上か落ちれば反証。
  どちらでも、attr_strip と attr_strip_rule_moved の誤りの文をすべて記録する（#1073 の記録の不足を繰り返さない）。

開示:
  - 検査器には、表示語を読む所がほかにもある（法則の名を添える文、表示語の一意（unique_in_domain）、
    形容の句を表示語から作る所、表示語の語尾を読む所）。表示語がないと、そこで落ちるか誤りが出るかは読んでいない。
    落ちたなら「識別子は表示語による」の正しい例として数える。
  - 表示語の一意の規則（同じ領域で表示語が重ならない）は、表示語がないと空の値どうしで重なる。誤りになるかは読んでいない。
出力: results/sys_identifier_free_of_display.json
使い方:
  python exp/experiments/sys_identifier_free_of_display.py
"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_error_kind_is_law_now as now
import sys_check_free_of_dictionary as cfd

RES = now.RES
OUT = RES / "sys_identifier_free_of_display.json"
TC = "cscl/bootstrap/type_checker/type_checker.py"
RULE = """            if not ja:
                err(f"{nid}: 表示語がない")
"""


def is_attr(v):
    return isinstance(v, str) or (isinstance(v, list) and all(isinstance(x, str) for x in v))


def strip_attr(x):
    if isinstance(x, dict):
        return {k: strip_attr(v) for k, v in x.items() if not (k == "display" and is_attr(v))}
    if isinstance(x, list):
        return [strip_attr(v) for v in x]
    return x


def attr_strip(tree):
    n_removed = 0
    for p in cfd.system_files(tree):
        d = yaml.safe_load(p.read_text(encoding="utf-8"))
        want = strip_attr(d)
        n_removed += json.dumps(d, ensure_ascii=False, default=str).count('"display": "') - json.dumps(want, ensure_ascii=False, default=str).count('"display": "')
        t = yaml.safe_dump(want, allow_unicode=True, sort_keys=False)
        assert yaml.safe_load(t) == want
        p.write_text(t, encoding="utf-8")
    return {"files": len(cfd.system_files(tree)), "removed_str_attrs": n_removed}


def full(r):
    if r.get("crashed"):
        return {"crashed": True, "stderr": r.get("stderr"), "n_errors": None, "errors": []}
    errs = r["errors"]
    return {"crashed": False, "n_errors": len(errs), "shapes": dict(Counter(cfd.shape(e["text"]) for e in errs)),
            "errors": [e["text"] for e in errs]}


def main():
    out, prep = {}, {}
    with tempfile.TemporaryDirectory() as td:
        trees = {}
        for side in ("base", "attr_strip", "attr_strip_rule_moved"):
            trees[side] = Path(td) / side
            trees[side].mkdir()
            now.copy_now(trees[side])
        for side in ("attr_strip", "attr_strip_rule_moved"):
            prep[side] = attr_strip(trees[side])
        f = trees["attr_strip_rule_moved"] / TC
        s = f.read_text(encoding="utf-8")
        assert s.count(RULE) == 1
        f.write_text(s.replace(RULE, ""), encoding="utf-8")
        for side, t in trees.items():
            out[side] = full(now.probe(t))
            print(side, "crashed" if out[side]["crashed"] else out[side]["n_errors"], flush=True)

    def broke(x):
        return out[x]["crashed"] or out[x]["n_errors"] > 0

    if broke("base"):
        verdict = "not_judged"
    else:
        verdict = "refute" if broke("attr_strip_rule_moved") else "support"
    summary = {"prep": prep, **{f"{x}_crashed": out[x]["crashed"] for x in out}, **{f"{x}_errors": out[x]["n_errors"] for x in out}}
    OUT.write_text(json.dumps({"summary": summary, "judgment": {"h_identifier_free_of_display": verdict}, "trees": out},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
