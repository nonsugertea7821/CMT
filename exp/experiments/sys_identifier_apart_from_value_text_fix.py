"""訂正: sys_identifier_apart_from_value_text（#1082）の識別子の側の木を、文法の語を除いて測り直す。

訂正の理由（開示）:
  事前登録どおりの測り（results/sys_identifier_apart_from_value_text.json）では、値の文字列と同じ字を持つ識別子 30 語に、
  文法の語（syntax.yaml に字として現れる語。domain・extends・mod・base・grammar など）が入っていた。
  それらは yaml の鍵でもあるので、字の上で替えると鍵が消え、検査器が読み込み（type_checker.py の load）で落ちた。
  これは、値の文字列と識別子を検査器が分けるかという問いではなく、文法の語の名を替えたことから来る
  （h_root_needs_name・h_grammar_refs_on_grammar が受け持つ所）。だから、その落ち方を問いの判定に使うのは測り方の誤り。
  元の結果ファイルは残し、上書きしない。

手（元のスクリプトの関数を使う。違いは識別子の側の木だけ）:
  文法の語 = syntax.yaml の字に現れる語（sys_check_free_of_dictionary の name_sets と同じ取り方）と、
  検査器のコードが名で持つ law_given の 5 法則（#1073・#1080）と、領域の名。これらを重なりから除く。
  base: 手を入れない。
  value_renamed_outside: 除いた残りの重なりについて、値の位置でだけ字を替える。
  ident_renamed_outside: 除いた残りの重なりについて、識別子を字の上で替え、値の位置にだけ元の字を戻す。

判定（この訂正で決める。結果を見る前に書く）:
  前提: base の誤りが 0 で落ちない。除いた残りの重なりが 1 以上。
  h_identifier_apart_from_value_text: value_renamed_outside と ident_renamed_outside の両方で誤りが 0 で落ちなければ支持。
    どちらかで誤りが 1 以上か落ちれば反証。
  訂正を含むので、自動マージには乗らない（手で見てもらう）。
出力: results/sys_identifier_apart_from_value_text_fix.json
使い方:
  python exp/experiments/sys_identifier_apart_from_value_text_fix.py
"""
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_error_kind_is_law_now as now
import sys_check_free_of_dictionary as cfd
import sys_identifier_apart_from_value_text as orig

OUT = now.RES / "sys_identifier_apart_from_value_text_fix.json"


def grammar_words(tree):
    import re
    files = cfd.system_files(tree)
    syntax_text = "\n".join(p.read_text(encoding="utf-8") for p in files if p.name == "syntax.yaml")
    words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", syntax_text))
    domains = {d.get("domain") for _, d in orig.load_all(tree) if isinstance(d, dict) and isinstance(d.get("domain"), str)}
    return words | domains | orig.NAMED_IN_CODE


def main():
    out = {}
    with tempfile.TemporaryDirectory() as td:
        trees = {}
        for side in ("base", "value_renamed_outside", "ident_renamed_outside"):
            trees[side] = Path(td) / side
            trees[side].mkdir()
            now.copy_now(trees[side])
        docs = orig.load_all(trees["base"])
        ids = set().union(*(orig.identifiers(d) for _, d in docs))
        vals = Counter(s for _, d in docs for s in orig.value_strings(d))
        collide_all = sorted(s for s in vals if s in ids)
        gw = grammar_words(trees["base"])
        excluded = sorted(s for s in collide_all if s in gw)
        collide = sorted(s for s in collide_all if s not in gw)
        cset = set(collide)
        orig.rewrite(trees["value_renamed_outside"], lambda s: s + "_v0" if s in cset else s)
        mapping = {s: f"c{i:04d}" for i, s in enumerate(collide, 1)}
        back = {v: k for k, v in mapping.items()}
        cfd.rename(trees["ident_renamed_outside"], mapping)
        orig.rewrite(trees["ident_renamed_outside"], lambda s: back.get(s, s))
        for side, t in trees.items():
            out[side] = orig.full(now.probe(t))
            print(side, "crashed" if out[side]["crashed"] else out[side]["n_errors"], flush=True)

    def broke(x):
        return out[x]["crashed"] or out[x]["n_errors"] > 0

    if broke("base") or not collide:
        verdict = "not_judged"
    else:
        verdict = "refute" if broke("value_renamed_outside") or broke("ident_renamed_outside") else "support"
    summary = {"n_collide_all": len(collide_all), "n_excluded_grammar": len(excluded), "n_collide": len(collide),
               "n_collide_uses": sum(vals[s] for s in collide),
               **{f"{x}_crashed": out[x]["crashed"] for x in out}, **{f"{x}_errors": out[x]["n_errors"] for x in out}}
    OUT.write_text(json.dumps({"summary": summary, "judgment": {"h_identifier_apart_from_value_text": verdict},
                               "excluded": excluded, "collide": {s: vals[s] for s in collide}, "trees": out},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
