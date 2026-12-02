"""h_identifier_apart_from_value_text（#1082）: 識別子の見分けは、値の文字列によらないか。

仮説（exp.yaml）:
  h_identifier_apart_from_value_text: lang.v_not_depend(syntax.identifier, syntax.value)

もとの観察（#1080）:
  法則 step だけが他の 4 法則と違う形に見えたのは、exp.yaml の {is: v_spell, from: sys_symmetry_cond_step, to: step} の
  値の文字列 step が、識別子 step と同じ字だったから。ただし、そこで混ぜたのは #1080 のスクリプト（式の形の数え方）で、
  検査器が混ぜたかは測っていない。この測りは、検査器（type_checker.build）が値の文字列と識別子を分けて扱うかを測る。

値の位置（この測りでの定義）:
  (1) v_spell の事実の to（文字列か、文字列の並び）。 (2) 個体の val の text（文字列）。
識別子: 体系の yaml の nodes と individuals の鍵。
重なり: 値の位置に現れる文字列のうち、識別子と同じ字のもの。その数 n_collide を数える。

木（今の main の写しにだけ手を入れる。sys_error_kind_is_law_now の copy_now と probe を使う。モデルは走らせない）:
  base: 手を入れない。誤りが 0 であることを前提として確かめる。
  value_renamed: 重なった文字列を、値の位置でだけ、新しい字（元の字 + "_v0"）に替える。識別子はそのまま。
  ident_renamed: 重なった識別子を、字の上で一斉に新しい名（c0001…）に替え（sys_check_free_of_dictionary の rename）、
    そのあと値の位置にだけ元の字を戻す。識別子だけが替わり、値の文字列は元のまま。
  value_renamed と ident_renamed は yaml を読んで書き直す（yaml.safe_dump。コメントと書式は消える）。
  ident_renamed は、字の上で替えたあとに読んで書き直す。

判定（事前に決める）:
  前提: base の誤りが 0 で落ちない。n_collide が 1 以上（0 なら測る対象がないので判定しない）。
  h_identifier_apart_from_value_text: value_renamed と ident_renamed の両方で誤りが 0 で落ちなければ支持。
    どちらかで誤りが 1 以上か落ちれば反証（検査器が、値の文字列と識別子の字の一致に頼っている）。

開示:
  - v_spell の値は、結果のファイル（json）の鍵の綴り。値を替えると、領域の検査（ec）では結果のファイルと合わなくなる。
    この測りは型検査（tc）だけを見るので、ec での不一致は測りの外。
  - 識別子を字の上で替えると、表示語や文の中の英字も替わることがある（#1073 と同じ）。
  - 検査器のコードが識別子の字を名で持っていれば（#1073 の law_given の 5 法則など）、ident_renamed で誤りが出る。
    それは値の文字列の話ではないので、誤りの文を形でまとめて記録し、名で持つ語から来た誤りを分けて書く。
    判定は事前の文のまま（誤りが 1 以上なら反証）にし、分けた数を解釈に添える。
出力: results/sys_identifier_apart_from_value_text.json
使い方:
  python exp/experiments/sys_identifier_apart_from_value_text.py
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
OUT = RES / "sys_identifier_apart_from_value_text.json"
NAMED_IN_CODE = {"unique_names", "step", "frame", "halt", "no_confusion"}


def load_all(tree):
    return [(p, yaml.safe_load(p.read_text(encoding="utf-8"))) for p in cfd.system_files(tree)]


def walk_values(d, fn):
    """値の位置の文字列に fn を当てた写しを返す。"""
    def spell(v):
        if isinstance(v, str):
            return fn(v)
        if isinstance(v, list):
            return [fn(x) if isinstance(x, str) else x for x in v]
        return v

    def go(x):
        if isinstance(x, dict):
            y = {k: go(v) for k, v in x.items()}
            if y.get("is") in ("v_spell", "exp.v_spell") and "to" in y:
                y["to"] = spell(x["to"])
            if isinstance(x.get("val"), dict) and isinstance(x["val"].get("text"), str):
                y["val"] = {**y["val"], "text": fn(x["val"]["text"])}
            return y
        if isinstance(x, list):
            return [go(v) for v in x]
        return x
    return go(d)


def value_strings(d):
    seen = []
    walk_values(d, lambda s: seen.append(s) or s)
    return seen


def identifiers(d):
    if not isinstance(d, dict):
        return set()
    return set(d.get("nodes") or {}) | set(d.get("individuals") or {})


def rewrite(tree, fn):
    for p, d in load_all(tree):
        want = walk_values(d, fn)
        t = yaml.safe_dump(want, allow_unicode=True, sort_keys=False)
        assert yaml.safe_load(t) == want
        p.write_text(t, encoding="utf-8")


def full(r):
    if r.get("crashed"):
        return {"crashed": True, "stderr": r.get("stderr"), "n_errors": None, "errors": []}
    errs = r["errors"]
    return {"crashed": False, "n_errors": len(errs), "shapes": dict(Counter(cfd.shape(e["text"]) for e in errs)),
            "errors": [e["text"] for e in errs]}


def main():
    out = {}
    with tempfile.TemporaryDirectory() as td:
        trees = {}
        for side in ("base", "value_renamed", "ident_renamed"):
            trees[side] = Path(td) / side
            trees[side].mkdir()
            now.copy_now(trees[side])
        docs = load_all(trees["base"])
        ids = set().union(*(identifiers(d) for _, d in docs))
        vals = Counter(s for _, d in docs for s in value_strings(d))
        collide = sorted(s for s in vals if s in ids)
        cset = set(collide)
        rewrite(trees["value_renamed"], lambda s: s + "_v0" if s in cset else s)
        mapping = {s: f"c{i:04d}" for i, s in enumerate(collide, 1)}
        back = {v: k for k, v in mapping.items()}
        cfd.rename(trees["ident_renamed"], mapping)
        rewrite(trees["ident_renamed"], lambda s: back.get(s, s))
        for side, t in trees.items():
            out[side] = full(now.probe(t))
            print(side, "crashed" if out[side]["crashed"] else out[side]["n_errors"], flush=True)

    def broke(x):
        return out[x]["crashed"] or out[x]["n_errors"] > 0

    if broke("base") or not collide:
        verdict = "not_judged"
    else:
        verdict = "refute" if broke("value_renamed") or broke("ident_renamed") else "support"
    named_code = [e for e in out["ident_renamed"]["errors"] if any(f"c{collide.index(n) + 1:04d}" in e for n in NAMED_IN_CODE if n in cset)]
    summary = {"n_identifiers": len(ids), "n_value_strings": len(vals), "n_collide": len(collide),
               "n_collide_uses": sum(vals[s] for s in collide),
               "ident_errors_from_names_in_code": len(named_code),
               **{f"{x}_crashed": out[x]["crashed"] for x in out}, **{f"{x}_errors": out[x]["n_errors"] for x in out}}
    OUT.write_text(json.dumps({"summary": summary, "judgment": {"h_identifier_apart_from_value_text": verdict},
                               "collide": {s: vals[s] for s in collide}, "trees": out}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


if __name__ == "__main__":
    main()
