"""E74: モデルの書いた行が退けられる理由は、少数の法則に集まるか（h_rejection_by_few_laws、issue #706）。

仮説（exp.yaml）: v_depend(formalization_accuracy, syntax.laws)。

系列:
  E37（h_writing_depends_checker 反証）で、モデルの書いた行は、どの版の検査器でも同じ行が退けられた。
  E38 と、その今の木での検査（results/sys_error_kind_is_law_now.json、03f4d8d）で、誤りの 167/182 が法則を名指した
  （h_error_kind_is_law 支持）。そこで、退けられた行が少数の法則に集まるかを、記録済みの検査の出力から数える。
  モデルも検査器も走らせない。読むのは記録済みのファイルだけ。

材料: results/sys_error_kind_is_law_now.json の rows（59 行）。
  退けられた行 = errors を持ち、それが空でない行。検査器が落ちた行（crashed、9 行）は errors を持たず、受け付けた行（9 行）は errors が空。
  行は rows の並びの番号で区別する（key は出典ごとに重なることがある。例: admin が 2 行）。
  各行について、名指された法則の集合 laws(line) = {e.named | e in errors, e.named がある}。

量:
  N = 退けられた行の数。
  被覆: 法則の集合 S について、cover(S) = |{line | laws(line) ∩ S ≠ ∅}| / N。
    名指す法則を一つも持たない行（名指さない誤りだけの行）は、どの S でも覆われない。分母には入れる。
  k80 = 貪欲法（各段で、まだ覆っていない行をいちばん多く覆う法則を足す。同数は名前の辞書順）で cover ≥ 0.8 に届くまでに足した法則の数。
    届かなければ None。
  記録: 名指された法則の総数 L、法則ごとの行数、貪欲の各段の被覆、名指す法則を持たない行の数。

判定（事前登録）:
  前提: N ≥ 20。
  支持: k80 ≤ 3（三つ以下の法則で、退けられた行の 8 割を覆う）。
  反証: k80 ≥ 6、または k80 が None。
  その他: 判定しない。

開示（結果を見る前に分かっていること）:
  - 03f4d8d の commit のメッセージで、誤りの数で数えた法則ごとの件数（mod_fits_to 30、named_mod_share 22、mod_with_fits_from 14、
    narrow_from 14 など）と、名指さない誤り 15 を読んでいる。誤りの数で数えたもので、行ごとの被覆は数えていない。
  - 落ちなかった退けの行は 41、そのうち誤りがすべて法則に帰せる行は 26（同じ commit）。
  - 線 3 と 6 は、この数を読んだあとに決めた。

使い方:
  python e74_rejection_by_few_laws.py
  出力: results/e74_rejection_by_few_laws.json
"""
import json

from e1_context_injection import ROOT


def main():
    d = json.loads((ROOT / "results" / "sys_error_kind_is_law_now.json").read_text(encoding="utf-8"))
    rows = [(i, r) for i, r in enumerate(d["rows"]) if r.get("errors")]
    laws = {i: {e["named"] for e in r["errors"] if e.get("named")} for i, r in rows}
    n = len(rows)
    per_law = {}
    for k, s in laws.items():
        for x in s:
            per_law[x] = per_law.get(x, 0) + 1
    left = {k for k in laws}
    chosen, steps = [], []
    while True:
        covered = n - len(left)
        if n and covered / n >= 0.8:
            break
        best = max(sorted(per_law), key=lambda x: sum(1 for k in left if x in laws[k]), default=None)
        if best is None or not any(best in laws[k] for k in left):
            break
        chosen.append(best)
        left = {k for k in left if best not in laws[k]}
        steps.append({"law": best, "cover": (n - len(left)) / n})
    k80 = len(chosen) if n and (n - len(left)) / n >= 0.8 else None
    pre_ok = n >= 20
    if not pre_ok:
        v = "not_judged"
    elif k80 is not None and k80 <= 3:
        v = "supported"
    elif k80 is None or k80 >= 6:
        v = "refuted"
    else:
        v = "not_judged"
    out = {"n_rejected": n, "n_laws_named": len(per_law), "n_lines_without_named": sum(1 for s in laws.values() if not s),
           "lines_per_law": dict(sorted(per_law.items(), key=lambda kv: (-kv[1], kv[0]))),
           "greedy": steps, "k80": k80,
           "judgment": {"precondition": pre_ok, "rejection_by_few_laws": v}}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    (ROOT / "results" / "e74_rejection_by_few_laws.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
