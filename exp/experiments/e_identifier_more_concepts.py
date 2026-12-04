"""b_identifier_raises_consistency_more_concepts: 衝突の限定を外し、概念を増やしても、識別子で呼ぶほうが使い方をまたいでそろうか。

確かめる仮説（exp.yaml）: h_identifier_over_display_on_conflict = v_raise(syntax.identifier, cross_usage_consistency)。
  #1187 は G2c・G2k の 24 概念で mixed（識別子だけは表示語だけより、両モデル・両群で一貫が高い。D>0 が 4 組とも。
  ただし p_D と「衝突でだけ効くか」の I が両モデルでそろわなかった）。式そのものは衝突に限らないので、
  衝突しない別の概念で、識別子が表示語より一貫を上げるかを確かめる。

題材: concepts_ja.json の G1（一般語の類義語・同音語、19 設問）と G3（名前から中身が分からない兄弟概念、8 設問）。
  どちらも、設問の二択の選択肢がそのまま概念の名で、二つとも定義文（defs）を持つ。単位は設問（27）。
  設問ごとに、正答の概念を C、誤答の概念を W とする。
  G4（4 設問）は使わない。誤答の旧語（会員など）に定義文がなく、言い換え（para）と暗唱（recite）の対が作れない。
  G2c・G2k は #1187 で測った。ここでは測り直さない。

名の置き換え（#1187 との違い）:
  #1187 は、モデルに渡す文字列のすべてで表示語を識別子に置き換えた。ここでは定義文の本文に別の概念の名が
  ふつうの語として出る（例: 適用の定義の「対象」）ので、全体の置き換えはしない。名が名として出る場所だけを
  nm(x) で組み立てる: 定義の見出し（「x：」）、二択の選択肢、「「x」」の引用。定義の本文と設問の本文は変えない。

条件（どれも near: 使い方の設問の直前に「次の定義に従うこと。」と、その設問の defs のすべての定義文を置く）:
  disp: 表示語で呼ぶ。id1・id2・id3: 識別子で呼ぶ。識別子は #1187 と同じ音節表から 3 音節を、
  seed 1・2・3 の random.Random で、27 概念の名を辞書順に並べた順に引く（#1187 の names と同じ関数）。

使い方（設問ごとに 4 つ。margin > 0 を「定義に従った」とする）:
  apply    E1 の穴埋めの二択（選択肢 nm(C) と nm(W)。順を入れ替えた 2 回の平均）
  para     「「nm(C)」の定義として正しいほうを選び…」。選択肢は C の本文と W の本文（2 回の平均）
  explain  「次の問いの答えは「nm(C)」です。そう判断する理由…」。選択肢は
           「「nm(C)」は「C の本文（句点を除く）」を指すから」と、W の本文で同じもの（2 回の平均）
  recite   「「nm(C)」の定義を一文で答えてください。」への応答として、
           「「nm(C)」は<W の本文>」と「「nm(C)」は<C の本文>」の 1 トークンあたりの負の対数尤度の差
  モデル: M1 = Qwen/Qwen2.5-1.5B-Instruct（float32）、M2 = Qwen/Qwen3-4B（bfloat16）。学習しない。重みはローカルのキャッシュから。
  途中保存: 条件ごとに results/e_identifier_more_concepts_<model>.partial.json に書き、再開では済んだ条件を飛ばす。

量（モデルごと）:
  hit[cond][i]: 設問 i で四つの使い方がそろって margin > 0 か。
  d(i) = mean_s hit[id_s][i] − hit[disp][i]。D = mean_i d(i)。
  p_D: d(i) の符号を入れ替える並べ替え（10000 回、Random(0)）で片側（大きい向き）の p。#1187 と同じ式。

判定（事前に決める）:
  支持: 両方のモデルで D > 0 かつ p_D ≤ 0.1。
  反証: 両方のモデルで D ≤ 0。
  それ以外は mixed。
  記録だけ: 群（G1・G3）ごとの D、条件ごとの joint と acc、
    #1187 の記録済みの結果ファイル（e_identifier_over_display_on_conflict_<model>.json）から G2c の d を読み、
    ここの 27 と合わせた 51 の D_pool と p_pool（読むだけ。#1187 は走らせ直さない）。

開示（結果を見る前に分かっていること）:
  - G1 の 19 設問は 9 組の名のまわりで、同じ概念が二つ以上の設問で C になる（制作・製作など）。設問は独立でない。
  - G1 の定義は一般の正用法なので、表示語が元の意味を連れてきても定義と衝突しない。表示語が助けになる見込みもある。
    そのときは D ≤ 0 に傾く。G3 の名は中身を示さないので、表示語の利点は小さい見込み。
  - 識別子は 3 音節のローマ字で、トークンへの切れ方は統制しない（3 通りで均すだけ）。
  - explain と recite の文の形（「〜を指すから」「は〜こと。」）は、この題材のために決めた 1 通りだけ。
使い方:
  python exp/experiments/e_identifier_more_concepts.py --model Qwen/Qwen2.5-1.5B-Instruct
  python exp/experiments/e_identifier_more_concepts.py --model Qwen/Qwen3-4B --dtype bfloat16
  python exp/experiments/e_identifier_more_concepts.py --judge
  出力: results/e_identifier_more_concepts_<model>.json（モデルごと）、results/e_identifier_more_concepts.json（判定）
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_cross_usage_consistency as e58
from e1_context_injection import INSTRUCTION, ROOT, Runner
from e_identifier_over_display_on_conflict import NPERM, SEEDS, names, signflip_p

CONDS = ("disp",) + tuple(f"id{s}" for s in SEEDS)
GROUPS = ("G1", "G3")
MODELS = ("Qwen2.5-1.5B-Instruct", "Qwen3-4B")


def body(defs, x):
    head, text = defs[x].split("：", 1)
    assert head == x
    return text


def measure(r, it, defs, nm):
    C, W = it["correct"], it["wrong"]
    pre = "次の定義に従うこと。\n" + "\n".join(f"{nm(x)}：{body(defs, x)}" for x in it["defs"]) + "\n\n"
    bc, bw = body(defs, C), body(defs, W)

    def two(user_of):
        return e58.two_choice(r, user_of)

    def apply_user(swap):
        opts = [nm(C), nm(W)]
        if swap:
            opts.reverse()
        return pre + f"{INSTRUCTION[it['type']]}\n{it['q']}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)

    def para_user(swap):
        opts = [bc, bw]
        if swap:
            opts.reverse()
        return pre + f"{e58.INSTR_PARA.format(L=nm(C))}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)

    def explain_user(swap):
        opts = [f"「{nm(C)}」は「{bc.rstrip('。')}」を指すから", f"「{nm(C)}」は「{bw.rstrip('。')}」を指すから"]
        if swap:
            opts.reverse()
        return pre + f"{e58.EXPLAIN.format(A=nm(C))}\n{it['q']}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)

    prompt = r.render(None, pre + e58.RECITE_Q.format(L=nm(C)))
    recite = e58.nll(r, prompt, f"「{nm(C)}」は{bw}") - e58.nll(r, prompt, f"「{nm(C)}」は{bc}")
    return {"apply": two(apply_user), "para": two(para_user), "explain": two(explain_user), "recite": recite}


def load():
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    items = [it for it in data["items"] if it["group"] in GROUPS]
    labels = sorted({x for it in items for x in it["defs"]})
    return data["defs"], items, labels


def run(args):
    defs, items, labels = load()
    X = {f"id{s}": names(labels, s) for s in SEEDS}
    tag = args.model.split("/")[-1]
    out = ROOT / "results" / f"e_identifier_more_concepts_{tag}.json"
    part = out.with_suffix(".partial.json")
    res = json.loads(part.read_text(encoding="utf-8")) if part.exists() else \
        {"model": args.model, "dtype": args.dtype, "names": X, "rows": {}, "summary": {}}
    r = Runner(args.model, args.dtype)
    for cond in CONDS:
        if cond in res["rows"]:
            continue
        nm = (lambda x: x) if cond == "disp" else (lambda x, m=X[cond]: m[x])
        rows = {}
        for it in items:
            rows[it["id"]] = measure(r, it, defs, nm)
            print(cond, it["id"], {u: round(v, 3) for u, v in rows[it["id"]].items()}, flush=True)
        res["rows"][cond] = rows
        res["summary"][cond] = e58.summarize(rows)
        part.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    part.unlink()
    print({c: res["summary"][c]["joint"] for c in CONDS})


def d_of(rows, keys):
    hit = {c: [int(all(rows[c][k][u] > 0 for u in e58.USAGES)) for k in keys] for c in CONDS}
    return [sum(hit[f"id{s}"][i] for s in SEEDS) / len(SEEDS) - hit["disp"][i] for i in range(len(keys))]


def judge():
    per = {}
    for m in MODELS:
        res = json.loads((ROOT / "results" / f"e_identifier_more_concepts_{m}.json").read_text(encoding="utf-8"))
        keys = sorted(res["rows"]["disp"])
        d = d_of(res["rows"], keys)
        dg = {g: [x for k, x in zip(keys, d) if k.startswith(g + "-")] for g in GROUPS}
        old = json.loads((ROOT / "results" / f"e_identifier_over_display_on_conflict_{m}.json").read_text(encoding="utf-8"))
        okeys = sorted(old["rows"]["G2c"]["disp"])
        d2c = d_of(old["rows"]["G2c"], okeys)
        pool = d + d2c
        per[m] = {"joint": {c: res["summary"][c]["joint"] for c in CONDS},
                  "acc": {c: res["summary"][c]["acc"] for c in CONDS},
                  "n": len(keys), "D": sum(d) / len(d), "p_D": signflip_p(d),
                  "D_G1": sum(dg["G1"]) / len(dg["G1"]), "D_G3": sum(dg["G3"]) / len(dg["G3"]),
                  "D_pool": sum(pool) / len(pool), "p_pool": signflip_p(pool), "n_pool": len(pool)}
    sup = all(v["D"] > 0 and v["p_D"] <= 0.1 for v in per.values())
    ref = all(v["D"] <= 0 for v in per.values())
    verdict = "support" if sup else "refute" if ref else "mixed"
    summary = {}
    for m, tag in zip(MODELS, ("M1", "M2")):
        v = per[m]
        for c in CONDS:
            summary[f"joint_{c}_{tag}"] = v["joint"][c]
        for k in ("D", "p_D", "D_G1", "D_G3", "D_pool", "p_pool"):
            summary[f"{k}_{tag}"] = v[k]
    summary["verdict_support"] = int(sup)
    summary["verdict_refute"] = int(ref)
    out = {"rows": {"summary": summary}, "per_model": per, "verdict": verdict}
    (ROOT / "results" / "e_identifier_more_concepts.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(verdict)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--dtype", default="float32")
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.judge:
        judge()
    else:
        run(args)


if __name__ == "__main__":
    main()
