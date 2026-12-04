"""h_identifier_over_display_on_conflict（#1186）: 再定義が元の意味と衝突する概念は、識別子で呼ぶほうが使い方をまたいでそろうか。

仮説（exp.yaml）: v_raise(syntax.identifier, cross_usage_consistency)
  出どころ: #1184（#945）の判定の外の手がかり。G2c・near で、識別子だけ（seed 0）が表示語だけより両モデルで高かった
  （M1 0.500 対 0.458、M2 0.792 対 0.708）。差は 1〜2 概念分で、検定していない。
  読み: 表示語は元の意味を連れてくる。定義が元の意味と衝突するときは、それが定義への従い方を乱す。
  意味のない識別子は元の意味を連れてこないので、衝突する概念ではそろいやすい。衝突しない概念では、この差は出ない（か逆）。

手順（#1184 の e_identifier_display_prosody.py の disp と id をそのまま使う。違いは次の三つ）:
  1. 識別子の引き方: 同じ音節表から 3 音節を、seed 1・2・3 の random.Random で概念ごとに引く（3 通り）。
     seed 0 は仮説を生んだ観察に使ったので、使わない（確かめを、仮説の出どころと別の引きで行う）。
  2. 対照: concepts_ja.json の G2k（同じ 24 概念で、設問の答えが定義と元の意味で一致する）を同じ条件で測る。
  3. 使い方のうち para（定義の言い換えの二択）と recite（定義の暗唱）は設問に依らず概念だけで決まるので、
     G2c で測った値を G2k にもそのまま使う。G2k で測り直すのは apply（設問）と explain（答えの理由）だけ。
  条件（どれも near）: disp（表示語 L で呼ぶ）、id1・id2・id3（L を識別子 X_s に置き換える。s は seed）。
  置き換えは #1184 と同じく、モデルに渡す文字列のすべてと、採点する答えの側（recite の二つの文）に入れる。
  モデル: M1 = Qwen/Qwen2.5-1.5B-Instruct（float32）、M2 = Qwen/Qwen3-4B（bfloat16）。学習しない。重みはローカルのキャッシュから。
  途中保存: (group, cond) の組ごとに results/e_identifier_over_display_on_conflict_<model>.partial.json に書き、
  再開のときは済んだ組を飛ばす。終わったら本ファイルに書き、partial を消す。

量（モデルごと）:
  hit_g[cond][c]: 群 g・条件 cond で、概念 c の四つの使い方がそろって margin > 0 か（0/1）。
  d_g(c) = mean_s hit_g[id_s][c] − hit_g[disp][c]（識別子が表示語よりそろう度合い。−1〜1）。
  D_g = mean_c d_g(c)。I = D_G2c − D_G2k（衝突する概念でだけ識別子が効くか）。
  p_D: d_G2c(c) の符号を概念ごとに入れ替える並べ替え（10000 回、Random(0)）で、片側（大きい向き）の p。
       p = (#{stat ≥ obs} + 1) / (10000 + 1)。
  p_I: d_G2c(c) − d_G2k(c) で同じく求める（記録だけ。判定には使わない）。

判定（事前に決める）:
  支持: 両方のモデルで、D_G2c > 0 かつ p_D ≤ 0.1、かつ I > 0。
  反証: 両方のモデルで、D_G2c ≤ 0。
  それ以外は mixed。
  記録だけ: 群・条件ごとの joint と acc、disp の G2c の joint と E58 の near の差（再現の確かめ）、p_I。

開示（結果を見る前に分かっていること）:
  - E58 の near の G2c の joint は M1 0.458・M2 0.708。#1184 の seed 0 の識別子は M1 0.500・M2 0.792。
  - G2k の disp は、E58 では測っていない（E58 は G2c だけ）。
  - para と recite を群で共有するので、G2c と G2k の差は apply と explain の差だけから出る。
  - 24 概念では検出力が低い。識別子を 3 通り引くのは、特定の識別子の偶然を均すためで、概念の数は増えない。
    閾を 0.1 にしたのはそのため。
  - 識別子は 3 音節のローマ字で、トークンへの切れ方が識別子ごとに違う。その違いも 3 通りで均すだけで、統制はしない。
使い方:
  python exp/experiments/e_identifier_over_display_on_conflict.py --model Qwen/Qwen2.5-1.5B-Instruct
  python exp/experiments/e_identifier_over_display_on_conflict.py --model Qwen/Qwen3-4B --dtype bfloat16
  python exp/experiments/e_identifier_over_display_on_conflict.py --judge
  出力: results/e_identifier_over_display_on_conflict_<model>.json（モデルごと）、results/e_identifier_over_display_on_conflict.json（判定）
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_cross_usage_consistency as e58
from e1_context_injection import ROOT, Runner, question_text

SEEDS = (1, 2, 3)
CONDS = ("disp",) + tuple(f"id{s}" for s in SEEDS)
GROUPS = ("G2c", "G2k")
MODELS = ("Qwen2.5-1.5B-Instruct", "Qwen3-4B")
SYL = ["ka", "ki", "ku", "ke", "ko", "sa", "shi", "su", "se", "so", "ta", "te", "to", "na", "ni", "nu", "ne",
       "no", "ha", "hi", "fu", "he", "ho", "ma", "mi", "mu", "me", "mo", "ra", "ri", "ru", "re", "ro"]
E58_NEAR = {"Qwen2.5-1.5B-Instruct": 0.4583333333333333, "Qwen3-4B": 0.7083333333333334}
NPERM = 10000


def names(labels, seed):
    rng = random.Random(seed)
    used, out = set(), {}
    for L in labels:
        while True:
            w = "".join(rng.choice(SYL) for _ in range(3))
            if w not in used:
                used.add(w)
                out[L] = w
                break
    return out


class Swap:
    def __init__(self, r, sub):
        self.r, self.sub = r, sub
        self.tok, self.model = r.tok, r.model

    def render(self, system, user):
        return self.r.render(system, self.sub(user))

    def logits_12(self, text, cache=None):
        return self.r.logits_12(text, cache)


def measure(r, it, defs, pair, to, shared=None):
    L = it["defs"][0]
    sub = (lambda s: s) if to == L else (lambda s: s.replace(L, to))
    rr = Swap(r, sub)
    pre = e58.prefix_of("near", defs, L)

    def apply_user(swap):
        body, c = question_text(it, swap)
        return pre + body, c

    def para_user(swap):
        opts = [pair["project"], pair["ordinary"]]
        if swap:
            opts.reverse()
        return pre + f"{e58.INSTR_PARA.format(L=L)}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)

    def explain_user(swap):
        opts = [f"「{L}」は{pair['project']}を指すから", f"「{L}」は{pair['ordinary']}を指すから"]
        if swap:
            opts.reverse()
        return pre + f"{e58.EXPLAIN.format(A=it['correct'])}\n{it['q']}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)

    out = {"apply": e58.two_choice(rr, apply_user), "explain": e58.two_choice(rr, explain_user)}
    if shared is None:
        prompt = rr.render(None, pre + e58.RECITE_Q.format(L=L))
        out["para"] = e58.two_choice(rr, para_user)
        out["recite"] = (e58.nll(r, prompt, sub(f"「{L}」は{pair['ordinary']}を指す。"))
                         - e58.nll(r, prompt, sub(f"「{L}」は{pair['project']}を指す。")))
    else:
        out["para"], out["recite"] = shared["para"], shared["recite"]
    return {u: out[u] for u in e58.USAGES}


def run(args):
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    defs = data["defs"]
    items = {g: [it for it in data["items"] if it["group"] == g] for g in GROUPS}
    assert [it["defs"][0] for it in items["G2c"]] == [it["defs"][0] for it in items["G2k"]]
    choice = json.loads((ROOT / "data" / "definition_choice_ja.json").read_text(encoding="utf-8"))["items"]
    labels = [it["defs"][0] for it in items["G2c"]]
    X = {f"id{s}": names(labels, s) for s in SEEDS}
    tag = args.model.split("/")[-1]
    out = ROOT / "results" / f"e_identifier_over_display_on_conflict_{tag}.json"
    part = out.with_suffix(".partial.json")
    res = json.loads(part.read_text(encoding="utf-8")) if part.exists() else \
        {"model": args.model, "dtype": args.dtype, "names": X, "rows": {g: {} for g in GROUPS}, "summary": {g: {} for g in GROUPS}}
    r = Runner(args.model, args.dtype)
    for g in GROUPS:
        for cond in CONDS:
            if cond in res["rows"][g]:
                continue
            rows = {}
            for it in items[g]:
                L = it["defs"][0]
                to = L if cond == "disp" else X[cond][L]
                shared = res["rows"]["G2c"][cond][L] if g == "G2k" else None
                rows[L] = measure(r, it, defs, choice[L], to, shared)
                print(g, cond, L, {u: round(v, 3) for u, v in rows[L].items()}, flush=True)
            res["rows"][g][cond] = rows
            res["summary"][g][cond] = e58.summarize(rows)
            part.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    part.unlink()
    print({g: {c: res["summary"][g][c]["joint"] for c in CONDS} for g in GROUPS})


def signflip_p(d):
    obs = sum(d) / len(d)
    rng = random.Random(0)
    ge = 0
    for _ in range(NPERM):
        s = sum(x if rng.random() < 0.5 else -x for x in d) / len(d)
        ge += s >= obs - 1e-12
    return (ge + 1) / (NPERM + 1)


def judge():
    per = {}
    for m in MODELS:
        res = json.loads((ROOT / "results" / f"e_identifier_over_display_on_conflict_{m}.json").read_text(encoding="utf-8"))
        keys = sorted(res["rows"]["G2c"]["disp"])
        hit = {g: {c: [int(all(res["rows"][g][c][k][u] > 0 for u in e58.USAGES)) for k in keys] for c in CONDS}
               for g in GROUPS}
        d = {g: [sum(hit[g][f"id{s}"][i] for s in SEEDS) / len(SEEDS) - hit[g]["disp"][i] for i in range(len(keys))]
             for g in GROUPS}
        D = {g: sum(d[g]) / len(keys) for g in GROUPS}
        diff = [a - b for a, b in zip(d["G2c"], d["G2k"])]
        per[m] = {"joint": {g: {c: res["summary"][g][c]["joint"] for c in CONDS} for g in GROUPS},
                  "acc": {g: {c: res["summary"][g][c]["acc"] for c in CONDS} for g in GROUPS},
                  "D_G2c": D["G2c"], "D_G2k": D["G2k"], "I": D["G2c"] - D["G2k"],
                  "p_D": signflip_p(d["G2c"]), "p_I": signflip_p(diff),
                  "disp_minus_e58": res["summary"]["G2c"]["disp"]["joint"] - E58_NEAR[m]}
    sup = all(v["D_G2c"] > 0 and v["p_D"] <= 0.1 and v["I"] > 0 for v in per.values())
    ref = all(v["D_G2c"] <= 0 for v in per.values())
    verdict = "support" if sup else "refute" if ref else "mixed"
    summary = {}
    for m, tag in zip(MODELS, ("M1", "M2")):
        v = per[m]
        for g in GROUPS:
            for c in CONDS:
                summary[f"joint_{g}_{c}_{tag}"] = v["joint"][g][c]
        for k in ("D_G2c", "D_G2k", "I", "p_D", "p_I", "disp_minus_e58"):
            summary[f"{k}_{tag}"] = v[k]
    summary["verdict_support"] = int(sup)
    summary["verdict_refute"] = int(ref)
    out = {"rows": {"summary": summary}, "per_model": per, "verdict": verdict}
    (ROOT / "results" / "e_identifier_over_display_on_conflict.json").write_text(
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
