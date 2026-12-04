"""Claude を被験者にして、E58 の三つの使い方と識別子の効果を測る（#1215）。

仮説（exp.yaml）:
  h_consistency_bound_by_apply_claude: Claude でも、当てはめ（apply）が一貫性を律速するか（ontology.v_rely(cross_usage_consistency, usage_apply)、model_claude に限る）。
  h_identifier_over_display_claude: Claude でも、識別子が一貫性を上げるか（v_raise(syntax.identifier, cross_usage_consistency)、model_claude に限る）。
  出どころ: 利用者の指摘「Claude は実験を定義できる程度には当てはめられているのに、Qwen が当てはめられないなら、その差分に結果が混ざっている」。

手順:
  題材: E58 と同じ。concepts_ja.json の G2c（24 概念）と definition_choice_ja.json の言い換え。条件は near（定義を直前に置く）だけ。
  使い方: apply・para・explain の三つ。文面は E58 と同じ関数で作る（question_text、INSTR_PARA、EXPLAIN、prefix_of）。
    recite は Claude の対数尤度が取れないので外す。
  呼び方: disp（表示語 L）と id1（L を識別子に置き換える。e_identifier_over_display_on_conflict の names(labels, 1) と同じ識別子）。
  順: 選択肢の順を入れ替えない（order 0）と入れ替える（order 1）の 2 通り。
  被験者: Claude Code の Agent ツールで起こす、会話の文脈を持たないサブエージェント（general-purpose）。
    (cond, usage, order) の組ごとに 1 体（2×3×2 = 12 体）。1 体に 24 問を渡す。
    渡す文: 「各問いは互いに独立。ツールを使わない。ファイルを読まない。各問いに番号（1 か 2）だけで答え、
    {"<問いの id>": "1" か "2", ...} の JSON だけを返す」と、24 問の本文。
    返した JSON を、そのまま results/e_claude_apply_bound/answers_<cond>_<usage>_<order>.json に書く。
  手順の段:
    --make  問いの本文を results/e_claude_apply_bound/prompts_<cond>_<usage>_<order>.json に書く（決定的）。
    --judge 答えを読み、量と判定を results/e_claude_apply_bound.json に書く。

量:
  hit[cond][u][c]: 概念 c・使い方 u で、2 通りの順のどちらでも正しい番号を答えたか（0/1）。
    Qwen の margin（2 回の平均 > 0）とは定義が違う。Qwen では片方の順だけ強く正しければ hit になりうるが、ここではなりえない。
  acc[cond][u] = mean_c hit。joint3[cond] = 三つとも hit の概念の割合。
  d(c) = joint3 の hit の id1 − disp。D = mean_c d(c)。
  p_D: d(c) の符号を概念ごとに入れ替える並べ替え（10000 回、Random(0)）で片側（大きい向き）。p = (#{stat ≥ obs} + 1) / 10001。
  記録だけ: Qwen 二つの E58 の near の結果から、recite を除いた三つの使い方での acc と joint3（margin > 0 で数える）。
  答えが "1" か "2" でない問いは、誤りとして数え、その数を記録する。

判定（事前に決める。disp で判定する）:
  h_consistency_bound_by_apply_claude:
    支持: acc_apply < 1 かつ acc_apply < min(acc_para, acc_explain)。
    反証: acc_apply == 1、または acc_apply > min(acc_para, acc_explain)。
    それ以外（acc_apply < 1 で、min と等しい）は mixed。
  h_identifier_over_display_claude:
    支持: D > 0 かつ p_D ≤ 0.1。
    反証: D ≤ 0。
    それ以外は mixed。

開示（結果を見る前に分かっていること）:
  - 題材を書き、正答を決めたのは Claude（このセッションと同じモデル）。サブエージェントは文脈を持たないが、同じモデルなので、
    書き手の判断と相関しうる。Claude の正答率が高いことは、この相関でも説明できる。
  - 1 体に 24 問をまとめて渡すので、ほかの概念の定義を見たうえで答える。使い方と順は体を分けるので、
    同じ概念の apply と para を同じ体が見ることはない。
  - Qwen の 4B（E58 の near）は apply 0.625、para 1.0、explain 1.0。Claude で apply が 1 に届けば、天井で識別子の効果は
    出ようがなく、h_identifier_over_display_claude は反証に落ちる。その場合の反証は「天井で差がない」の意味で読む。
  - 24 概念では検出力が低い。G2k の対照は置かない。
  - サブエージェントのモデルは指定しない（Agent ツールの既定）。どのモデルが答えたかは、セッションの記録で開示する。
書き足し（走らせる前。答えを見る前）:
  - 24 問の本文をこちらが Agent の指示に写すと、写し間違いが入りうる。そこで渡し方を次に変える。
    --make が、各組の指示と 24 問の本文を results/e_claude_apply_bound/batch_<nn>.txt に書く（nn は 01〜12。組との対応は
    batch_map.json）。ファイル名は組を表さない。サブエージェントには「このファイル一つだけを Read で読み、ほかのツールを使わず、
    ほかのファイルを読まず、中の指示に従って JSON だけを返す」と渡す。
  - order 0 では、正しい番号がどの問いでも 1 になる（order 1 では 2）。1 体が見る 24 問の正答の位置がそろっているので、
    位置の癖があれば、その体の全問に効く。2 通りの順の両方で正しいときだけ hit とするので、位置の癖だけで hit にはならない。
使い方:
  python exp/experiments/e_claude_apply_bound.py --make
  python exp/experiments/e_claude_apply_bound.py --judge
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_cross_usage_consistency as e58
from e1_context_injection import ROOT, question_text
from e_identifier_over_display_on_conflict import names

CONDS = ("disp", "id1")
USAGES = ("apply", "para", "explain")
ORDERS = (0, 1)
OUT = ROOT / "results" / "e_claude_apply_bound"
NPERM = 10000


def load():
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    items = [it for it in data["items"] if it["group"] == "G2c"]
    choice = json.loads((ROOT / "data" / "definition_choice_ja.json").read_text(encoding="utf-8"))["items"]
    return data["defs"], items, choice


def text_of(it, defs, pair, usage, swap):
    L = it["defs"][0]
    pre = e58.prefix_of("near", defs, L)
    if usage == "apply":
        body, c = question_text(it, swap)
        return pre + body, c
    if usage == "para":
        opts = [pair["project"], pair["ordinary"]]
        if swap:
            opts.reverse()
        return pre + f"{e58.INSTR_PARA.format(L=L)}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)
    opts = [f"「{L}」は{pair['project']}を指すから", f"「{L}」は{pair['ordinary']}を指すから"]
    if swap:
        opts.reverse()
    return pre + f"{e58.EXPLAIN.format(A=it['correct'])}\n{it['q']}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)


def batches():
    defs, items, choice = load()
    labels = [it["defs"][0] for it in items]
    X = names(labels, 1)
    out = {}
    for cond in CONDS:
        for u in USAGES:
            for o in ORDERS:
                rows = []
                for k, it in enumerate(items):
                    L = it["defs"][0]
                    t, c = text_of(it, defs, choice[L], u, bool(o))
                    if cond == "id1":
                        t = t.replace(L, X[L])
                    rows.append({"id": f"q{k:02d}", "label": L, "text": t, "correct": c})
                out[(cond, u, o)] = rows
    return out, labels


def make():
    OUT.mkdir(parents=True, exist_ok=True)
    b, _ = batches()
    head = ("以下の問いに答えてください。各問いは互いに独立です。各問いに、番号（1 か 2）だけで答えます。"
            "返答は {\"q00\": \"1\", ...} の形の JSON だけにしてください（説明は書かない）。\n\n")
    bmap = {}
    for k, ((cond, u, o), rows) in enumerate(b.items(), 1):
        (OUT / f"prompts_{cond}_{u}_{o}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        body = head + "\n\n".join(f"[{r['id']}]\n{r['text']}" for r in rows) + "\n"
        (OUT / f"batch_{k:02d}.txt").write_text(body, encoding="utf-8")
        bmap[f"{k:02d}"] = f"{cond}_{u}_{o}"
    (OUT / "batch_map.json").write_text(json.dumps(bmap, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(b), "batches")


def qwen_three(tag):
    r = json.loads((ROOT / "results" / f"e58_{tag}.json").read_text(encoding="utf-8"))["rows"]["near"]
    ks = sorted(r)
    hit = {u: [r[k][u] > 0 for k in ks] for u in USAGES}
    return {"acc": {u: sum(hit[u]) / len(ks) for u in USAGES},
            "joint3": sum(all(hit[u][i] for u in USAGES) for i in range(len(ks))) / len(ks)}


def judge():
    b, labels = batches()
    n = len(labels)
    hit, invalid = {}, 0
    for cond in CONDS:
        hit[cond] = {}
        for u in USAGES:
            ok = [True] * n
            for o in ORDERS:
                ans = json.loads((OUT / f"answers_{cond}_{u}_{o}.json").read_text(encoding="utf-8"))
                for i, row in enumerate(b[(cond, u, o)]):
                    a = str(ans.get(row["id"], "")).strip()
                    if a not in ("1", "2"):
                        invalid += 1
                    ok[i] = ok[i] and a == str(row["correct"])
            hit[cond][u] = ok
    summ = {}
    for cond in CONDS:
        j = [all(hit[cond][u][i] for u in USAGES) for i in range(n)]
        summ[cond] = {"acc": {u: sum(hit[cond][u]) / n for u in USAGES}, "joint3": sum(j) / n, "hit_joint3": j}
    d = [int(summ["id1"]["hit_joint3"][i]) - int(summ["disp"]["hit_joint3"][i]) for i in range(n)]
    D = sum(d) / n
    rng = random.Random(0)
    ge = sum(sum(x if rng.random() < 0.5 else -x for x in d) / n >= D - 1e-12 for _ in range(NPERM))
    p = (ge + 1) / (NPERM + 1)
    a = summ["disp"]["acc"]
    m = min(a["para"], a["explain"])
    if a["apply"] < 1 and a["apply"] < m:
        v1 = "supported"
    elif a["apply"] == 1 or a["apply"] > m:
        v1 = "refuted"
    else:
        v1 = "mixed"
    v2 = "supported" if (D > 0 and p <= 0.1) else ("refuted" if D <= 0 else "mixed")
    flat = {}
    for cond in CONDS:
        for u in USAGES:
            flat[f"acc_{u}_{cond}"] = summ[cond]["acc"][u]
        flat[f"joint3_{cond}"] = summ[cond]["joint3"]
    flat.update({"D": D, "p_D": p, "invalid": float(invalid)})
    for t, m in (("Qwen2.5-1.5B-Instruct", "M1"), ("Qwen3-4B", "M2")):
        q = qwen_three(t)
        flat[f"acc_apply_{m}"] = q["acc"]["apply"]
        flat[f"joint3_{m}"] = q["joint3"]
    res = {"rows": {"summary": flat}, "labels": labels, "summary": summ, "D": D, "p_D": p, "invalid": invalid,
           "qwen_three": {t: qwen_three(t) for t in ("Qwen2.5-1.5B-Instruct", "Qwen3-4B")},
           "judgment": {"h_consistency_bound_by_apply_claude": v1, "h_identifier_over_display_claude": v2}}
    (ROOT / "results" / "e_claude_apply_bound.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for cond in CONDS:
        print(cond, summ[cond]["acc"], "joint3", summ[cond]["joint3"])
    print("D", D, "p", p, "invalid", invalid)
    print(res["qwen_three"])
    print(res["judgment"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", action="store_true")
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.make:
        make()
    if args.judge:
        judge()


if __name__ == "__main__":
    main()
