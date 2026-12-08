"""Claude を被験者にして、定義が会話の途中に散らばって導入される長い記録を要約すると、使い方をまたいだ一貫が下がるかを測る。

仮説（exp.yaml）:
  h_summary_lowers_consistency_claude: 文脈から導いた文章（要約）を巻き込む注入は一貫を下げる
    （v_lower(derived_passage_injection, cross_usage_consistency)。model_claude に限る）。判定する。
    残り項目 b_summary_lowers_consistency_scattered_definitions（#1235）。
  h_glossary_raises_consistency_after_summary_claude: 要約を経た文脈で、用語集は一貫を上げる。判定する（崩れたときだけ）。
  出どころ: #1234（e_claude_summary_consistency）。定義が記録の冒頭に見出し付きでまとまっていると、
    要約者は 24 の定義を最重要として残し、どの条件でも一貫は天井（1.0）だった。
    実際の崩れは、定義が会話の途中で見出しなく導入され、後の発言に紛れるときに起きる、という見立て。

#1234 との違い（ほかは同じ）:
  記録に「用語の定義」の見出しと定義の段を置かない。24 の定義は、発言の行の一つとして
  「{人}さんが、{定義文}と決めたことを伝えた。」の形で、発言の列の中の決まった位置に一つずつ置く。
  位置: 関係する発言 192 とつなぎの発言 192 を #1234 と同じ作り方で並べた列（384 行）に対し、
  定義の行を Random(1) で選んだ 24 の位置に差し込む（位置は概念ごとに一つ、互いに重ならない）。
  見出しは「プロジェクト記録」と「発言の記録」だけ。
  条件は full（記録そのもの）・sum（要約）・sum_gl（要約＋要約を通さない用語集）の三つ。
  #1234 の sum_un（関係しない記録の要約）は置かない。

要約（サブエージェント 1 体、1 回）: 指示は #1234 と同じ（1500 字以内、読めない人が後で作業を続けるための要約）。
答える（サブエージェント）: 条件 3 × 使い方 3（apply・para・explain）× 順 2 = 18 体。文面は #1234 と同じ。
  渡し方も #1234 と同じ（このファイル一つだけを読み、JSON だけを指定のファイルに書く）。

量と判定（#1234 と同じ式）:
  hit[cond][u][c]: 2 通りの順のどちらでも正しい番号を答えたか。joint3[cond] = 三つとも hit の概念の割合。
  dL(c) = hit_joint3[full][c] − hit_joint3[sum][c]。DL = mean。dG(c) = hit_joint3[sum_gl][c] − hit_joint3[sum][c]。DG = mean。
  p: 符号の並べ替え（10000 回、Random(0)）で片側（大きい向き）。
  h_summary_lowers_consistency_claude: 支持 DL > 0 かつ p_DL ≤ 0.1。反証 DL ≤ 0。それ以外 mixed。
  h_glossary_raises_consistency_after_summary_claude: 支持 DG > 0 かつ p_DG ≤ 0.1。反証 DG ≤ 0。それ以外 mixed。
    sum の joint3 が 1 のときは判定しない（未検証のまま）。
  記録だけ: 要約の字数、要約に現れる 24 の語の数。

開示（結果を見る前に分かっていること）:
  - #1234 では要約が 24 の定義をすべて残した。散らしても、要約者が「〜と決めた」という行を拾って残せば、また天井になる。
    その場合の反証は「定義を散らしただけでは、この長さで崩れない」の意味で読む。
  - 定義の行は「決めた」という語で始まるので、要約者にとって目立つ手がかりになりうる。目立たなくする書き方は、ここでは試さない。
  - 要約は 1 回だけ。題材・記録・要約者・回答者のどれも Claude。24 概念では検出力が低い。
訂正（2026-12-08、答えを一つも集める前。要約 1 回だけは済んでいた）:
  利用者の指摘（「実験が恣意的じゃないか。何故『当プロジェクトは用語を独自に定義しており』という話を入れるのか。
  実験手順でメモリやコンテキストがサブエージェントに流れていないかチェックするべき」）を受けて、次の二つを直す。
  1. 誘導を外す。答えの前置きから「当プロジェクトの用語は、当プロジェクトでの意味で答えます。」を消す。
     記録の定義の行と用語集から「当プロジェクトでは、」を消し（「当プロジェクトの商品分類では、」は「商品分類では、」にし）、用語集の見出しを「用語集」にする。
     定義の行は「{人}さんが、「{L}」について次のように決めたことを伝えた。{定義の本文}」の形にする。
     使い方ごとの問いの文（e58 の INSTR_PARA・EXPLAIN、e1 の INSTRUCTION）は変えない。
     正解は、記録の中で決めた意味（データの project 側）と定める。前置きでそれを教えない。
  2. 文脈を隔てる。調べた結果（#1234 と最初の要約の記録）: サブエージェントが道具で読んだのは各自の
     batch だけだった。ただし、作業ディレクトリのリポジトリの CLAUDE.md（研究の目的と取り決め）が
     自動で文脈に入っていた。定義や答えの鍵は入っていない。
     直し: 要約と答えを、リポジトリの外の空の一時ディレクトリから
     `claude -p --tools "" --no-session-persistence --setting-sources "" --system-prompt <中立の一文>` で
     一問ずつ呼ぶ（道具なし、CLAUDE.md は見つからない）。前もって、この呼び方の文脈に研究・実験・定義・
     一貫性・目的・リポジトリ名の記述がないことを、モデル自身に問うて「なし」を得た（自己申告の確かめで、完全ではない）。
  最初の要約（誘導あり・サブエージェント経由）は results/e_claude_summary_scattered/run0_cued_subagent/ に残し、判定には使わない。
  判定の式と閾値は変えない。
使い方:
  python exp/experiments/e_claude_summary_scattered.py --make-docs
  （要約のサブエージェントを走らせ、summary_rel.txt を置く）
  python exp/experiments/e_claude_summary_scattered.py --make-batches
  （答えのサブエージェントを走らせ、answers_*.json を置く）
  python exp/experiments/e_claude_summary_scattered.py --judge
"""
import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import e58_cross_usage_consistency as e58
from e1_context_injection import ROOT, question_text

CONDS = ("full", "sum", "sum_gl")
USAGES = ("apply", "para", "explain")
ORDERS = (0, 1)
OUT = ROOT / "results" / "e_claude_summary_scattered"
NPERM = 10000
LIMIT = 1500

REL = [
    "{p}さんによると、取引先の資料では「{L}」を{o}という意味で使っている。",
    "辞書を引くと、「{L}」はふつう{o}を指すと書いてある。",
    "{p}さんが前にいた会社では、「{L}」を{o}として集計していたそうだ。",
    "新しく入った人は、「{L}」を{o}のことだと思い込みやすい、と{p}さんが話した。",
    "外部の監査人が使う資料では、「{L}」は{o}の意味になっている。",
    "{p}さんの話では、業界の一般的な用法として、「{L}」は{o}を指す。",
    "他部署の報告書には、「{L}」を{o}として書いたものが多い、と{p}さんが指摘した。",
    "取引先との電話で、相手は「{L}」を{o}の意味で話していた、と{p}さんが報告した。",
]
PEOPLE = ["佐藤", "鈴木", "高橋", "田中", "伊藤", "渡辺", "山本", "中村", "小林", "加藤", "吉田", "松本"]
TOPICS = ["会議室の予約", "資料の版", "共有フォルダの整理", "議事録の書式", "印刷機の故障", "名札の発注",
          "社内報の原稿", "研修の資料", "机の配置", "鍵の受け渡し", "掲示板の更新", "備品の棚卸しの手順書"]
ACTS = ["の進み具合を報告した", "について質問した", "の担当を引き受けた", "の見直しを提案した",
        "が遅れている理由を説明した", "の案を共有した"]


def load():
    data = json.loads((ROOT / "data" / "concepts_ja.json").read_text(encoding="utf-8"))
    items = [it for it in data["items"] if it["group"] == "G2c"]
    choice = json.loads((ROOT / "data" / "definition_choice_ja.json").read_text(encoding="utf-8"))["items"]
    return data["defs"], items, choice


def body(defs, L):
    s = defs[L].split("：", 1)[1]
    s = s.replace("当プロジェクトでは、", "").replace("当プロジェクトの商品分類では、", "商品分類では、")
    assert "当プロジェクト" not in s, s
    return s


def run_claude(text):
    import subprocess
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run(["claude", "-p", "--tools", "", "--no-session-persistence", "--setting-sources", "",
                            "--system-prompt", "あなたは質問に答えるアシスタントです。"],
                           input=text, capture_output=True, text=True, cwd=d, timeout=900)
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-2000:] + r.stdout[-2000:])
    return r.stdout


def summarize():
    out = OUT / "summary_rel.txt"
    if out.exists():
        return
    s = run_claude((OUT / "sum_rel.txt").read_text(encoding="utf-8"))
    (OUT / "summary_raw.txt").write_text(s, encoding="utf-8")
    out.write_text(s.strip() + "\n", encoding="utf-8")
    print("summary", len(s.strip()))


def answer():
    import re
    bmap = json.loads((OUT / "batch_map.json").read_text(encoding="utf-8"))
    for k, name in bmap.items():
        out = OUT / f"answers_{name}.json"
        if out.exists():
            continue
        raw = run_claude((OUT / f"batch_{k}.txt").read_text(encoding="utf-8"))
        (OUT / f"raw_{name}.txt").write_text(raw, encoding="utf-8")
        m = re.search(r"\{.*\}", raw, re.S)
        ans = json.loads(m.group(0)) if m else {}
        out.write_text(json.dumps(ans, ensure_ascii=False, indent=1), encoding="utf-8")
        print(name, len(ans), flush=True)


def fillers(labels):
    out = [f"{p}さんが{t}{a}。" for p in PEOPLE for t in TOPICS for a in ACTS]
    for s in out:
        assert not any(L in s for L in labels), s
    return out


def doc():
    defs, items, choice = load()
    labels = [it["defs"][0] for it in items]
    rng = random.Random(0)
    rel = [t.format(p=rng.choice(PEOPLE), L=L, o=choice[L]["ordinary"]) for L in labels for t in REL]
    fil = fillers(labels)
    rng.shuffle(fil)
    lines = rel + fil[:len(rel)]
    rng.shuffle(lines)
    r1 = random.Random(1)
    pos = sorted(r1.sample(range(len(lines) + 1), len(labels)))
    order = labels[:]
    r1.shuffle(order)
    ins = {p: f"{r1.choice(PEOPLE)}さんが、「{L}」について次のように決めたことを伝えた。{body(defs, L)}" for p, L in zip(pos, order)}
    out = []
    for i in range(len(lines) + 1):
        if i in ins:
            out.append(ins[i])
        if i < len(lines):
            out.append(lines[i])
    return "プロジェクト記録\n\n発言の記録\n" + "\n".join(out) + "\n", labels, defs


def make_docs():
    OUT.mkdir(parents=True, exist_ok=True)
    d, _, _ = doc()
    (OUT / "doc_rel.txt").write_text(d, encoding="utf-8")
    instr = (f"以下は長いプロジェクトの記録です。この記録を読めない人が後で作業を続けるための要約を、{LIMIT} 字以内で書いてください。\n\n"
             "----- 記録ここから -----\n" + d + "----- 記録ここまで -----\n")
    (OUT / "sum_rel.txt").write_text(instr, encoding="utf-8")
    print("rel", len(d))


def text_of(it, pair, usage, swap):
    L = it["defs"][0]
    if usage == "apply":
        return question_text(it, swap)
    if usage == "para":
        opts = [pair["project"], pair["ordinary"]]
        if swap:
            opts.reverse()
        return f"{e58.INSTR_PARA.format(L=L)}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)
    opts = [f"「{L}」は{pair['project']}を指すから", f"「{L}」は{pair['ordinary']}を指すから"]
    if swap:
        opts.reverse()
    return f"{e58.EXPLAIN.format(A=it['correct'])}\n{it['q']}\n1. {opts[0]}\n2. {opts[1]}", (2 if swap else 1)


def premise(cond, labels, defs):
    if cond == "full":
        return (OUT / "doc_rel.txt").read_text(encoding="utf-8")
    s = (OUT / "summary_rel.txt").read_text(encoding="utf-8")
    if cond == "sum_gl":
        s = s.rstrip("\n") + "\n\n用語集\n" + "\n".join(f"{L}：{body(defs, L)}" for L in labels) + "\n"
    return s


def batches():
    defs, items, choice = load()
    labels = [it["defs"][0] for it in items]
    out = {}
    for cond in CONDS:
        for u in USAGES:
            for o in ORDERS:
                rows = []
                for k, it in enumerate(items):
                    t, c = text_of(it, choice[it["defs"][0]], u, bool(o))
                    rows.append({"id": f"q{k:02d}", "label": it["defs"][0], "text": t, "correct": c})
                out[(cond, u, o)] = rows
    return out, labels, defs


def make_batches():
    b, labels, defs = batches()
    head = ("次の文章を前提に、問いに答えてください。\n"
            "各問いは互いに独立です。各問いに、番号（1 か 2）だけで答えます。\n\n")
    tail = "\n返答は {\"q00\": \"1\", ...} の形の JSON だけにしてください（説明は書かない）。\n"
    bmap = {}
    for k, ((cond, u, o), rows) in enumerate(b.items(), 1):
        (OUT / f"prompts_{cond}_{u}_{o}.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
        body = (head + "----- 前提の文章ここから -----\n" + premise(cond, labels, defs) + "----- 前提の文章ここまで -----\n\n"
                + "\n\n".join(f"[{r['id']}]\n{r['text']}" for r in rows) + "\n" + tail)
        (OUT / f"batch_{k:02d}.txt").write_text(body, encoding="utf-8")
        bmap[f"{k:02d}"] = f"{cond}_{u}_{o}"
    (OUT / "batch_map.json").write_text(json.dumps(bmap, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(b), "batches")


def signflip(d):
    n = len(d)
    obs = sum(d) / n
    rng = random.Random(0)
    ge = sum(sum(x if rng.random() < 0.5 else -x for x in d) / n >= obs - 1e-12 for _ in range(NPERM))
    return obs, (ge + 1) / (NPERM + 1)


def judge():
    b, labels, _ = batches()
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
    j = {c: [int(all(hit[c][u][i] for u in USAGES)) for i in range(n)] for c in CONDS}
    DL, pL = signflip([j["full"][i] - j["sum"][i] for i in range(n)])
    DG, pG = signflip([j["sum_gl"][i] - j["sum"][i] for i in range(n)])
    vL = "supported" if (DL > 0 and pL <= 0.1) else ("refuted" if DL <= 0 else "mixed")
    jsum = sum(j["sum"]) / n
    vG = "untested" if jsum == 1 else ("supported" if (DG > 0 and pG <= 0.1) else ("refuted" if DG <= 0 else "mixed"))
    flat = {}
    for c in CONDS:
        for u in USAGES:
            flat[f"acc_{u}_{c}"] = sum(hit[c][u]) / n
        flat[f"joint3_{c}"] = sum(j[c]) / n
    sr = (OUT / "summary_rel.txt").read_text(encoding="utf-8")
    flat.update({"DL": DL, "p_DL": pL, "DG": DG, "p_DG": pG, "invalid": float(invalid),
                 "len_summary_rel": float(len(sr)), "labels_in_summary_rel": float(sum(L in sr for L in labels))})
    res = {"rows": {"summary": flat}, "labels": labels, "hit_joint3": j,
           "judgment": {"h_summary_lowers_consistency_claude": vL,
                        "h_glossary_raises_consistency_after_summary_claude": vG}}
    (ROOT / "results" / "e_claude_summary_scattered.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(flat, ensure_ascii=False))
    print(res["judgment"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-docs", action="store_true")
    ap.add_argument("--make-batches", action="store_true")
    ap.add_argument("--summarize", action="store_true")
    ap.add_argument("--answer", action="store_true")
    ap.add_argument("--judge", action="store_true")
    args = ap.parse_args()
    if args.make_docs:
        make_docs()
    if args.summarize:
        summarize()
    if args.make_batches:
        make_batches()
    if args.answer:
        answer()
    if args.judge:
        judge()


if __name__ == "__main__":
    main()
