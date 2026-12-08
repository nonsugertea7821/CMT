"""記録（session_log の Claude の発言）で、識別子の錨に近い文のうち、識別子も表示語も使わずに言っている文の割合が、文脈の後ろほど上がるかを測る。

仮説（exp.yaml）:
  h_context_length_raises_synonym_term_share_claude: 文脈の長さは、一つの識別子を別の語で指す使用の割合を上げる
    （v_raise(context_length, synonym_term_share)、model_claude に限る）。判定する。
  残り項目 b_synonym_term_share_by_anchor_vector_claude（ベクトルの錨で測る）、
    b_synonym_term_share_known_cases_claude は無い（#1240 で足したのは b_unbound_term_share_known_cases_claude。
    答えの分かっている例の確かめは、ここでは記録だけにする）。
  出どころ（利用者）: 「一つの識別子に対して何通りの呼び方があり、そのうち何通りが正になったか」
    「識別子をベクトル化して…ベクトルの近い文章を集め、何割が違う用語でそれを言っているか」
    「表示語を含む文章のベクトルをアンカーにして、近しい文章を集計する」
    「体系の一つの識別子を複数の日本語がさしてはならない」（識別子→日本語は一つ、日本語→識別子は複数でよい）。
  前の測り（#1239）は表示語を含む文だけを集めたので、別の語で言い直した文（「変位（歩み）」の形）が入らなかった。

題材: ブランチ claude/session-log-nonsugertea7821 の commit cec77023a81cdc678e1aea871629e4415c21e36d の
  claude_session_log/utterances/*.yaml。窓・前半と後半・文の切り方は #1239（e_claude_term_drift_session_log）と同じ:
  is が session_summary の発言で区切り、窓の Claude の発言に番号を振って n/2 で前半と後半に分ける。n < 10 の窓は使わない。
  文は「。」「！」「？」と改行で切り、コードの囲み（```）の中は除く。10 字未満と 300 字を超える文は使わない。

識別子と語:
  main（この commit の親）の cscl/library の ontology・runtime・signature・std・syntax の nodes と individuals のうち、
  display を持つもの。識別子の語が文に現れたとみなすのは、名に「_」を含む識別子が前後を英数字・「_」で挟まれずに
  現れたときと、「_」を含まない識別子（is・a・to・state など英語の一般語と重なる）が `名` の形（逆引用符で囲む）で
  現れたときだけ。表示語は display の文字列そのもの（伏せるときは 2 字以上のものだけ）。

ベクトル:
  モデル Qwen/Qwen2.5-0.5B-Instruct（手元の写し、HF_HUB_OFFLINE=1、float32）。最終層の隠れ状態をトークンで平均したもの。
  文をモデルに入れる前に、すべての識別子の語とすべての表示語を「□」に置き換える（伏せる）。
  ベクトルが語の字面でなく、語のまわりの文脈で決まるようにするため（利用者「近しいベクトルが近しい文脈に現れた場合」）。
  入れる文: 錨の文（下）すべてと、それ以外の文から Random(0) で選んだ 12000 文。

錨: 識別子 X の語をそのまま含む文（伏せる前に判定する）。錨が 10 文以上ある識別子だけを使う。
  （手順を固める前に錨の数だけを数えた: 20 文以上は 34 識別子。答えの分かっている例の v_execute は 13 文、steps は 0 文
  だったので、v_execute を入れるため下限を 10 にした。steps は錨を持たないので、例の確かめは v_execute だけで当たる。）
  中心 c_X = 錨の文のベクトルの平均（長さ 1 に直す）。
  線 τ_X = 錨の文と c_X の余弦の 10 パーセンタイル。
近い文: 錨でない文 s で、どの識別子の中心との余弦も比べ、いちばん大きいのが X で、その余弦が τ_X 以上のもの。
  N_X: X に近い文の集まり。
  別の語で言う文: N_X のうち、伏せる前の文に X の語も X の表示語も含まないもの。
  割合 r_X(half) = 別の語で言う文 / N_X（前半と後半それぞれ）。前半と後半の両方で N_X が 5 文以上の識別子だけを使う。
判定:
  d(X) = r_X(後半) − r_X(前半)。D = 識別子の平均。p: 符号の並べ替え（10000 回、Random(0)）で片側（大きい向き）。
  支持 D > 0 かつ p ≤ 0.1。反証 D ≤ 0。それ以外 mixed。使える識別子が 5 未満なら判定しない（未検証）。
記録だけ:
  - 識別子ごとの N_X の大きさと、別の語で言う文の例（各 5 文、Random(0)）。
  - 答えの分かっている例: 2026-11-18 の Claude の発言の「変位（歩み）」を含む文について、余弦の大きい順の識別子 5 つ。
    steps か v_execute が入るか（利用者「典型例。一般的な意味に引きずられている」）。
  - 全体の割合（前半・後半の、N_X を足し合わせた別の語で言う文の割合）。
開示:
  - N_X の文が本当に X を指しているかは確かめない。「文脈が近い」を「同じ概念を言っている」とみなす。
    別の語で言う文には、X を指していないが文脈が近いだけの文も入る。割合の水準そのものは大きめに出る。
    前半と後半の差は、この混ざりが前半と後半で同じ程度なら打ち消し合う。
  - ベクトルを取るモデルも一般の意味に引きずられる。伏せても、まわりの語の一般の意味は残る。
  - 窓の中の位置は文脈の長さそのものではない。後半ほど話題も変わる。
  - 記録の書き手は Claude。手順を固める前に見た Claude の発言は、#1239 の開示に書いた 6 件と、#1239 の判定役に渡した 400 文
    （その結果を数え直した値は #1240 の本文にある）。
  - 識別子の語の多くは英語の一般語（state、kind、position など）なので、地の文の英語の一般語を識別子の語と取り違える。
使い方:
  python exp/experiments/e_claude_synonym_share_vector.py --embed   （文を集めてベクトルを取る。途中保存あり）
  python exp/experiments/e_claude_synonym_share_vector.py --judge
"""
import argparse
import glob
import io
import json
import os
import random
import re
import subprocess
import sys
import tarfile
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e1_context_injection import ROOT

REPO = ROOT.parent.parent
LOG_COMMIT = "cec77023a81cdc678e1aea871629e4415c21e36d"
OUT = ROOT / "results" / "e_claude_synonym_share_vector"
LAYERS = ("ontology", "runtime", "signature", "std", "syntax")
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
MIN_WIN = 10
MIN_ANCHOR = 10
MIN_NEAR = 5
N_OTHER = 12000
NPERM = 10000
MASK = "□"
ID_RE = r"[A-Za-z][A-Za-z0-9_]*"


def load_log():
    raw = subprocess.run(["git", "-C", str(REPO), "archive", LOG_COMMIT, "claude_session_log/utterances"],
                         capture_output=True, check=True).stdout
    rows = []
    with tarfile.open(fileobj=io.BytesIO(raw)) as tf:
        for m in tf.getmembers():
            if not m.name.endswith(".yaml"):
                continue
            text = tf.extractfile(m).read().decode("utf-8")
            ts = re.search(r"記録の時刻 (\S+?)（", text)
            d = yaml.safe_load(text)
            for k, v in (d.get("individuals") or {}).items():
                rows.append({"id": k, "is": v.get("is"), "text": (v.get("val") or {}).get("text", ""),
                             "ts": ts.group(1) if ts else ""})
    rows.sort(key=lambda r: r["id"])
    return rows


def windows(rows):
    out, cur = [], []
    for r in rows:
        if r["is"] == "session_summary":
            out.append(cur)
            cur = []
        elif r["is"] == "model_utterance":
            cur.append(r)
    out.append(cur)
    res = []
    for w in out:
        n = len(w)
        if n < MIN_WIN:
            continue
        res.append([dict(r, half=(0 if i < n / 2 else 1)) for i, r in enumerate(w)])
    return res


def sentences(text):
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return [s.strip() for s in re.split(r"[。！？\n]", text) if 10 <= len(s.strip()) <= 300]


def concepts():
    out = {}
    for layer in LAYERS:
        for f in sorted(glob.glob(str(REPO / "cscl" / "library" / layer / "*.yaml"))):
            d = yaml.safe_load(Path(f).read_text(encoding="utf-8"))
            for sec in ("nodes", "individuals"):
                for k, v in (d.get(sec) or {}).items():
                    if isinstance(v, dict) and isinstance(v.get("display"), str) and re.fullmatch(ID_RE, k):
                        out.setdefault(k, v["display"])
    return out


def has_id(s, k):
    if "_" in k:
        return re.search(rf"(?<![A-Za-z0-9_]){re.escape(k)}(?![A-Za-z0-9_])", s) is not None
    return f"`{k}`" in s


def masker(cs):
    ids_u = sorted([k for k in cs if "_" in k], key=len, reverse=True)
    ids_b = sorted([k for k in cs if "_" not in k], key=len, reverse=True)
    jas = sorted({v for v in cs.values() if len(v) >= 2}, key=len, reverse=True)
    u_re = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(map(re.escape, ids_u)) + r")(?![A-Za-z0-9_])")
    b_re = re.compile("`(" + "|".join(map(re.escape, ids_b)) + ")`")
    ja_re = re.compile("|".join(map(re.escape, jas)))

    def f(s):
        return ja_re.sub(MASK, u_re.sub(MASK, b_re.sub(MASK, s)))
    return f


def collect():
    wins = windows(load_log())
    cs = concepts()
    sents = []
    for w in wins:
        for r in w:
            for s in sentences(r["text"]):
                sents.append({"s": s, "half": r["half"], "ts": r["ts"]})
    anchors = {k: [i for i, x in enumerate(sents) if has_id(x["s"], k)] for k in cs}
    anchors = {k: v for k, v in anchors.items() if len(v) >= MIN_ANCHOR}
    aset = sorted({i for v in anchors.values() for i in v})
    aset_s = set(aset)
    rest = [i for i in range(len(sents)) if i not in aset_s]
    other = sorted(random.Random(0).sample(rest, min(N_OTHER, len(rest))))
    known = [i for i, x in enumerate(sents) if "変位（歩み）" in x["s"]]
    use = sorted(set(aset) | set(other) | set(known))
    return sents, cs, anchors, use, known


def embed():
    import numpy as np
    import torch
    from transformers import AutoModel, AutoTokenizer
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    OUT.mkdir(parents=True, exist_ok=True)
    sents, cs, anchors, use, known = collect()
    mask = masker(cs)
    meta = {"log_commit": LOG_COMMIT, "model": MODEL, "n_sentences": len(sents), "n_use": len(use),
            "anchors": {k: len(v) for k, v in anchors.items()}, "known": known}
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModel.from_pretrained(MODEL, dtype=torch.float32, use_safetensors=True).eval()
    torch.set_num_threads(4)
    part = OUT / "emb_partial.npy"
    done = np.load(part) if part.exists() else np.zeros((0, model.config.hidden_size), dtype=np.float32)
    texts = [mask(sents[i]["s"]) for i in use]
    B = 32
    with torch.no_grad():
        for b in range(len(done), len(texts), B):
            enc = tok(texts[b:b + B], return_tensors="pt", padding=True, truncation=True, max_length=128)
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            v = ((h * m).sum(1) / m.sum(1)).numpy().astype(np.float32)
            done = np.concatenate([done, v])
            if (b // B) % 20 == 0:
                np.save(part, done)
                print(len(done), "/", len(texts), flush=True)
    np.save(OUT / "emb.npy", done)
    print("done", len(done))


def signflip(d):
    n = len(d)
    obs = sum(d) / n
    rng = random.Random(0)
    ge = sum(sum(x if rng.random() < 0.5 else -x for x in d) / n >= obs - 1e-12 for _ in range(NPERM))
    return obs, (ge + 1) / (NPERM + 1)


def judge():
    import numpy as np
    sents, cs, anchors, use, known = collect()
    E = np.load(OUT / "emb.npy")
    E = E / np.linalg.norm(E, axis=1, keepdims=True)
    pos = {i: j for j, i in enumerate(use)}
    keys = sorted(anchors)
    C, tau = [], {}
    for k in keys:
        a = E[[pos[i] for i in anchors[k]]]
        c = a.mean(0)
        c = c / np.linalg.norm(c)
        C.append(c)
        tau[k] = float(np.percentile(a @ c, 10))
    C = np.stack(C)
    aset = {i for v in anchors.values() for i in v}
    S = E @ C.T
    near = {k: [[], []] for k in keys}
    for i in use:
        if i in aset:
            continue
        row = S[pos[i]]
        j = int(row.argmax())
        k = keys[j]
        if row[j] >= tau[k]:
            near[k][sents[i]["half"]].append(i)
    d, per = [], {}
    tot = [[0, 0], [0, 0]]
    for k in keys:
        cnt = []
        for h in (0, 1):
            other = [i for i in near[k][h] if not has_id(sents[i]["s"], k) and cs[k] not in sents[i]["s"]]
            cnt.append([len(other), len(near[k][h])])
            tot[h][0] += len(other)
            tot[h][1] += len(near[k][h])
        r = [c[0] / c[1] if c[1] else None for c in cnt]
        ex = [sents[i]["s"] for i in random.Random(0).sample(
            [i for h in (0, 1) for i in near[k][h] if not has_id(sents[i]["s"], k) and cs[k] not in sents[i]["s"]],
            min(5, cnt[0][0] + cnt[1][0]))]
        per[k] = {"display": cs[k], "anchors": len(anchors[k]), "tau": tau[k], "near": cnt, "r": r, "examples": ex}
        if cnt[0][1] >= MIN_NEAR and cnt[1][1] >= MIN_NEAR:
            d.append(r[1] - r[0])
    if len(d) >= 5:
        D, p = signflip(d)
        verdict = "supported" if (D > 0 and p <= 0.1) else ("refuted" if D <= 0 else "mixed")
    else:
        D, p, verdict = 0.0, 1.0, "untested"
    kn = []
    for i in known:
        row = S[pos[i]]
        top = [keys[j] for j in np.argsort(-row)[:5]]
        kn.append({"s": sents[i]["s"], "top5": top, "hit": bool({"steps", "v_execute"} & set(top))})
    flat = {"D": D, "p_D": p, "n_ids_used": float(len(d)), "n_ids_anchored": float(len(keys)),
            "share_early": tot[0][0] / tot[0][1] if tot[0][1] else 0.0,
            "share_late": tot[1][0] / tot[1][1] if tot[1][1] else 0.0,
            "n_near_early": float(tot[0][1]), "n_near_late": float(tot[1][1]),
            "known_hit": float(sum(x["hit"] for x in kn)), "n_known": float(len(kn))}
    res = {"rows": {"summary": flat}, "per_id": per, "known": kn,
           "judgment": {"h_context_length_raises_synonym_term_share_claude": verdict}}
    (ROOT / "results" / "e_claude_synonym_share_vector.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(flat, ensure_ascii=False))
    print(res["judgment"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--embed", action="store_true")
    ap.add_argument("--judge", action="store_true")
    a = ap.parse_args()
    if a.embed:
        embed()
    if a.judge:
        judge()


if __name__ == "__main__":
    main()
