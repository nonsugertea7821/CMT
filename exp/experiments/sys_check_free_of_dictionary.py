"""h_check_free_of_display・h_check_free_of_names・h_root_needs_name を確かめる:
識別子の名と表示語を体系から辞書へ移せるか（型検査の結果は、表示語と名の選び方によらないか）。

仮説（exp.yaml、#1069）:
  h_check_free_of_display: lang.v_not_depend(type_check_result, syntax.display)
  h_check_free_of_names:   lang.v_not_depend(type_check_result, lang.name_choice)
  h_root_needs_name:       v_depend(syntax.identifier, [lang.name_choice, syntax.base, syntax.axis])

背景: 利用者の方針「式の識別子化ができているなら、識別子も表示語も全部辞書へ移し、日本語化を進める」。
  移すには、体系の検査が表示語と名に頼らないことが要る。支持済みの h_with_needs_display・h_phrase_in_checker は、
  今の検査が表示語に頼る所があると言っている。

材料: 今の main の木の写し（sys_error_kind_is_law_now の copy_now。cscl.yaml・cscl・exp/src・exp/tests・結果）。
  型検査の結果 = type_checker.build() が積む誤りの一覧（領域に固有の検査 exp_check は含めない）。
  probe は sys_error_kind_is_law_now の probe（子のプロセスで build を走らせる）。モデルは走らせない。

木（どれも写しにだけ手を入れる。検査器のコードは変えない）:
  base: 手を入れない。誤りが 0 であることを前提として確かめる（0 でなければ判定しない）。
  no_display: 体系の yaml（cscl.yaml の root・library・include・runs が指すもの）から、すべての display を除く。
    行の中の流れ形式の「display: 値」を、引用符と括弧の深さを見ながら字を読んで除き、yaml として読んだ結果が「元から display を除いたもの」に
    一致するかを確かめる。一致しないファイルは、除いたものを yaml.safe_dump で書き直す（その数を記録する）。
  opaque_names: 名を、意味のない名 n0001… に一斉に置き換える。
    置き換える名: syntax 以外の領域の nodes と individuals の鍵。ただし次は除く:
      syntax.yaml に字として現れる語（文法の語と syntax の鍵）、領域の名、変数（var1 など）、
      ontology の base と axes の語、signature の語（これらは primitives の木で別に測る）。
    置き換えは、yaml のファイルの字の上で、前後が英数字と _ でない所だけ（「exp.v_depend」の v_depend も替わる）。
    同じ字は、どの領域でも同じ新しい名に替える（名の重なりと参照のつながりは保たれる）。
  opaque_keep_prefix: opaque_names と同じだが、最初の「_」までの接頭辞（v_・h_・o_ など）を残す（記録だけ）。
  primitives: 原始の 14 語（ontology の base 6・axes 6、signature の same・any）だけを、意味のない名に替える。
    same と any は文法の語（syntax.yaml の grammar・法則）にも現れる。そこも一緒に替える（字の上で一斉に）。

判定（事前に決める）:
  前提: base の誤りが 0 で、落ちない。そうでなければすべて判定しない。
  h_check_free_of_display: no_display の誤りが 0 で落ちなければ支持。誤りが 1 以上か落ちれば反証。
  h_check_free_of_names: opaque_names の誤りが 0 で落ちなければ支持。誤りが 1 以上か落ちれば反証。
  h_root_needs_name: primitives の誤りが 1 以上か落ちれば支持（名が要る）。誤りが 0 で落ちなければ反証。
  反証のときは、誤りの文を形（字の名を X に）でまとめて記録し、どこが表示語・名に頼っているかの一覧にする。

開示（結果を見る前に分かっていること）:
  - h_with_needs_display・h_phrase_in_checker が支持済みなので、no_display は誤りが出る見込みが高い。
  - 検査器のコードに、syntax 以外の名（例 continuant）が字として書かれていれば、opaque_names で落ちるか誤りが出る。
    それは「検査が名に頼る」の正しい例として数える。コードは読んでいない。
  - primitives は、検査器のコードが same・any を字として持つなら落ちる。それも「名が要る」に数える。
    つまり h_root_needs_name の支持は、体系の式が名を要するのか、コードが名を書いているだけなのかを分けない。
    落ちたか誤りかの別と、誤りの文は記録する。
  - 名の置き換えは字の上で行うので、表示語（日本語）の中の英字の語や、文の中の英字も替わることがある。
出力: results/sys_check_free_of_dictionary.json
使い方:
  python exp/experiments/sys_check_free_of_dictionary.py
"""
import json
import re
import sys
import tempfile
from collections import Counter
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sys_error_kind_is_law_now as now

RES = now.RES
OUT = RES / "sys_check_free_of_dictionary.json"
WORD = r"(?<![A-Za-z0-9_]){}(?![A-Za-z0-9_])"


def system_files(tree):
    c = yaml.safe_load((tree / "cscl.yaml").read_text(encoding="utf-8"))
    globs = [c["root"], *(c.get("library") or []), *(c.get("include") or []), *(c.get("runs") or [])]
    out = []
    for g in globs:
        for p in sorted(tree.glob(g)):
            if p not in out:
                out.append(p)
    return out


def strip_display(x):
    if isinstance(x, dict):
        return {k: strip_display(v) for k, v in x.items() if k != "display"}
    if isinstance(x, list):
        return [strip_display(v) for v in x]
    return x


DISPLAY_LINE = re.compile(r"^\s+display: .*\n", re.M)


def cut_flow_display(t):
    out, i = [], 0
    for m in re.finditer(r"(?<![A-Za-z0-9_])display: ", t):
        if m.start() < i:
            continue
        j, depth, q = m.end(), 0, None
        while j < len(t):
            c = t[j]
            if q:
                if c == q:
                    q = None
            elif c in "\"'" and j == m.end():
                q = c
            elif c in "{[":
                depth += 1
            elif c in "}]":
                if depth == 0:
                    break
                depth -= 1
            elif c == "," and depth == 0:
                break
            elif c == "\n":
                break
            j += 1
        a = m.start()
        k = a
        while k > 0 and t[k - 1] in " \t":
            k -= 1
        if k > 0 and t[k - 1] == ",":
            a = k - 1
        elif j < len(t) and t[j] == ",":
            j += 1
            while j < len(t) and t[j] == " ":
                j += 1
        out.append(t[i:a])
        i = j
    out.append(t[i:])
    return "".join(out)


def no_display(tree):
    dumped = []
    for p in system_files(tree):
        s = p.read_text(encoding="utf-8")
        want = strip_display(yaml.safe_load(s))
        t = cut_flow_display(DISPLAY_LINE.sub("", s))
        try:
            ok = yaml.safe_load(t) == want
        except yaml.YAMLError:
            ok = False
        if not ok:
            t = yaml.safe_dump(want, allow_unicode=True, sort_keys=False)
            dumped.append(str(p.relative_to(tree)))
        p.write_text(t, encoding="utf-8")
    return {"files": len(system_files(tree)), "dumped": dumped}


def rename(tree, mapping):
    if not mapping:
        return {"renamed": 0}
    pat = re.compile(r"(?<![A-Za-z0-9_])(" + "|".join(sorted(map(re.escape, mapping), key=len, reverse=True)) + r")(?![A-Za-z0-9_])")
    for p in system_files(tree):
        s = p.read_text(encoding="utf-8")
        p.write_text(pat.sub(lambda m: mapping[m.group(1)], s), encoding="utf-8")
    return {"renamed": len(mapping)}


def name_sets(tree):
    files = system_files(tree)
    syntax_text = "\n".join(p.read_text(encoding="utf-8") for p in files if p.name == "syntax.yaml")
    syntax_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]*", syntax_text))
    ont = yaml.safe_load(next(p for p in files if p.name == "ontology.yaml").read_text(encoding="utf-8"))
    sig = yaml.safe_load(next(p for p in files if p.name == "signature.yaml").read_text(encoding="utf-8"))
    primitives = sorted(set(ont.get("base") or {}) | set(ont.get("axes") or {}) | set(sig.get("base") or {}) | set(sig.get("nodes") or {}))
    sig_words = set(sig.get("base") or {}) | set(sig.get("nodes") or {}) | set(sig.get("individuals") or {})
    keys, domains = set(), set()
    for p in files:
        d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        if not isinstance(d, dict):
            continue
        if isinstance(d.get("domain"), str):
            domains.add(d["domain"])
        if d.get("domain") in ("syntax", "signature"):
            continue
        for sec in ("nodes", "individuals"):
            keys |= set(d.get(sec) or {})
    names = sorted(k for k in keys if k not in syntax_words and k not in domains and k not in sig_words
                   and k not in primitives and not re.fullmatch(r"var\d+", k))
    return names, primitives


def opaque(names, keep_prefix):
    out = {}
    for i, k in enumerate(names, 1):
        pre = k.split("_", 1)[0] + "_" if keep_prefix and "_" in k else ""
        out[k] = f"{pre}n{i:04d}"
    return out


def shape(text):
    return re.sub(r"[A-Za-z_][A-Za-z0-9_.\[\]]*", "X", text)


def summarize(r):
    if r.get("crashed"):
        return {"crashed": True, "stderr": r.get("stderr"), "n_errors": None}
    errs = r["errors"]
    return {"crashed": False, "n_errors": len(errs), "named_laws": dict(Counter(e["named"] for e in errs if e["named"])),
            "shapes": dict(Counter(shape(e["text"]) for e in errs).most_common(40)),
            "examples": [e["text"] for e in errs[:40]]}


def main():
    out = {}
    with tempfile.TemporaryDirectory() as td:
        trees = {}
        for side in ("base", "no_display", "opaque_names", "opaque_keep_prefix", "primitives"):
            trees[side] = Path(td) / side
            trees[side].mkdir()
            now.copy_now(trees[side])
        names, primitives = name_sets(trees["base"])
        prep = {
            "no_display": no_display(trees["no_display"]),
            "opaque_names": rename(trees["opaque_names"], opaque(names, False)),
            "opaque_keep_prefix": rename(trees["opaque_keep_prefix"], opaque(names, True)),
            "primitives": rename(trees["primitives"], {k: f"p{i:02d}" for i, k in enumerate(primitives, 1)}),
        }
        for side, t in trees.items():
            out[side] = summarize(now.probe(t))
            print(side, "crashed" if out[side]["crashed"] else out[side]["n_errors"], flush=True)

    def broke(s):
        return out[s]["crashed"] or out[s]["n_errors"] > 0

    if broke("base"):
        judgment = {h: "not_judged" for h in ("h_check_free_of_display", "h_check_free_of_names", "h_root_needs_name")}
    else:
        judgment = {
            "h_check_free_of_display": "refute" if broke("no_display") else "support",
            "h_check_free_of_names": "refute" if broke("opaque_names") else "support",
            "h_root_needs_name": "support" if broke("primitives") else "refute",
        }
    summary = {
        "n_names": len(names), "n_primitives": len(primitives), "primitives": primitives,
        "prep": prep,
        **{f"{s}_crashed": out[s]["crashed"] for s in out},
        **{f"{s}_errors": out[s]["n_errors"] for s in out},
    }
    OUT.write_text(json.dumps({"summary": summary, "judgment": judgment, "trees": out, "names": names},
                              ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False))
    print(json.dumps(judgment))


if __name__ == "__main__":
    main()
