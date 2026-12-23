"""Second human check: 20 random answers to questions that are not in human_check.csv, as a local page that shows the full text.

Run: python scripts/human_check_page.py  ->  colab/puanlama.html (opened in a browser; it downloads human_check_2.csv)
No system name and no grader score is in the page.
"""
import html
import json
import random

import _bootstrap  # noqa: F401
from human_agreement import OUT, read_check

from tlqr import paths
from tlqr.answering import evidence_text
from tlqr.data import read_jsonl

PAGE = """<!doctype html><html lang="tr"><meta charset="utf-8"><title>Puanlama</title><style>
body{font:17px/1.55 system-ui;max-width:820px;margin:24px auto;padding:0 16px 90px;background:#f7f7f5;color:#111}
.k{background:#fff;border:1px solid #ddd;border-radius:10px;padding:18px;margin:18px 0}.k.ok{border-color:#1baf7a}
h3{margin:14px 0 4px;font-size:14px;color:#555}.s{font-weight:600}.e{background:#eef4fd;padding:10px;border-radius:6px}
.c{white-space:pre-wrap;background:#fafafa;padding:10px;border-radius:6px}label{display:inline-block;margin:14px 10px 0 0;
padding:8px 18px;border:1px solid #bbb;border-radius:8px;cursor:pointer}#b{position:fixed;bottom:0;left:0;right:0;background:#fff;
border-top:1px solid #ccc;padding:12px;text-align:center}button{font-size:17px;padding:8px 22px}</style>
<h1>Cevap puanlama</h1><p><b>1:</b> cevap, kanıttaki soruyu yanıtlayan bilgiyi veriyor (kelimeler farklı olabilir, fazladan
doğru ayrıntı olabilir). <b>0:</b> o bilgi yok, eksik, yanlış ya da "bilgi yok" diyor. Cevabın tamamını oku.</p>
<div id="l"></div><div id="b"><span id="n"></span> <button id="x" disabled>Kaydet</button></div><script>
const D=__DATA__,P=JSON.parse(localStorage.getItem("puan2")||"{}"),L=document.getElementById("l");
D.forEach((r,i)=>{const k=document.createElement("div");k.className="k";k.innerHTML=`<b>${i+1} / ${D.length}</b><h3>Soru</h3><div class="s">${r.q}</div>
<h3>Kanıt</h3><div class="e">${r.e}</div><h3>Cevap</h3><div class="c">${r.a}</div>`+[1,0].map(v=>`<label><input type="radio" name="p${i}" value="${v}"
${P[i]==v?"checked":""}> ${v} (${v?"doğru":"yanlış / eksik"})</label>`).join("");k.onchange=e=>{P[i]=+e.target.value;localStorage.setItem("puan2",JSON.stringify(P));u()};L.append(k)});
function u(){let n=0;D.forEach((r,i)=>{const o=i in P;n+=o;L.children[i].classList.toggle("ok",o)});
document.getElementById("n").textContent=n+" / "+D.length+" puanlandı";document.getElementById("x").disabled=n<D.length}u();
const t=s=>{const d=document.createElement("textarea");d.innerHTML=s;return '"'+d.value.replace(/"/g,'""')+'"'};
document.getElementById("x").onclick=()=>{const c="\\ufeffno,id,soru,kanit,cevap,puan\\r\\n"+D.map((r,i)=>[i+1,r.id,t(r.q),t(r.e),t(r.a),P[i]].join(",")).join("\\r\\n")+"\\r\\n";
const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([c],{type:"text/csv"}));a.download="human_check_2.csv";a.click()};</script></html>"""


def main():
    qs = {q["id"]: q for f in ("test_v4", "test_v3") for q in read_jsonl(paths.EVAL / f"{f}.jsonl")}
    seen = {r["id"] for r in read_check(OUT / "human_check.csv")}
    rows = sorted((a for a in read_jsonl(OUT / "answers.jsonl") if a["id"] not in seen), key=lambda a: a["key"])
    pick = random.Random(43).sample(rows, 20)
    data = [{"id": a["id"], "q": html.escape(qs[a["id"]]["question"]), "e": html.escape(evidence_text(qs[a["id"]])),
             "a": html.escape(a["answer"].strip())} for a in pick]
    out = paths.ROOT / "colab/puanlama.html"
    out.write_text(PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    print(out, len(data))


if __name__ == "__main__":
    main()
