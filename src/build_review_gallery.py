# -*- coding: utf-8 -*-
"""Rebuild the venom pre-label review page from review_sheet.csv with HONEST framing:
the model's guess is shown only as a low-reliability HINT (measured LOO-CV ~0.61-0.72),
and the human labels each image V / NV / Unclear from the photo + Grad-CAM. Selections
are saved in-browser and exported to a CSV of *human* labels (the real ground truth)."""
import os, sys, csv, argparse

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "data", "_venom_prelabel_review"))
    args = ap.parse_args()
    csv_path = os.path.join(args.dir, "review_sheet.csv")
    with open(csv_path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))

    cards = []
    for i, r in enumerate(rows):
        agree = r["models_agree"] == "True"
        flag = "" if agree else " dis"
        cards.append(f"""<div class="card{flag}" data-file="{r['file']}" data-i="{i}">
<img src="{r['gradcam']}" loading="lazy">
<div class="hint">model hint (unreliable ~65%): <b>{r['proposed']}</b> {int(float(r['ensemble_conf'])*100)}%{'' if agree else ' ⚠ models disagree'}</div>
<div class="fn">{r['file']}</div>
<div class="btns">
<button class="v" onclick="setL({i},'Venomous',this)">Venomous</button>
<button class="n" onclick="setL({i},'NonVenomous',this)">Non-ven</button>
<button class="u" onclick="setL({i},'Unclear',this)">Unclear</button>
</div></div>""")

    html = f"""<!doctype html><meta charset=utf-8><title>Venom labeling — human review</title>
<style>
body{{font-family:system-ui;background:#111;color:#eee;margin:0;padding:12px 12px 90px}}
h1{{font-size:17px;margin:.2em 0}}
.warn{{background:#5a1a1a;border:1px solid #a33;border-radius:8px;padding:10px 12px;font-size:13px;line-height:1.5;margin-bottom:12px}}
.warn b{{color:#ffb3b3}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px}}
.card{{background:#1c1c1c;border-radius:8px;padding:6px;border:2px solid transparent}}
.card.dis{{outline:2px solid #d33}}
.card img{{width:100%;border-radius:4px;display:block}}
.hint{{font-size:12px;color:#9a9a9a;margin:4px 0}}
.fn{{font-size:11px;color:#777;word-break:break-all}}
.btns{{display:flex;gap:4px;margin-top:5px}}
.btns button{{flex:1;border:0;border-radius:5px;padding:6px 0;font-size:12px;cursor:pointer;background:#333;color:#ddd}}
.btns .v{{}} .btns .n{{}} .btns .u{{}}
.card[data-sel=Venomous]{{border-color:#e05252}} .card[data-sel=Venomous] .v{{background:#e05252;color:#111;font-weight:700}}
.card[data-sel=NonVenomous]{{border-color:#4caf50}} .card[data-sel=NonVenomous] .n{{background:#4caf50;color:#111;font-weight:700}}
.card[data-sel=Unclear]{{border-color:#e0b552}} .card[data-sel=Unclear] .u{{background:#e0b552;color:#111;font-weight:700}}
#bar{{position:fixed;left:0;right:0;bottom:0;background:#000;border-top:1px solid #333;padding:10px 14px;display:flex;gap:14px;align-items:center;font-size:13px}}
#bar button{{background:#2d6cdf;color:#fff;border:0;border-radius:6px;padding:9px 16px;font-size:13px;cursor:pointer}}
#stat{{color:#bbb}}
</style>
<h1>Snakebite venom labeling — human review ({len(rows)} images)</h1>
<div class=warn>
<b>The model guesses are NOT reliable</b> — measured accuracy is only <b>~61–72%</b> (leave-one-out CV on 64 labeled images; ResNet50 alone = the same as always saying "Venomous"). The grey "model hint" line is shown only to sort your attention, <b>not to be trusted</b>. <b>Please assign each label yourself from the wound photo + the Grad-CAM heatmap</b> (the heatmap shows where the model looked — red should sit on the fang marks, not the background). Cards with a red outline = the two models disagreed (look here first). Your buttons below each image are the real ground truth; the model's guess is ignored in the export.
</div>
<div id=bar>
<button onclick="expo()">⬇ Export my labels (CSV)</button>
<span id=stat></span>
<span style="margin-left:auto;color:#888">saved in this browser automatically</span>
</div>
<div class=grid>
{''.join(cards)}
</div>
<script>
const KEY='venom_labels_v1';
let L={{}};
try{{L=JSON.parse(localStorage.getItem(KEY)||'{{}}')}}catch(e){{L={{}}}}
function paint(){{
  document.querySelectorAll('.card').forEach(c=>{{
    const f=c.dataset.file; if(L[f]) c.dataset.sel=L[f]; else c.removeAttribute('data-sel');
  }});
  const n=Object.keys(L).length, tot=document.querySelectorAll('.card').length;
  const v=Object.values(L).filter(x=>x=='Venomous').length;
  const nv=Object.values(L).filter(x=>x=='NonVenomous').length;
  const u=Object.values(L).filter(x=>x=='Unclear').length;
  document.getElementById('stat').textContent=`labeled ${{n}}/${{tot}}  ·  V:${{v}}  NV:${{nv}}  Unclear:${{u}}`;
}}
function setL(i,val,btn){{
  const card=btn.closest('.card'), f=card.dataset.file;
  if(L[f]==val){{delete L[f]}}else{{L[f]=val}}
  try{{localStorage.setItem(KEY,JSON.stringify(L))}}catch(e){{}}
  paint();
}}
function expo(){{
  const cards=[...document.querySelectorAll('.card')];
  let out='file,human_label,model_hint,models_agree\\n';
  cards.forEach(c=>{{
    const f=c.dataset.file, lab=L[f]||'';
    const hint=c.querySelector('.hint b').textContent;
    const dis=c.classList.contains('dis')?'False':'True';
    out+=`"${{f}}","${{lab}}","${{hint}}","${{dis}}"\\n`;
  }});
  const b=new Blob([out],{{type:'text/csv'}}), a=document.createElement('a');
  a.href=URL.createObjectURL(b); a.download='human_venom_labels.csv'; a.click();
}}
paint();
</script>"""
    out = os.path.join(args.dir, "review.html")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(html)
    print("wrote", out, f"({len(rows)} cards)")

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
