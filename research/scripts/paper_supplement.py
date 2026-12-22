"""Make a portable reader with figures, links to primary evidence and a complete path index."""

import base64
import gzip
import json
import posixpath
from html import escape
from pathlib import Path

import markdown
from bs4 import BeautifulSoup

GROUPS = [
    ("Design and decisions", ["synthesis_plan", "decisions"]),
    ("Surface proteins", ["protein_results", "protein_scope", "protein_plan"]),
    ("Paired RNA", ["rna_results", "rna_plan", "rna_sensitivity"]),
    ("Matched fitness", ["fitness_results", "fitness_plan"]),
    ("Measurement value", ["measurement_results"]),
    ("Mechanism", ["mechanism_results"]),
    ("Earlier studies", ["legacy"]),
    ("Prose review", ["prose"]),
    ("Historical scorecard", []),
    ("File inventory", []),
]
NAV = {
    f"docs/paper_{name}.md": f"#doc-{name}" for title, names in GROUPS for name in names
}
NAV["docs/paper_index.md"] = "#guide"


def section(path):
    html = BeautifulSoup(
        markdown.markdown(Path(path).read_text(), extensions=["tables", "fenced_code"]),
        "html.parser",
    )
    for el in html.find_all(["a", "img"]):
        attr = "href" if el.name == "a" else "src"
        target = el.get(attr, "")
        if target.startswith(("https:", "http:", "/", "#")):
            continue
        rel = posixpath.normpath(posixpath.join(posixpath.dirname(path), target))
        if el.name == "img":
            mime = "svg+xml" if rel.endswith(".svg") else "png"
            el[attr] = (
                f"data:image/{mime};base64,"
                + base64.b64encode(Path(rel).read_bytes()).decode()
            )
        else:
            el[attr] = NAV.get(rel, "../../" + rel)
    for table in html.find_all("table"):
        table.wrap(html.new_tag("div", attrs={"class": "scroll"}))
    return str(html)


STYLE = """
*{box-sizing:border-box} html{scroll-padding:18px}body{margin:0;color:#1b3444;background:#fff;font:16px/1.6 system-ui,sans-serif}
nav{position:fixed;inset:0 auto 0 0;width:235px;overflow:auto;background:#102e3e;padding:30px 21px;color:white}
nav a{display:block;color:#ecf5f6;text-decoration:none;padding:7px 3px;font-size:14px}nav a:hover,nav a:focus{color:#74e0ce}
nav b{display:inline-block;width:28px;color:#75d3c6;font-variant-numeric:tabular-nums}nav strong{font-size:12px;letter-spacing:1.6px}
nav hr{border:0;border-bottom:1px solid #41626c;margin:18px 0}
main{margin-left:235px;max-width:1390px;padding:35px clamp(22px,4.2vw,72px) 140px}p,ul,ol{max-width:90ch}
a{color:#006f69;text-underline-offset:3px}h1{font:700 clamp(26px,3vw,37px)/1.22 Georgia,serif;max-width:34ch;margin:16px 0}
h2{font-size:22px;line-height:1.25;color:#0b6863;margin:32px 0 14px}h3{font-size:18px}
header{margin:52px 0 14px;padding-top:20px;border-top:3px solid #11746d;color:#0e7065;letter-spacing:1.2px;font-size:13px;font-weight:700;text-transform:uppercase}
article+article{border-top:1px solid #bed3d1;margin-top:38px;padding-top:18px}
.scroll,pre{overflow:auto}.scroll{border-bottom:1px solid #abc8cb}
table{width:100%;border-collapse:collapse;font-size:14px;line-height:1.43;font-variant-numeric:tabular-nums}
td,th{padding:10px 12px;vertical-align:top;text-align:left}th{color:white;background:#193747}tbody tr:nth-child(odd),pre{background:#edf5f5}pre{padding:15px}
img{max-width:100%;max-height:680px}input,button,select{margin:5px;padding:10px;font:inherit;border:1px solid #95b4b6;border-radius:4px;background:white;color:#1b3444}
input{width:min(410px,90%)}button{cursor:pointer}button:disabled{opacity:.42}
#files td:first-child{overflow-wrap:anywhere}#S9 table{min-width:1200px}#S9 .scroll{max-height:82vh}
#S9 th{position:sticky;top:0}code{overflow-wrap:anywhere}
@media(max-width:850px){nav{position:relative;width:auto;padding:16px 22px}nav a{display:inline-block;margin-right:12px}nav strong{display:block}
nav hr{margin:6px}main{margin-left:0;padding:23px}body{font-size:15px}}
@media print{nav,.controls,#files{display:none}main{margin:0;padding:0}section{break-before:page}tr,img{break-inside:avoid}a{color:inherit}#S9 .scroll{max-height:none}#S9 table{min-width:0;font-size:8px}td,th{padding:4px}}
"""

SEARCH = """
const files=JSON.parse(document.getElementById('history').textContent);
const byId=id=>document.getElementById(id);
let start=0;
function show(){
  const q=byId('query').value.toLowerCase().trim(), area=byId('area').value;
  const rows=files.filter(r=>r[0].startsWith(area)&&r[0].toLowerCase().includes(q));
  const table=byId('files');table.replaceChildren();
  for(const [path,size,versions,refs,hash] of rows.slice(start,start+40)){
    const row=table.insertRow();const a=document.createElement('a');
    a.textContent=path;a.href='../../'+path.split('/').map(encodeURIComponent).join('/');
    row.insertCell().append(a);
    for(const val of [size.toLocaleString('en-US'),versions,refs,hash])row.insertCell().textContent=val;
  }
  byId('status').textContent=rows.length?(start+1)+'–'+Math.min(start+40,rows.length)+' of '+rows.length:'No matches';
  byId('prev').disabled=start===0;byId('next').disabled=start+40>=rows.length;
}
for(const id of ['query','area']) byId(id).oninput=()=>{start=0;show()};
byId('prev').onclick=()=>{start=Math.max(0,start-40);show()};
byId('next').onclick=()=>{start+=40;show()};show();
"""


def build():
    record = json.loads(
        gzip.decompress(Path("results/paper_inventory.json.gz").read_bytes())
    )
    index = [
        [
            p,
            s["bytes"],
            len(record["history"][p]),
            len(s.get("explicit_mentions", [])),
            s["blob"][:9],
        ]
        for p, s in record["snapshot"].items()
    ]
    links = "".join(
        f'<a href="#S{i}"><b>S{i}</b> {title}</a>'
        for i, (title, _) in enumerate(GROUPS, 1)
    )
    output = [
        f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Virtual human cell | Supplementary evidence</title><style>{STYLE}</style>
<nav><strong>VIRTUAL HUMAN CELL</strong><a href="#guide">Supplementary guide</a>{links}<hr>
<a href="virtual_cell.pdf">Read the manuscript ↗</a><a href="../performance/virtual_cell_performance.html">Explore all scores ↗</a></nav>
<main id="guide">{section("docs/paper_index.md")}"""
    ]
    for i, (title, names) in enumerate(GROUPS, 1):
        output.append(
            f'<section id="S{i}"><header>S{i} &nbsp; / &nbsp; {escape(title)}</header>'
        )
        for name in names:
            output.append(
                f'<article id="doc-{name}">'
                + section(f"docs/paper_{name}.md")
                + "</article>"
            )
        if i == 9:
            output.append(
                '<p><a href="../performance/virtual_cell_performance.html">Open the six-view evidence browser</a> for all tasks, documents, comparisons and tables.</p>'
            )
            output.append(section("output/performance/scorecard.md"))
        if i == 10:
            output.append("""<h1>Historical source files</h1>
<p>All 21,938 paths at the historical boundary are searchable here. Links open the corresponding files in the local checkout. The reference column counts explicit results paths in historical Markdown files. Zero includes files outside the results directory.</p>
<div class="controls"><input type="search" id="query" placeholder="Find a path or study number" aria-label="Find a file">
<select id="area" aria-label="Directory"><option value="">All directories</option>
<option>docs/</option><option>results/</option><option>scripts/</option><option>tests/</option><option>src/</option><option>models/</option><option>runs/</option></select>
<p><button id="prev">Previous</button><button id="next">Next</button> <span id="status" aria-live="polite"></span></p></div>
<div class="scroll"><table><thead><tr><th>Path</th><th>Bytes</th><th>Versions</th><th>References</th><th>Git blob</th></tr></thead><tbody id="files"></tbody></table></div>""")
        output.append("</section>")
    compact = json.dumps(index, separators=(",", ":")).replace("<", r"\u003c")
    output.append(
        f'</main><script id="history" type="application/json">{compact}</script><script>{SEARCH}</script></html>'
    )
    Path("output/paper/supplement.html").write_text("".join(output))


if __name__ == "__main__":
    build()
