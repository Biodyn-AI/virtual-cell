"""Typeset the internal article from the editable manuscript and verified score files."""

import json
import re
from html import escape
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

INK, DARK, TEAL, ORANGE, GRAY, PALE, LINE = map(
    colors.HexColor,
    ["#142e3e", "#213442", "#007367", "#a34925", "#456474", "#edf5f4", "#c7d7da"],
)
WIDTH, HEIGHT = A4
MARGIN = 49
SPAN = WIDTH - 2 * MARGIN
FONTS = {"Body": "Serif", "Header": "Sans-Bold", "Label": "Sans", "Heavy": "Serif-Bold"}
SECTIONS = [
    "Abstract",
    "Study design",
    "Surface proteins",
    "RNA",
    "Genetic fitness",
    "Microscopy",
    "Metabolism",
    "Mechanism",
    "Discussion",
    "Limitations",
    "Methods",
    "Sources",
]
WIDTHS = {
    2: [0.20, 0.44, 0.36],
    4: [0.35, 0.16, 0.16, 0.16, 0.17],
    5: [0.54, 0.23, 0.23],
    8: [0.235, 0.085, 0.13, 0.14, 0.15, 0.26],
    9: [0.56, 0.19, 0.25],
}


def read(key):
    return json.loads(Path(f"results/paper_{key}.json").read_text())


def text_at(c, x, y, label, font="Label", size=8.5, color=GRAY, align="left"):
    c.setFillColor(color)
    c.setFont(font, size)
    {"left": c.drawString, "center": c.drawCentredString, "right": c.drawRightString}[
        align
    ](x, y, str(label))


def line(c, x, y, end, z, color=LINE, width=0.55):
    c.setStrokeColor(color)
    c.setLineWidth(width)
    c.line(x, y, end, z)


def forest(c, key):
    if key == "protein":
        source = read("protein")["sites"]
        rows = []
        for site, s in source.items():
            value = s["paired"]["gain_vs_pair_pct"]
            label = (
                "UCSF HCC" if site == "HCC" else site
            ) + f"   n = {s['participants']}"
            rows.append((label, value["estimate"], *value["interval95"]))
        ticks = [0, 2, 4, 6, 8]
        title = "Reduction in distribution loss (%)"
    else:
        source = read("rna")["by_line"]
        rows = []
        for label, s in zip(["DU145", "LNCaP"], source.values()):
            measure = "1114_cross_order_vs_mean"
            rows.append((label, s["means"][measure], *s["intervals"][measure]))
        ticks = [-0.004, -0.002, 0, 0.002, 0.004]
        title = "Paired reduction in mean squared error"

    def fmt(x):
        return (f"{x:.2f}" if key == "protein" else f"{x:+.6f}").replace("-", "−")

    def axis(v):
        return 106 + (v - ticks[0]) / (ticks[-1] - ticks[0]) * (
            209 if key == "rna" else 264
        )

    top = 26 + len(rows) * 20
    text_at(c, 0, top + 8, title, "Header", 9, TEAL)
    text_at(c, SPAN, top + 8, "Estimate  [95% interval]", "Header", 8, GRAY, "right")
    for num in ticks:
        x = axis(num)
        line(c, x, 22, x, top, GRAY if num == 0 else LINE)
        text_at(c, x, 9, str(num).replace("-", "−"), size=7.6, align="center")
    for i, (name, mid, lo, hi) in enumerate(rows):
        y = top - 10 - 20 * i
        color = TEAL if mid > 0 else ORANGE
        if key == "protein" and i == 2:
            line(c, 0, y + 10, SPAN, y + 10)
        text_at(c, 0, y - 3, name, "Label", 8.4, INK)
        line(c, axis(lo), y, axis(hi), y, color, 1.8)
        c.setFillColor(color)
        c.circle(axis(mid), y, 3.2, stroke=0, fill=1)
        text_at(
            c,
            SPAN,
            y - 2.7,
            f"{fmt(mid)}  [{fmt(lo)}, {fmt(hi)}]",
            "Label",
            8.1,
            INK,
            "right",
        )


def pilot_plot(c):
    values = read("live")
    text_at(c, 0, 116, "Reduction in log area change error (%)", "Header", 9, TEAL)
    for i in [0, 10, 20]:
        y = 20 + 3.45 * i
        line(c, 28, y, SPAN - 10, y)
        text_at(c, 18, y - 3, i, align="right")
    for i, n in enumerate([0, 1, 2, 4]):
        x = 55 + n * 94
        text_at(c, x, 6, n, align="center")
        for site, offset, color in [("Colorado", -8, TEAL), ("Turku", 8, ORANGE)]:
            if not n:
                c.setFillColor(color)
                c.circle(x + offset, 20, 2.4, stroke=0, fill=1)
                continue
            gain = values[site + "/area"]["pilots"][str(n)]["gain"]["gain_pct"]
            c.setFillColor(color)
            c.rect(x + offset - 7, 20, 14, gain * 3.45, stroke=0, fill=1)
            text_at(
                c,
                x + offset + (-3 if offset < 0 else 3),
                23 + gain * 3.45,
                f"{gain:.1f}",
                size=7.6,
                color=color,
                align="center",
            )
    text_at(c, SPAN, 6, "Origins", align="right")
    text_at(c, 274, 116, "Colorado", "Header", 8.6, TEAL)
    text_at(c, 344, 116, "Turku", "Header", 8.6, ORANGE)


def citrate_plot(c):
    programs = read("development")["programs"]
    primary = read("citrate")
    rows = [(k + "  ·  development", v) for k, v in programs.items()]
    rows += [(k + "  ·  later study", v["means"]) for k, v in primary.items()]
    text_at(c, 0, 150, "Total variation", "Header", 9, INK)
    for i, (s, color) in enumerate([("Rescale only", GRAY), ("Full adjustment", TEAL)]):
        c.setFillColor(color)
        c.circle(275 + i * 111, 153, 3, stroke=0, fill=1)
        text_at(c, 282 + i * 111, 150, s, "Header", 8, color)
    for n in range(5):
        x = 165 + 77 * n
        line(c, x, 21, x, 141)
        text_at(c, x, 8, f"{0.02 * n:.2f}", size=7.7, align="center")
    for i, (name, row) in enumerate(rows):
        y = 132 - i * 17
        if i == 5:
            line(c, 0, y + 8.5, SPAN, y + 8.5)
        text_at(c, 0, y - 3, name, "Header" if i >= 5 else "Label", 8.3, INK)
        a, b = [165 + row[k] * 3850 for k in ("mass_adjusted", "measured")]
        line(c, a, y, b, y, LINE, 2.5)
        for x, color in [(a, GRAY), (b, TEAL)]:
            c.setFillColor(color)
            c.circle(x, y, 3.2, stroke=0, fill=1)


def figure(c, name):
    if name in ("protein", "rna"):
        forest(c, name)
    elif name == "live":
        pilot_plot(c)
    elif name == "citrate":
        citrate_plot(c)
    else:
        raise ValueError(name)


def paragraph(body, font, size, leading, color, alignment=0):
    markup = escape(body)
    markup = re.sub(
        r"(doi.org/10\.\d+/[\w.-]+)",
        r'<link color="#006c65" href="https://\1">\1</link>',
        markup,
    )
    markup = markup.replace(
        "GSE199800",
        '<link color="#006c65" href="https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE199800">GSE199800</link>',
    )
    return Paragraph(
        markup,
        ParagraphStyle(
            "copy",
            fontName=font,
            fontSize=size,
            leading=leading,
            textColor=color,
            alignment=alignment,
        ),
    )


def table(block, number):
    cells = [[v.strip() for v in s.strip("|").split("|")] for s in block.splitlines()]
    cells.pop(1)
    matrix = []
    for i, rec in enumerate(cells):
        matrix.append(
            [
                paragraph(
                    t,
                    "Header" if not i else "Label",
                    8.35 if i else 8.15,
                    11.3,
                    DARK if i else colors.white,
                    0 if j == 0 or number == 2 else 2,
                )
                for j, t in enumerate(rec)
            ]
        )
    item = Table(matrix, colWidths=[SPAN * w for w in WIDTHS[number]])
    item.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), INK),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [PALE, colors.white]),
                ("LINEBELOW", (0, -1), (-1, -1), 0.6, LINE),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return item


def layout(blocks, number, size):
    contents = []
    for block in blocks:
        if block.startswith("# "):
            sz = 24 if number == 1 else 20
            item, space = paragraph(block[2:], "Heavy", sz, sz * 1.17, INK), 13
        elif block.startswith("## "):
            item, space = paragraph(block[3:], "Header", 12.1, 15, TEAL), 6
        elif block.startswith("**"):
            item, space = paragraph(block.strip("*"), "Label", 12, 16, GRAY), 15
        elif block.startswith("> "):
            item, space = paragraph(block[2:], "Label", 8.65, 11.7, GRAY), 12
        elif block.startswith("|"):
            item, space = table(block, number), 8
        elif block.startswith("<!-- figure "):
            name = block.split()[2]
            contents.append(
                (
                    name,
                    {"live": 133, "citrate": 167, "rna": 90, "protein": 132}[name],
                    4,
                )
            )
            continue
        elif re.match(r"\[\d+\]", block):
            item, space = paragraph(block, "Label", 8.95, 12, INK), 7
        else:
            item, space = paragraph(block, "Body", size, 1.43 * size, DARK), 10
        contents.append((item, item.wrap(SPAN, 800)[1], space))
    return contents


def render(pages, output):
    for k, font in FONTS.items():
        name = "DejaVu" + font + ".ttf"
        path = next(
            p
            for base in ["/Library/Fonts", "/usr/share/fonts/truetype/dejavu"]
            if (p := Path(base) / name).exists()
        )
        pdfmetrics.registerFont(TTFont(k, str(path)))
    pdf = canvas.Canvas(str(output), pagesize=A4, invariant=True)
    pdf.setAuthor("Virtual human cell project • internal working draft")
    pdf.setTitle(pages[0].splitlines()[0][2:])
    if len(pages) != len(SECTIONS):
        raise ValueError("Unexpected manuscript page count")
    for n, (page, label) in enumerate(zip(pages, SECTIONS), 1):
        pdf.bookmarkPage(str(n))
        pdf.addOutlineEntry(label, str(n))
        blocks = page.strip().split("\n\n")
        for step in range(19):
            size = 10.65 - 0.1 * step
            items = layout(blocks, n, size)
            height = sum(h + pad for _, h, pad in items) - items[-1][2]
            if height <= HEIGHT - 124:
                break
        else:
            raise ValueError(f"Overflow on page {n} ({height})")
        print(n, round(size, 2), round(height))
        text_at(
            pdf,
            MARGIN,
            HEIGHT - 36,
            "VIRTUAL HUMAN CELL     /     RESEARCH ARTICLE",
            "Header",
            8.2,
            TEAL,
        )
        text_at(
            pdf,
            WIDTH - MARGIN,
            HEIGHT - 36,
            label.upper(),
            "Header",
            8.2,
            GRAY,
            "right",
        )
        line(pdf, MARGIN, HEIGHT - 45, WIDTH - MARGIN, HEIGHT - 45, TEAL, 1.2)
        y = HEIGHT - 62
        for item, h, pad in items:
            y -= h
            if isinstance(item, str):
                pdf.saveState()
                pdf.translate(MARGIN, y)
                figure(pdf, item)
                pdf.restoreState()
            else:
                item.drawOn(pdf, MARGIN, y)
            y -= pad
        line(pdf, MARGIN, 43, WIDTH - MARGIN, 43)
        text_at(
            pdf,
            MARGIN,
            26,
            "Internal draft     /     Retrospective synthesis     /     Through study 1136",
            size=8,
        )
        text_at(
            pdf,
            WIDTH - MARGIN,
            26,
            f"{n:02d}   /   {len(pages)}",
            "Header",
            8,
            INK,
            "right",
        )
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    source = Path("docs/paper_manuscript.md").read_text().strip().split("\n---\n")
    output = Path("output/paper/virtual_cell.pdf")
    output.parent.mkdir(exist_ok=True, parents=True)
    render(source, output)
