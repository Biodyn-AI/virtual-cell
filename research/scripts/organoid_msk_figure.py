"""Read the displayed MSK Figure 3C calls and exact reported Table 1 values from two independent source formats."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import subprocess
import xml.etree.ElementTree as ET

from PIL import Image

GREY=(170,170,170)
MODELS=['PCA2','PCA12','PCA8','PCA11','PCA20','PCA3','PCA17','PCA18','PCA14','LuCap49','PCA10','PCA4','PCA1','PCA16','PCA15']
GENES=['AR','RUNX1','FOXA1','FOXA2','SOX2','MYCL','PROX1','ASCL1','NEUROD1','TCF4','TBX3','EHF','GRHL2','AHR','HNF4A','IKZF1','SOX11','ARNTL2','ZNF98','IRX4','KLF15']

def call(rgb):
    if rgb==GREY:return 'unmarked'
    if rgb[0]>rgb[2]:return 'negative'
    if rgb[2]>rgb[0]:return 'positive'
    return 'unresolved'


def checked_cell(beta,wald):
    status=call(beta)
    if (status=='unmarked')!=(wald==GREY):raise ValueError('The two native heatmaps disagree about the presence of a mark')
    return int(status!='unmarked'),None if status=='unresolved' else int(status=='negative'),status


def pvalue(text):
    return float(text.replace('−','-').replace('×10','e').replace('x10','e'))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path,columns,rows):
    with path.open('w',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns);writer.writerows(rows)


def labels(page):
    words=page.get_text('words')
    rows=sorted([((w[1]+w[3])/2,w[4]) for w in words if abs(w[2]-60.15)<.6 and 250<w[1]<443])
    columns=sorted([((w[0]+w[2])/2,w[4]) for w in words if 220<w[1]<240 and 253<w[3]<254 and w[4] in MODELS])
    if [v for _,v in rows]!=GENES or [v for _,v in columns]!=MODELS*2:
        raise ValueError('Figure labels or ordering differs from the original publication')
    return rows,columns


def rgb(draw):
    return tuple(round(v*255) for v in draw['fill'])


def extract(source,out):
    import pymupdf
    out.mkdir(parents=True,exist_ok=True)
    tree=ET.parse(source/'article.xml')
    fig=tree.find(".//fig[@id='F3']")
    href=fig.find('graphic').get('{http://www.w3.org/1999/xlink}href')
    if not href.endswith('f0005.jpg'):raise ValueError('Unexpected graphic source for Figure 3')
    pdf=source/'main.pdf'
    document=pymupdf.open(pdf)
    page=document[59];rows,columns=labels(page)
    draws=page.get_drawings()
    # The PDF retains 630 distinct, stroked, colour-filled rectangles in the two 21 × 15 heatmaps.
    boxes=[d for d in draws if d['type']=='fs' and 60<d['rect'].x0<340 and 245<d['rect'].y0<447
           and abs(d['rect'].width-7.965)<.02 and abs(d['rect'].height-8.66)<.02]
    if len(boxes)!=len(rows)*len(columns):raise ValueError('Missing source heatmap cells')
    native={}
    for box in boxes:
        rect=box['rect'];x=(rect.x0+rect.x1)/2;y=(rect.y0+rect.y1)/2
        ri=min(range(len(rows)),key=lambda i:abs(rows[i][0]-y))
        ci=min(range(len(columns)),key=lambda i:abs(columns[i][0]-x))
        if (ri,ci) in native or abs(rows[ri][0]-y)>1 or abs(columns[ci][0]-x)>1:
            raise ValueError('Heatmap cell has no unique row and model label')
        native[ri,ci]=(rgb(box),x,y)
    # Locate the actual zero tick and show that every swatch above it is blue, and every lower swatch red.
    ticks=sorted(d['rect'].y0 for d in draws if d['type']=='s' and 340<d['rect'].x0<340.2
        and abs(d['rect'].width-1.387)<.015 and 317<d['rect'].y0<353)
    if len(ticks)!=5:raise ValueError('Unexpected beta legend ticks')
    zero=ticks[1]
    swatches=[d for d in draws if d['type']=='fs' and 340<d['rect'].x0<340.2 and abs(d['rect'].width-6.927)<.02
              and 317<d['rect'].y0<353 and d['rect'].height>.30]
    for sw in swatches:
        rect=sw['rect'];shade=rgb(sw)
        expected='positive' if rect.y1<zero else 'negative' if rect.y0>zero else 'unresolved'
        if call(shade)!=expected:raise ValueError('Diverging hue and signed PDF legend disagree')
    prefix=out/'figure3_poppler'
    subprocess.run(['pdftoppm','-f','60','-l','60','-singlefile','-r','144','-png',str(pdf),str(prefix)],check=True)
    image=Image.open(prefix.with_suffix('.png')).convert('RGB')
    # The independent PMC JPEG provides a second publication rendering and the manually read axis ordering.
    jpeg=Image.open(source/'figure3_f0005.jpg').convert('RGB')
    if jpeg.size!=(653,839):raise ValueError('Different PMC figure resolution')
    xbeta=[56,66,76,85,94,103,114,123,133,144,153,162,173,182,193]
    xwald=[218,228,237,246,255,265,275,284,295,305,314,323,334,343,354]
    yjpeg=[267,277,286,296,305,315,325,335,345,355,369,379,389,399,409,418,428,438,448,457,467]
    results={};tiles=[];jpeg_checks=0
    for ri,gene in enumerate(GENES):
        for ci,model in enumerate(MODELS):
            beta,x,y=native[ri,ci];wald,wx,wy=native[ri,ci+len(MODELS)]
            info=checked_cell(beta,wald);results[model,gene]=info
            for (shade,px,py,jx) in [(beta,x,y,xbeta[ci]),(wald,wx,wy,xwald[ci])]:
                pixel=image.getpixel((round(px*2),round(py*2)))
                isblank=max(abs(c-170) for c in pixel)<12
                if isblank!=(shade==GREY):raise ValueError('PDF renderer disagrees on mark presence')
                if px==x and not isblank and call(pixel)!=info[2]:
                    raise ValueError('Independently rasterized beta sign and native color disagree')
                # A 3×3 centre median resists JPEG ringing and colour subsampling around grid lines.
                samples=[jpeg.getpixel((jx+dx,yjpeg[ri]+dy)) for dx in (-1,0,1) for dy in (-1,0,1)]
                median=tuple(sorted(s[k] for s in samples)[4] for k in range(3))
                jblank=max(abs(c-170) for c in median)<23
                if jblank!=(shade==GREY):raise ValueError(f'Independent JPEG disagrees at {gene}/{model} {median} {shade}')
                jpeg_checks+=1
            tiles.append([model,gene,*info,*beta,*wald,x,y,wx,wy])
    wide=lambda i:[[m,*[results[m,g][i] for g in GENES]] for m in MODELS]
    write_csv(out/'figure3c_displayed.csv',['PDO',*GENES],wide(0))
    write_csv(out/'figure3c_negative.csv',['PDO',*GENES],wide(1))
    write_csv(out/'figure3c_audit.csv',['PDO','gene','displayed','displayed_negative_beta','beta_sign','beta_r','beta_g','beta_b',
              'wald_r','wald_g','wald_b','beta_center_x','beta_center_y','wald_center_x','wald_center_y'],tiles)
    xml_rows=[]
    for tr in tree.findall(".//table-wrap[@id='T1']//tbody/tr"):
        m,g,b,p,sub=[''.join(cell.itertext()).strip() for cell in tr.findall('td')]
        xml_rows.append((m,g,b.replace('−','-'),pvalue(p),sub,p))
    text=subprocess.check_output(['pdftotext','-layout','-f','57','-l','57',str(pdf),'-'],text=True)
    pdf_rows=re.findall(r'^\s*(PCA\d+|LuCap49)\s+(\S+)\s+([-−]\d+\.\d+)\s+(\d+\.\d+[×x]10[-−]\d+)\s+(\S+)\s*$',text,re.M)
    if [(m,g,b.replace('−','-'),pvalue(p),sub) for m,g,b,p,sub in pdf_rows]!=[r[:5] for r in xml_rows]:
        raise ValueError('Table 1 native PDF and JATS observations differ')
    write_csv(out/'table1_exact.csv',['PDO','gene','beta','wald_p','subtype','published_p'],xml_rows)
    common=[r for r in xml_rows if (r[0],r[1]) in results]
    info=dict(graphic=href,original_pdf_page=60,table1_pdf_page=57,pdf_sha256=sha(pdf),jats_sha256=sha(source/'article.xml'),
        jpeg_sha256=sha(source/'figure3_f0005.jpg'),pdf_vector_boxes=len(boxes),independent_jpeg_matches=jpeg_checks,
        independent_poppler_matches=len(boxes),independent_poppler_signed_marks=sum(r[0] for r in results.values()),
        minimum_displayed_red_blue_channel_difference=min(abs(r[5]-r[7]) for r in tiles if r[2]),
        beta_zero_tick_pdf_y=zero,models=MODELS,genes=GENES,
        orientation='Rows are organoid model names and columns are displayed gene symbols.',
        displayed_note='A 1 is any colored entry in both native heatmaps. A 0 is an unmarked gray cell.',
        negative_note='Among displayed cells, 1 means negative-sign beta, 0 positive, and empty means unresolved. Gray cells are 0 for the displayed negative-call indicator. Empty or gray never implies a quantitative zero effect.',
        counts={k:sum(r[2]==k for r in results.values()) for k in ['negative','positive','unresolved','unmarked']},
        exact_table_observations=len(xml_rows),table_rows_on_figure=len(common),
        table_rows_marked=sum(results[r[0],r[1]][0] for r in common),
        table_rows_confirmed_negative=sum(results[r[0],r[1]][2]=='negative' for r in common),
        table_rows_marked_with_p_ge_001=sum(results[r[0],r[1]][0] and r[3]>=.01 for r in common),
        files={f.name:sha(f) for f in out.glob('*.csv')})
    (out/'extraction.json').write_text(json.dumps(info,indent=2)+'\n')
    print(info['counts'],len(xml_rows),len(common),info['table_rows_marked_with_p_ge_001'])


if __name__=='__main__':
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('source',type=Path);a.add_argument('out',type=Path)
    opt=a.parse_args();extract(opt.source,opt.out)
