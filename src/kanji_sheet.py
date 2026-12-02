"""Render a grade-level sheet and optional numbered proof sheets."""
from catalog_data import load_catalog
import argparse
from pathlib import Path
import json
import numpy as np
from fontTools.svgLib.path import parse_path
from PIL import Image, ImageDraw, ImageFont
from geometry import fit_reference,SamplingPen
from winding_mask import winding_mask

def main():
    here=Path(__file__).parent
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=here/'combined.json')
    p.add_argument('--font',required=True)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--grade',type=int,choices=range(1,7),default=1)
    p.add_argument('--review',type=Path)
    a=p.parse_args(); data=load_catalog(a.data); ref=json.loads((here/'education-source.json').read_text('utf8'))
    letters=data['groups'][f'grade{a.grade}']
    rows=(len(letters)+9)//10
    height=162+151*rows
    scale=2
    sheet=Image.new('RGB',(1600*scale,height*scale),'white');draw=ImageDraw.Draw(sheet)
    def title(pos,s,size,weight=400):
        f=ImageFont.truetype(a.font,size*scale);f.set_variation_by_axes([weight]);draw.text(tuple(n*scale for n in pos),s,font=f,fill='#383a3b',anchor='lm')
    title((42,55),f'小学{a.grade}年生の漢字',37,600);title((1190,55),f'{len(letters)}字  ／  Noto Sans JP Regular',18)
    draw.line((80,190,3120,190),fill='#d1d3d1',width=2)
    page=None;small=ImageFont.truetype(a.font,20)
    for n,c in enumerate(letters):
        g=data['glyphs'][c];pen=SamplingPen();parse_path(g['outline'],pen)
        co=[np.asarray(x) for x in pen.paths]
        mask=winding_mask(co,720,3)
        im=Image.fromarray(np.where(mask,114,255).astype('uint8')).convert('RGB')
        dots=ImageDraw.Draw(im)
        for pts,rs in zip(g['strokes'],g['radii']):
            for (x,y),r in zip(np.array(pts).reshape(-1,2),rs):dots.ellipse(tuple(v*3 for v in (x-r,y-r,x+r,y+r)),fill='#e01823')
        box=(55,55,665,665);size=288
        sheet.paste(im.crop(box).resize((size,size),Image.Resampling.LANCZOS),(84+(n%10)*305,215+(n//10)*302))
        if a.review:
            a.review.mkdir(exist_ok=True,parents=True)
            if n%20==0:page=Image.new('RGB',(1250,688),'white')
            x=n%5*250;y=(n%20)//5*172
            tile=Image.fromarray(np.where(mask,150,255).astype('uint8')).convert('RGB').resize((126,126),Image.Resampling.LANCZOS)
            page.paste(tile,(x,y+27)); dr=ImageDraw.Draw(page);dr.text((x+4,y),c,font=small,fill='#292929')
            paths=fit_reference(ref['characters'][c],co)
            def mark(pt,i,kind,dx):
                px=x+dx+pt[0]*126/240;py=y+27+pt[1]*126/240
                color=('#0046a2','#cb1429')[kind]
                dr.ellipse((px-2,py-2,px+2,py+2),fill=color)
                dr.text((px+(-4 if kind==0 else 4),py-5),str(i+1),anchor='mm',font=ImageFont.load_default(9),fill=color)
            for i,(p,stroke) in enumerate(zip(paths,g['strokes'])):
                dr.line([tuple(v) for v in p*126/240+[x+124,y+27]],fill='#444444',width=1)
                for k in range(2):
                    mark(np.array(stroke[2*k:2*k+2]),i,k,0);mark(p[-1 if k else 0],i,k,124)
            if n%20==19 or n+1==len(letters):page.save(a.review/f'grade{a.grade}-proof-{n//20+1}.png')
    title((42,height-30),'赤い点は各画の始点・終点　　配列順は文部科学省「学年別漢字配当表」に準拠',15)
    title((990,height-30),'筆順資料  KanjiVG  /  Ulrich Apel and contributors  /  CC BY-SA 3.0',13)
    sheet.save(a.output,dpi=(192,192))
if __name__=='__main__':main()
