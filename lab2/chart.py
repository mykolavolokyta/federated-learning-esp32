"""Create the report chart directly from the three server journals."""
from pathlib import Path
import json
base=Path(__file__).resolve().parent
svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="570" viewBox="0 0 1000 570">',
     '<title>Точність на test.bin за раундами</title><rect width="100%" height="100%" fill="white"/>',
     '<g font-family="Arial,sans-serif" font-size="18" fill="#1b3446">']
def text(x,y,t,anchor="middle"):
    svg.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}">{t}</text>')
def line(x,y,u,v,color="#d9e3e7"):
    svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="1.5"/>')
text(28,34,"Точність на 359 тестових зображеннях, %","start")
for y in range(0,101,10):
    line(80,462-4*y,950,462-4*y)
    text(65,468-4*y,y,"end")
for i in range(11):
    text(80+i*87,490,i)
line(341,62,341,462,"#526c79")
text(349,264,"Від’єднання після раунду 3","start")
for idx,(mode,color,title,dash) in enumerate([("A","#285799","А. Лише ESP32",""),("B","#007762","Б. Чотири вузли",""),("D","#bc4317","Г. Втрата плати","10 6")]):
    rows=[json.loads(x) for x in (base/"results"/mode/"rounds.jsonl").read_text().splitlines()]
    assert len(rows)==11
    points=[(80+87*r["round"],462-400*r["acc"]) for r in rows]
    coords=" ".join(f"{x},{y:.2f}" for x,y in points)
    style=f'stroke-dasharray="{dash}"' if dash else ""
    svg.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="4" fill="none" {style}/>')
    for x,y in points:
        svg.append(f'<circle cx="{x}" cy="{y:.2f}" r="{4 if dash else 6}" fill="{color}"/>')
    x=75+idx*279
    svg.append(f'<path d="M{x} 538 h45" stroke="{color}" stroke-width="5" {style}/>')
    text(x+55,544,title,"start")
text(952,517,"Раунд","end")
svg.append('</g></svg>')
(base.parent/"docs"/"lab2-accuracy.svg").write_text("\n".join(svg),encoding="utf8")
