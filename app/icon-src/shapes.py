import math
from PIL import Image, ImageDraw
def squircle_mask(S, inset, n=5.0, ss=4):
    """Apple-style continuous-corner squircle (superellipse) mask."""
    B=S*ss; m=Image.new("L",(B,B),0); d=ImageDraw.Draw(m)
    c=B/2; r=(S-2*inset)*ss/2; pts=[]
    for i in range(2000):
        t=2*math.pi*i/2000; ct,st=math.cos(t),math.sin(t)
        x=c+r*math.copysign(abs(ct)**(2/n),ct); y=c+r*math.copysign(abs(st)**(2/n),st)
        pts.append((x,y))
    d.polygon(pts,fill=255)
    return m.resize((S,S),Image.LANCZOS)
