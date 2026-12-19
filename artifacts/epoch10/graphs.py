"""Render the archived history as presentation-size PNGs using Pillow."""
from pathlib import Path
import json
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).parent
history = json.loads((root / 'history.json').read_text())
ink, grey = '#14352d', '#4d6962'
def label(x, y, s, size=24, color=ink, anchor='lm', bold=False):
    font = ImageFont.truetype('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf', size)
    draw.text((x,y),s,font=font,fill=color,anchor=anchor)

for loss in [False, True]:
    img = Image.new('RGB',(1600,900),'#f8fbf8')
    draw = ImageDraw.Draw(img)
    label(85,65,'AGRINet    /    rgb-known-v4    /    CPU training',24,grey)
    label(85,140,'Training loss' if loss else 'Validation performance',54,bold=True)
    label(85,205,'Disease cross-entropy   ·   54,167 training images' if loss else
          '11,615 validation images   ·   56 classes   ·   Known crop',26,grey)
    lo,hi,step = (1.4,3.4,.4) if loss else (20,80,10)
    def y(value):return 760-460*(value-lo)/(hi-lo)
    def x(i):return 165+i*143
    for i in range(round((hi-lo)/step)+1):
        v=lo+i*step
        draw.line((165,y(v),1452,y(v)),fill='#ccdcd6',width=2)
        label(140,y(v),f'{v:.1f}' if loss else f'{v:.0f}%',22,grey,'rm')
    for i in range(10):label(x(i),800,str(i+1),24,grey,'mm')
    label(808,851,'Epoch',23,grey,'mm')
    lines = [('train_loss','Loss','#225e50')] if loss else [
        ('validation_accuracy','Accuracy','#087754'),('macro_f1','Macro F1','#3053a2')]
    for j,(key,name,color) in enumerate(lines):
        label(1100+220*j,209,name,26,color,bold=True)
        points=[(x(i),y(r[key]*(1 if loss else 100))) for i,r in enumerate(history)]
        draw.line(points,fill=color,width=6)
        for i,(xx,yy) in enumerate(points):
            draw.ellipse((xx-8,yy-8,xx+8,yy+8),fill=color)
            value=history[i][key]
            label(xx+(30 if (loss or j) and i==1 else 0),yy+(31 if j else -31),f'{value:.4f}' if loss else f'{value:.2%}',22,color,'mm',True)
    img.save(root/('loss.png' if loss else 'validation.png'))
