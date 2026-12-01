"""Vector finishing of the gpt-image-2.5 framework concept; no experiment changes."""
from pathlib import Path
import hashlib, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, Rectangle, FancyArrowPatch

OUT = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'ps.fonttype':42,
                     'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
fig = plt.figure(figsize=(18, 10), facecolor='white')
ax = fig.add_axes([0,0,1,1]); ax.set_xlim(0,1800); ax.set_ylim(1000,0); ax.axis('off')
ink='#182C43'; blue='#397DB5'; teal='#14867E'; amber='#C28224'; gray='#8D98A5'
bluefill='#F0F6FC'; tealfill='#EFF8F6'; amberfill='#FFF7EA'; grayfill='#F4F6F8'

def text(x,y,s,size=20,weight='normal',color=ink,ha='center',va='center'):
    return ax.text(x,y,s,fontsize=size*.85,fontweight=weight,color=color,ha=ha,va=va,
                   linespacing=1.22,zorder=8)
def box(x,y,w,h,edge=gray,fill='white',lw=1.5,r=11):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f'round,pad=0,rounding_size={r}',
                    linewidth=lw,edgecolor=edge,facecolor=fill,zorder=2))
def path(points,color=ink,lw=1.6,arrow=True,z=4):
    if len(points)>2:
        a=np.array(points[:-1]);ax.plot(a[:,0],a[:,1],color=color,lw=lw,zorder=z)
    if arrow:
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',
                            mutation_scale=14,linewidth=lw,color=color,
                            shrinkA=0,shrinkB=0,zorder=z))
    else:
        a=np.array(points);ax.plot(a[:,0],a[:,1],color=color,lw=lw,zorder=z)
def plus(x,y,r=20):
    ax.add_patch(Circle((x,y),r,facecolor='white',edgecolor=ink,lw=1.6,zorder=6))
    text(x,y-1,'+',29)
def trace(x,y,w,h,values,color=teal,nodes=False):
    v=np.array(values);xx=np.linspace(x,x+w,len(v));yy=y+h*(1-v)
    ax.plot(xx,yy,color=color,lw=1.8,zorder=5)
    if nodes:ax.scatter(xx,yy,s=24,c='white',edgecolors=color,linewidths=1.3,zorder=6)
    return xx,yy

# (a) Overall forecast path.
text(40,40,'(a)  Forecasting framework',28,'bold',ha='left')
text(42,87,'00 UTC issue · available after 15 h',18,ha='left')
box(40,110,300,135,blue,bluefill)
text(190,136,'Hourly NWP',22,'bold')
wind=[.25,.40,.52,.68,.85,.67,.46,.33]
trace(65,164,250,43,wind,blue,True)
text(190,226,'8 hourly forecast nodes',17)
box(375,130,145,90,blue,bluefill)
text(447.5,175,'Linear\nweather\nencoding',20,'bold')
box(555,130,150,90,blue,bluefill)
text(630,159,'Linear\ninterpolation',17,'bold')
text(630,201,'1 h → 15 min',17)
path([(340,175),(375,175)]);path([(520,175),(555,175)])
path([(705,175),(855,175)])
text(779,143,r'Base queries $Q_0$',16)
plus(875,175)
path([(895,175),(1025,175)])
text(958,122,r'$Q=Q_0+\Delta Q$',20)
box(740,245,265,70,amber,amberfill,1.8)
text(872.5,268,'History–weather',20,'bold')
text(872.5,293,'query calibration (b)',18)
path([(875,245),(875,195)],amber,2)
text(910,224,r'$\Delta Q$',21)

box(40,280,300,135,teal,tealfill)
text(190,304,'Observed power history',18,'bold')
hist=[.34,.39,.31,.42,.36,.52,.49,.56,.40,.45,.61,.55,.45,.42,.53,.66,.61,.72,.69,.65,.77,.73,.80,.76]
xx,yy=trace(65,332,250,43,hist,teal)
ax.plot([315,315],[328,384],color=ink,lw=1.1,zorder=5)
ax.scatter([xx[-1]],[yy[-1]],s=26,c=teal,zorder=7)
text(168,399,'24 samples · 15 min',16)
text(316,400,r'$t_0$',18)
box(375,305,170,80,teal,tealfill)
text(460,345,'History\nencoder',22,'bold')
path([(340,345),(375,345)])
path([(545,345),(1128,345),(1128,275)])
text(783,369,r'History memory $M$',20)

box(1025,150,205,125,gray,grayfill)
text(1127.5,212.5,'History-\nconditioned\ndecoder',21,'bold')
path([(1230,210),(1330,210)])
text(1282,175,r'$\Delta\hat{P}$',22)
text(1282,143,'Power change',16)
plus(1350,210)
path([(315,384),(315,445),(1350,445),(1350,230)],teal,1.9)
text(862,425,r'Current power $P_0$',20,color=teal)
path([(1370,210),(1435,210)])
box(1435,120,325,230,blue,bluefill)
text(1597.5,147,'15-min power forecast',21,'bold')
pred=[.17,.22,.26,.32,.37,.40,.42,.43,.42,.42,.45,.49,.51,.53,.55,.54,.56,.61,.64,.65,.66,.69,.72,.74,.77]
px,py=trace(1460,181,275,82,pred,teal,True)
ax.plot([1460,1735],[271,271],color=ink,lw=.9,zorder=5)
text(1460,286,'0 h',15);text(1597,286,'3 h',15);text(1735,286,'6 h',15)
text(1476,py[0]-20,r'$P_0$',18)
text(1597.5,309,'24 steps · 0–6 h',17)
text(1597.5,333,r'$\hat{P}_k=P_0+\Delta\hat{P}_k$',22)

# (b) Mechanism zoom: direct window/context routes, one history encoder.
ax.plot([40,1760],[478,478],color='#D8DEE5',lw=1)
text(40,511,'(b)  Joint history–weather query calibration',27,'bold',ha='left')
box(40,541,1720,382,amber,'white',1.8,13)
box(60,560,335,87,teal,tealfill)
text(227.5,581,'Full power trajectory',21,'bold')
trace(82,603,290,20,hist,teal)
text(227.5,635,'Recent trajectory shape',16)
box(430,575,150,65,teal,tealfill)
text(505,607.5,'Temporal\nencoder',18,'bold')
path([(395,604),(430,604)])
path([(580,607),(606,607),(606,690),(650,690)])

box(60,663,335,113,blue,bluefill)
text(227.5,685,'Full forecast window',21,'bold')
trace(82,707,290,24,wind,blue,True)
text(227.5,750,'Origin-relative and adjacent\nwind changes',16)
path([(395,716),(650,716)],blue)

box(60,796,335,89,gray,grayfill)
text(227.5,818,'Observed context',21,'bold')
text(227.5,856,'Power, headroom, variability,\nregional observations',16)
path([(395,841),(606,841),(606,742),(650,742)])
box(650,665,190,100,amber,amberfill,1.7)
text(745,715,'Joint\nconditioning',20,'bold')
box(650,815,190,64,gray,grayfill)
text(745,847,'Lead time +\nsubhour phase',17)
path([(745,815),(745,765)])
path([(840,715),(890,715)])

box(890,579,310,273,amber,amberfill)
text(1045,618,'Bounded coefficient\ntrajectories $A$',20,'bold')
t=np.linspace(0,1,120)
for values,color in ((.60+.12*np.sin(t*8-.5)+.04*np.cos(t*17),amber),
                     (.24+.07*np.sin(t*10+1), '#E7AD46')):
    trace(915,680,260,78,values,color)
ax.plot([915,1175],[768,768],color=ink,lw=.9,zorder=4)
for tx,label in ((915,'0 h'),(1045,'3 h'),(1175,'6 h')):text(tx,788,label,16)
text(1045,824,'24 forecast steps',18)
path([(1200,715),(1240,715)],amber,1.7)

box(1240,561,500,322,amber,amberfill,1.1)
text(1490,591,'Low-rank query correction',22,'bold')
text(1490,639,r'$\Delta Q=AB$',30)
for x,y,w,h in ((1288,678,65,132),(1400,722,140,40),(1625,678,75,132)):
    ax.add_patch(Rectangle((x,y),w,h,facecolor='#FBE7C5',edgecolor=amber,lw=1.4,zorder=4))
text(1320.5,744,r'$A$',32);text(1470,742,r'$B$',32);text(1662.5,744,r'$\Delta Q$',30)
text(1377,744,'×',27);text(1577,744,'=',27)
text(1320,829,r'$24 \times r$',17)
text(1470,785,r'$r \times d$',17)
text(1662.5,829,r'$24 \times d$',17)
text(1490,860,r'Shared latent feature basis $B$',18)
text(900,904,r'Zero-initialized correction: $Q=Q_0$ at initialization',18,color='#77551F')
text(900,962,'Power-supervised learning · Inputs available at the forecast origin only',19)

# Save true vectors and a native 5400 x 3000 raster, with the same artwork.
fig.savefig(OUT/'framework_final.svg',format='svg',facecolor='white')
fig.savefig(OUT/'framework_final.pdf',format='pdf',facecolor='white',
            metadata={'Title':'History–weather query calibration framework',
                      'Subject':'gpt-image-2.5 concept with scientific and vector finishing',
                      'Author':'Wind power forecasting research'})
fig.savefig(OUT/'framework_final.png',dpi=300,facecolor='white')
fig.savefig(OUT/'framework_preview.png',dpi=110,facecolor='white')
plt.close(fig)
metadata=json.loads((OUT/'generation_request.json').read_text())
metadata.update({'generation_succeeded':True,'editing_model_sent':'gpt-image-2.5',
 'finishing':'Matplotlib vector redraw from the AI-generated layout; corrected origin and direct-input paths',
 'final_png_pixels':[5400,3000],'final_pdf':'true vector with embedded TrueType fonts',
 'final_svg':'editable text and vector shapes','files':{}})
for name in ('framework.png','framework_refined.png','framework_final.png','framework_final.pdf','framework_final.svg'):
    p=OUT/name
    metadata['files'][name]={'bytes':p.stat().st_size,'sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(OUT/'generation_request.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2))
print('Saved final PNG, vector PDF, editable SVG and preview.')
