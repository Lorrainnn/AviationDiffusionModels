import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
fig,ax=plt.subplots(figsize=(12,8.1));fig.patch.set_facecolor('white');ax.set(xlim=(0,12),ylim=(0,8.1));ax.axis('off')
def box(x,y,w,h,text,fill='white',color='#25313c',size=13):
 ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04,rounding_size=0.12',facecolor=fill,edgecolor='#d9dfe4',lw=.8));ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=size,color=color)
def arrow(x1,y1,x2,y2):ax.annotate('',xy=(x2,y2),xytext=(x1,y1),arrowprops={'arrowstyle':'->','color':'#687581','lw':1.4})
ax.add_patch(FancyBboxPatch((.12,.18),11.76,7.73,boxstyle='round,pad=0.02,rounding_size=.18',facecolor='#fcfcfd',edgecolor='#d9dfe4',lw=.9))
ax.text(.4,7.45,'Experiment A - ADS-B-only baseline',fontsize=14,color='#356a9b');box(.45,6.47,3.0,.62,'ADS-B history');box(5.1,6.47,2.5,.62,'DiT + CFM');box(9,6.47,2.35,.62,'Future trajectory');arrow(3.55,6.78,4.94,6.78);arrow(7.72,6.78,8.86,6.78)
for y in [6.05,3.3]:ax.plot([.4,11.6],[y,y],color='#d9dfe4',lw=.8)
for label,top,train,col in [('B',5.58,False,'#cd8528'),('C',2.86,True,'#198476')]:
 ax.text(.4,top,f'Experiment {label} - '+('Fine-tuned BERT' if train else 'Frozen BERT'),fontsize=14,color=col)
 yy=top-1.02;box(.45,yy,2.9,.57,'ADS-B history');box(.45,yy-.81,1.35,.57,'ATC text',size=12);box(2.17,yy-.81,1.65,.57,'Trainable BERT' if train else 'Frozen BERT',fill='#198476' if train else 'white',color='white' if train else '#25313c',size=11);box(4.23,yy-.81,1.45,.57,'256D projection',size=10);box(6.43,yy-.35,1.9,.65,'DiT + CFM');box(9,yy-.35,2.35,.65,'Future trajectory');arrow(1.84,yy-.525,2.08,yy-.525);arrow(3.9,yy-.525,4.15,yy-.525);arrow(5.77,yy-.525,6.33,yy-.16);arrow(3.45,yy+.285,6.32,yy+.02);arrow(8.43,yy-.025,8.86,yy-.025)
 ax.text(4.26,yy-1.06,'Add to time embedding -> AdaLN',fontsize=10,color='#596673')
ax.text(.4,.45,'Identical trajectory windows, time grid, aircraft split, normalization and prediction targets.',fontsize=11,color='#46535d')
fig.savefig('output/pdf/atc_research_report/figures/S02_architecture.png',dpi=200,bbox_inches='tight',facecolor='white');plt.close(fig)
