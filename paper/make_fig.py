"""Fig. 1: (a) the scaffold of eq. (18) and its sphere limit, (b) the workflow.
Writes paper/fig_workflow.pdf and .png.

    P1_TAG=<tag> python paper/make_fig.py
"""
import os, sys
import numpy as np, matplotlib
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), 'src'))
import drag_correlations as DC
import selection as sel
import p1_law
import p1_figures as PF
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
matplotlib.rcParams.update({'font.family':'STIXGeneral','mathtext.fontset':'stix',
    'font.size':12.3,'pdf.fonttype':42,'axes.linewidth':0.8})
C_TH='#E69F00'; C_SR='#0072B2'; C_FI='#B2182B'
C_TH_D=PF.CLR['H-S']      # H-S blue, as in the other figures
C_CG='#CC79A7'            # sphere curve; H-S has taken the blue
# delta at a sphere for eq. (18): a^1 - b, from the run
_A,_B=p1_law.fn3()[1]; DSPH=float(_A)-float(_B)
# p1_law reads the run named by P1_TAG; without it the panel would
# silently draw another run's law, so fail here instead
assert -0.15 < DSPH < -0.08, (
    f'delta at the sphere is {DSPH:.4f}, outside the window condition '
    f'(iii) admits - is P1_TAG set?')
FS=11.8

fig=plt.figure(figsize=(6.9,6.7))

def rbox(ax,x,y,w,h,fc,ec,lw=0.9,alpha=1.0,rs=0.012):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle=f"round,pad=0.006,rounding_size={rs}",
                                fc=fc,ec=ec,lw=lw,alpha=alpha))

# panel (a): scaffold
aA=fig.add_axes([0.0,0.715,0.475,0.23]); aA.set_axis_off(); aA.set_xlim(0,1); aA.set_ylim(0,1)
fig.text(0.005,0.985,'(a)',fontsize=PF.panel_fs(fig),fontweight='bold',va='top')
yc=0.66; h=0.36
aA.text(0.0,yc,r'$C_D=$',fontsize=14.76,va='center')
for x,w,c in [(0.135,0.19,C_TH),(0.375,0.21,C_TH),(0.635,0.16,C_TH),(0.815,0.175,C_SR)]:
    rbox(aA,x,yc-h/2,w,h,fc=c,ec=c,alpha=0.22,rs=0.02)
aA.text(0.230,yc,r'$\dfrac{C_S}{Re}$',fontsize=14.76,ha='center',va='center')
aA.text(0.480,yc,r'$\dfrac{C_T}{\sqrt{Re}}$',fontsize=14.76,ha='center',va='center')
aA.text(0.715,yc,r'$C_N^{\mathrm{HS}}$',fontsize=14.76,ha='center',va='center')
aA.text(0.9025,yc,r'$10^{\,\delta(\mathbf{x})}$',fontsize=14.76,ha='center',va='center')
aA.text(0.351,yc,'+',fontsize=14.76,ha='center',va='center')
aA.text(0.6085,yc,'+',fontsize=14.76,ha='center',va='center')
yl=yc-h/2-0.06
for x,s in [(0.230,'viscous'),(0.480,'transitional'),(0.8125,'pressure')]:
    aA.text(x,yl,s,ha='center',va='top',fontsize=FS*0.85,fontweight='bold')
rbox(aA,0.135,0.13,0.035,0.07,fc=C_TH,ec=C_TH,alpha=0.35,rs=0.008)
aA.text(0.185,0.165,'not searched',va='center',fontsize=FS*0.85)
rbox(aA,0.48,0.13,0.035,0.07,fc=C_SR,ec=C_SR,alpha=0.35,rs=0.008)
aA.text(0.53,0.165,'searched',va='center',fontsize=FS*0.85)

# sphere limits, evaluated rather than sketched
aP=fig.add_axes([0.600,0.715,0.385,0.275])
Re=np.logspace(-1,4,400); CS,CT,CN0=24.0,3.0,0.42
sc=lambda dl: CS/Re+CT/np.sqrt(Re)+CN0*10.0**dl
# the window condition (iii) admits is not drawn: 0.075 wide in delta,
# it is thinner than the curves at this scale.
# SR-3D drawn last so its dashes stay visible. C-G and Stokes exceed
# 300 left of Re = 0.8 and are clipped at the frame.
aP.plot(Re,DC.cd_sphere_clift_gauvin(Re),color=C_CG,lw=1.0,zorder=3,
        label='C-G, sphere')
aP.plot(Re,CS/Re,color='0.65',lw=1.0,ls=':',zorder=3,
        label=r'Stokes, $24/Re$')
aP.plot(Re,sc(0.0),color=C_TH_D,lw=1.0,ls='--',zorder=4,label='H-S')
aP.plot(Re,sc(DSPH),color='k',lw=1.0,ls=(0,(5,1.6)),zorder=5,
        label='SR-3D')
aP.set(xscale='log',yscale='log',xlim=(0.1,1e4),ylim=(0.2,300))
# axes.labelsize from p1_figures (27.3 pt) is sized for the 14-16 in
# Part 1 figures; this figure is 6.9 in wide. 14.76 pt is the size of
# C_D and Re in the equation on the left
aP.set_xlabel(r'$Re$',labelpad=1,fontsize=14.76)
aP.set_ylabel(r'$C_D$',labelpad=1,fontsize=14.76)
aP.tick_params(which='both',labelsize=FS-1.5,direction='in',
               top=True,right=True)
# upper right: the curves run from the top left to the bottom
# right, so that corner is the only empty one
aP.legend(frameon=False,fontsize=FS-3.0,loc='upper right',
          handlelength=1.7,borderaxespad=0.2,labelspacing=0.18)

# panel (b): workflow
ax=fig.add_axes([0.0,0.0,1.0,0.645]); ax.set_axis_off(); ax.set_xlim(0,1); ax.set_ylim(0.1,1)
fig.text(0.005,0.70,'(b)',fontsize=PF.panel_fs(fig),fontweight='bold',va='top')

def node(x,y,w,h,title,body='',ec='0.3',fc='white'):
    rbox(ax,x-w/2,y-h/2,w,h,fc=fc,ec=ec)
    lines=body.split('\n') if body else []
    lh=0.04; y0=y+lh*len(lines)/2
    ax.text(x,y0,title,ha='center',va='center',fontsize=FS,fontweight='bold')
    for i,l in enumerate(lines):
        ax.text(x,y0-lh*(i+1),l,ha='center',va='center',fontsize=FS-0.3)
def arrow(x0,y0,x1,y1):
    ax.add_patch(FancyArrowPatch((x0,y0),(x1,y1),arrowstyle='-|>',mutation_scale=9,
                                 color='0.25',lw=0.9,shrinkA=0,shrinkB=0))
def line(xs,ys): ax.plot(xs,ys,color='0.25',lw=0.9,solid_capstyle='butt')

X3=(0.165,0.50,0.835); w1=0.29
# data and preparation
y1=0.925; h1=0.115
node(X3[0],y1,w1,h1,'Laboratory data','33 shape families')
node(X3[1],y1,w1,h1,'Surface meshes')
node(X3[2],y1,w1,h1,'Shape descriptors','3D and 2D')
for i in range(2): arrow(X3[i]+w1/2,y1,X3[i+1]-w1/2,y1)

# repetitions
# the frame has to clear the widened search row (half-width 0.305/2
# about the outer centres 0.165 and 0.835), or the boxes poke out
fx0,fx1,fy0,fy1=0.004,0.996,0.335,0.825
rbox(ax,fx0,fy0,fx1-fx0,fy1-fy0,fc='0.955',ec='0.55',rs=0.015)
ax.text(0.5,fy1-0.034,'20 repetitions: 26 families for training, 7 held out (80/20)',ha='center',va='center',
        fontsize=FS,fontstyle='italic')
arrow(X3[2],y1-h1/2,X3[2],fy1+0.004)

ys=0.68; hs=0.115
# this row alone is wider than the others: its titles are the
# longest in the figure and sat hard against the box edges
ws=0.305
# only the first row produces the reported correlation; the other two
# are the tests of Section 2.4, so they are labelled "Test", not "Search"
node(X3[0],ys,ws,hs,'Search: correction $\\delta$','6 projectable 3D descriptors',ec=C_SR,fc='#EAF2F8')
node(X3[1],ys,ws,hs,r'Test: scaffold inputs $\Phi_\perp$, $\Phi$','12 3D descriptors',ec=C_SR,fc='#EAF2F8')
node(X3[2],ys,ws,hs,'Test: correction on silhouettes','6 silhouette descriptors',ec=C_SR,fc='#EAF2F8')
yb=0.585
for x in X3: line([x,x],[ys-hs/2,yb])
line([X3[0],X3[2]],[yb,yb])

yc2=0.45; hc=0.17; wc=0.215
XC=(0.13,0.375,0.625,0.87)
arrow(X3[0],yb,X3[0],yc2+hc/2)
node(XC[0],yc2,wc,hc,'PySR','Pareto front')
node(XC[1],yc2,wc,hc,'Admissibility','$C_D>0$\n'+r'$C_D\,Re^2$ monotonic'+'\nsphere limit',ec=C_FI,fc='#FBEAEA')
node(XC[2],yc2,wc,hc,'Selection','minimum BIC')
node(XC[3],yc2,wc,hc,'Held-out scoring','MAPE of $C_D$, $v_t$')
for i in range(3): arrow(XC[i]+wc/2,yc2,XC[i+1]-wc/2,yc2)

# outcomes
yr=0.175; hr=0.115
node(X3[0],yr,w1,hr,'Reported correlation','trained on all 33 families')
node(X3[1],yr,w1,hr,'Silhouette inputs','2D descriptors')
node(X3[2],yr,w1,hr,'Field application','MASCDB')
# the arrow to the reported correlation leaves from Selection, not
# PySR, so it does not read as skipping admissibility and selection;
# it runs left in the corridor between the gray frame and the bottom row
y_mid=(fy0+yr+hr/2)/2
line([XC[2],XC[2]],[yc2-hc/2,y_mid])
line([XC[2],X3[0]],[y_mid,y_mid])
arrow(X3[0],y_mid,X3[0],yr+hr/2)
for i in range(2): arrow(X3[i]+w1/2,yr,X3[i+1]-w1/2,yr)

# absolute path next to this script, so the output lands in paper/
# whatever the working directory
_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                    'fig_workflow')
fig.savefig(_OUT + '.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(_OUT + '.png', dpi=170, bbox_inches='tight', pad_inches=0.02)
print('->', _OUT + '.pdf')
