from pathlib import Path
import os
ROOT=Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR",str(ROOT/"plot_cache"))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
OUT=ROOT/"figures";OUT.mkdir(parents=True,exist_ok=True)
RESULTS=ROOT/"outputs"

def draw_figures():
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9.5,"svg.fonttype":"none"})
    fig,ax=plt.subplots(figsize=(6.7,2.18))
    ax.set_xlim(0,6.7);ax.set_ylim(0,2.18);ax.axis("off")
    def box(x,y,w,h,text,fill="#EDF3F5"):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.04",linewidth=.9,edgecolor="#55777E",facecolor=fill))
        ax.text(x+w/2,y+h/2,text,ha="center",va="center",fontsize=9.2,color="#18354A")
    def arrow(a,b):ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",lw=1.1,color="#55777E"))
    box(.05,1.69,6.6,.39,"Train 12,317 / Validation 500 / Test 900\nCleaned comment text -> Abusive or Not Abusive")
    box(.05,.79,3.08,.62,"Character TF-IDF + logistic regression\nValidation selects C; train-only sensitivity\nLatin weights 1/2/4; fixed 600-row ratios")
    box(3.55,.79,3.1,.62,"Authors' single-task TiRoBERTa\nLocal CPU inference; max 256 tokens\nNo new fine-tuning")
    arrow((1.6,1.65),(1.6,1.43));arrow((5.1,1.65),(5.1,1.43))
    box(.05,.05,6.6,.47,"Same 900 test comments and threshold 0.5\nAccuracy / Macro-F1; script FPR/FNR + counts + 95% Wilson intervals")
    arrow((1.6,.75),(1.6,.55));arrow((5.1,.75),(5.1,.55))
    fig.subplots_adjust(left=0,right=1,bottom=0,top=1)
    for ext in ["png","pdf","svg"]:fig.savefig(OUT/("Figure_3_ML_Methodology."+ext),dpi=300)
    plt.close(fig)

    d=pd.read_csv(RESULTS/"primary_test_metrics.csv")
    labels=["geez","latin","mixed"];models=["TFIDF_LR","TiRoBERTa"]
    colors=["#247792","#B34D51"]
    fig,axs=plt.subplots(2,2,figsize=(6.7,4.55))
    for ax,metric,title in zip(axs.ravel(),["accuracy","macro_f1","fpr","fnr"],
        ["A  Accuracy","B  Macro-F1","C  False-positive rate","D  False-negative rate"]):
        for mi,model in enumerate(models):
            s=d[d.model.eq(model)].set_index("group").loc[labels]
            x=np.arange(3)+(mi-.5)*.16
            error=None
            if metric in ["fpr","fnr"]:
                error=np.vstack([s[metric]-s[metric+"_ci_low"],s[metric+"_ci_high"]-s[metric]])
            ax.errorbar(x,s[metric],yerr=error,fmt="o",ms=4.2,capsize=3,elinewidth=1.1,color=colors[mi],label=["TF-IDF + LR","TiRoBERTa"][mi])
            if metric in ["fpr","fnr"]:
                num="fp" if metric=="fpr" else "fn";den="n_not_abusive" if metric=="fpr" else "n_abusive"
                for xi,(_,r) in enumerate(s.iterrows()):
                    dy=6 if mi==0 else -12
                    if r[metric]<.05:dy=9+mi*13
                    ax.annotate(f"{int(r[num])}/{int(r[den])}",(x[xi],r[metric]),xytext=(1,dy),textcoords="offset points",fontsize=7.5,color=colors[mi],ha="left" if xi<2 else "right")
        ax.set_title(title,loc="left",fontsize=10,fontweight="bold",pad=5)
        ax.set_xticks([0,1,2],["Ge'ez\nn=612","Latin\nn=70","Mixed\nn=218"],fontsize=8.4)
        ax.set_yticks([0,.5,1],["0","0.5","1.0"],fontsize=8.4)
        ax.set_ylim(-.06,1.13);ax.set_xlim(-.35,2.35)
        ax.spines[["top","right"]].set_visible(False);ax.grid(axis="y",alpha=.19)
    handles,names=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,names,loc="upper center",ncol=2,frameon=False,fontsize=9.4,bbox_to_anchor=(.5,1.005))
    fig.subplots_adjust(left=.07,right=.985,bottom=.075,top=.89,wspace=.25,hspace=.53)
    for ext in ["png","pdf","svg"]:fig.savefig(OUT/("Figure_4_Initial_Findings."+ext),dpi=300)
    plt.close(fig)

if __name__ == '__main__': draw_figures()
