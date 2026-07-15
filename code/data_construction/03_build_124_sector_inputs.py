"""Rebuild 124-sector GLORIA CP dataset from the split fertilizer trades.
Structural rebuild (Route A-prime): children inherit parent INPUT column; parent
SUPPLY row splits across children by absorption share (G colsum stays 1).
Writes data/model_inputs/{GO,B,IO,trade}.txt (all 124 sectors tradable).
"""
from pathlib import Path
import numpy as np, sys, os
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("GLORIA_WORK_DIR", ROOT / "data" / "construction_work"))
OUT = Path(os.environ.get("GLORIA_MODEL_OUTPUT_DIR", ROOT / "data" / "model_inputs"))
os.makedirs(OUT, exist_ok=True)
raw = np.load(W / "gloria_cp_raw.npz"); ct = np.load(W / "gloria_split_trade.npz")
GO_o, B_o, G_o = raw["GO"], raw["B"], raw["G"]          # (120,164),(120,164),(120,120,164)
tr_o = raw["tr_int"] + raw["tr_fd"]                      # (120,164,164) [sector,src,dest]
NS, NR = 120, 164
GULF = [8,20,75,76,88,118,129,133]
PAR = {38:("sulfur","other_38",0.1430), 64:("urea","other_64",0.5068),
       65:("DAP","other_65",0.2835), 67:("ammonia","other_67",0.0538)}

# index map 120 -> 124
inserts = {p:1 for p in PAR}; cum=0; oldmap={}
for j in range(1,NS+1):
    base=j+cum; nch=inserts.get(j,0)+1; oldmap[j]=list(range(base,base+nch)); cum+=nch-1
JN=124; assert max(max(v) for v in oldmap.values())==JN

new2old=np.zeros(JN,int); child_of={}
for oj,news in oldmap.items():
    if len(news)==1: new2old[news[0]-1]=oj
    else:
        t,o,lam=PAR[oj]
        new2old[news[0]-1]=oj; child_of[news[0]]=(oj,t,lam,True)
        new2old[news[1]-1]=oj; child_of[news[1]]=(oj,o,1-lam,False)

# parent absorption (per dest) = sum of children absorption
pabs={P: ct[PAR[P][0]].sum(0)+ct[PAR[P][1]].sum(0) for P in PAR}   # [dest]

GO=np.zeros((JN,NR)); B=np.zeros((JN,NR)); omega=np.ones((JN,NR))
for nw in range(1,JN+1):
    if nw in child_of:
        P,name,lamc,_=child_of[nw]
        GO[nw-1]=ct[name].sum(1)                       # output by source (row sums)
        B[nw-1]=B_o[P-1]
        absorp=ct[name].sum(0); pa=pabs[P]
        omega[nw-1]=np.where(pa>0, absorp/np.where(pa==0,1,pa), lamc)
    else:
        oj=new2old[nw-1]; GO[nw-1]=GO_o[oj-1]; B[nw-1]=B_o[oj-1]
VA=B*GO

# G_new[k,j,n] = omega[k,n]*G_old[oldrow(k),oldcol(j),n]
r0=new2old-1
G=np.empty((JN,JN,NR))
for n in range(NR):
    G[:,:,n]=omega[:,n][:,None]*G_o[np.ix_(r0,r0,[n])][:,:,0]

# trade_new international (off-diag), [dest,src]
trade=np.zeros((JN*NR,NR))
for nw in range(1,JN+1):
    if nw in child_of:
        _,name,_,_=child_of[nw]; blk=ct[name].copy()
    else:
        blk=tr_o[new2old[nw-1]-1].copy()
    np.fill_diagonal(blk,0.0)                            # intl only
    trade[(nw-1)*NR:nw*NR,:]=blk.T                       # [dest,src]

# ---- validation ----
cs=G.sum(0); colerr=np.abs(np.where(cs==0,1.0,cs)-1).max()
goerr=abs(GO.sum()-GO_o.sum())
print("=== GLORIA 124-sector rebuild validation ===")
print(f"G col-sum max|sum-1| = {colerr:.2e}")
print(f"world GO conserved: |sumGO_new - sumGO_old| = {goerr:.2e}")
print(f"VA>=0: {'OK' if VA.min()>=-1e-9 else VA.min()}  B in [{B[GO>0].min():.3f},{B[GO>0].max():.3f}]")
# Gulf child export shares from trade_new
print("child Gulf export shares (recomputed from trade_new):")
for nw,(P,name,lamc,tgt) in child_of.items():
    if not tgt: continue
    blk=trade[(nw-1)*NR:nw*NR,:]                         # [dest,src]
    exp=blk.sum(0)                                       # exports by src
    sh=100*exp[[g-1 for g in GULF]].sum()/exp.sum()
    print(f"  {name:9s} {sh:5.2f}%")

# ---- write CP files ----
np.savetxt(OUT / "GO.txt", GO, fmt="%.10e")
np.savetxt(OUT / "B.txt", B, fmt="%.10e")
IO=np.empty((JN*NR,JN))
for n in range(NR): IO[n*JN:(n+1)*JN,:]=G[:,:,n]
np.savetxt(OUT / "IO.txt", IO, fmt="%.10e")
np.savetxt(OUT / "trade.txt", trade, fmt="%.10e")
np.savez(W / "gloria_cp_split.npz", GO=GO,B=B,G=G,VA=VA,trade=trade,new2old=new2old)
print(f"\nwrote data/model_inputs/ GO{GO.shape} B{B.shape} IO{IO.shape} trade{trade.shape}")
