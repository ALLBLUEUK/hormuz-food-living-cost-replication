"""Split GLORIA fertilizer parents 64/65/67/38 into target product + other, with
Gulf source export margins calibrated to BACI 2023. Route A-prime logic:
keep child world total = lambda*parent, pin Gulf export shares to BACI, preserve
per-destination parent absorption, RAS bilateral. Validates Gulf shares hit BACI.
"""
from pathlib import Path
import os
import numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("GLORIA_WORK_DIR", ROOT / "data" / "construction_work"))
d = np.load(W / "gloria_cp_raw.npz")
tr = d["tr_int"] + d["tr_fd"]               # [sector, src r, dest n], 120x164x164
NS, NR = 120, 164
GULF = {8:"ARE",20:"BHR",75:"IRN",76:"IRQ",88:"KWT",118:"OMN",129:"QAT",133:"SAU"}

# parent GLORIA sector (1-based) -> (child name, BACI world kUSD, per-Gulf-region BACI world share %)
BACI = {
 64:("urea",   22473960, {8:3.981,20:1.280,75:0.152,76:0.001,88:0.003,118:7.122,129:7.808,133:7.097}),
 65:("DAP",    17307390, {8:0.146,20:0.000,75:0.000,76:0.000,88:0.000,118:0.006,129:0.001,133:17.196}),
 67:("ammonia", 8793576, {8:0.443,20:2.738,75:0.168,76:0.000,88:0.000,118:3.098,129:2.970,133:15.110}),
 38:("sulfur",  4702978, {8:17.766,20:0.298,75:1.937,76:0.016,88:4.198,118:1.832,129:13.804,133:7.315}),
}

def ipf(seed, r, c, zero_diag=False, tol=1e-13, maxit=8000):
    tot=float(c.sum()); X=seed.astype(float).copy()
    rn=r/r.sum() if r.sum()>0 else np.ones_like(r)/len(r)
    cn=c/c.sum() if c.sum()>0 else np.ones_like(c)/len(c)
    X=X+(1e-10*tot)*np.outer(rn,cn)
    if zero_diag: np.fill_diagonal(X,0.0)
    for it in range(maxit):
        rs=X.sum(1); rs[rs==0]=1; X*=(r/rs)[:,None]
        cs=X.sum(0); cs[cs==0]=1; X*=(c/cs)[None,:]
        e=max(abs(X.sum(1)-r).max(),abs(X.sum(0)-c).max())
        if e<tol*max(tot,1): break
    return X,e

children = {}   # name -> full child trade [src,dest] 164x164
print(f"{'child':9s}{'lambda':>8s}{'Gulf target%':>13s}{'Gulf realized%':>16s}{'ipf_err':>10s}")
for P,(name,baci_world,gshare) in BACI.items():
    Ptr = tr[P-1]                            # [src r, dest n]
    dom = np.diag(Ptr).copy()
    intl = Ptr.copy(); np.fill_diagonal(intl,0.0)
    exports = intl.sum(1); imports = intl.sum(0); W_intl = intl.sum()
    lam = baci_world/W_intl
    W_T = lam*W_intl; W_O = (1-lam)*W_intl
    gulf_tot = sum(gshare.values())/100.0
    # source margins
    qT = np.zeros(NR)
    for r in range(NR): qT[r] = gshare.get(r+1,None)/100.0 if (r+1) in gshare else None if False else 0.0
    nong = np.ones(NR,bool)
    for g in GULF:
        qT[g-1] = gshare[g]/100.0; nong[g-1]=False
    base = exports.copy(); base[~nong]=0
    if base.sum()>0: qT[nong] = base[nong]/base.sum()*(1-gulf_tot)
    cT = W_T*qT; cO = W_O*(exports/exports.sum())
    # dest x child IPF (preserve per-dest parent imports)
    seed = np.stack([imports*lam, imports*(1-lam)],axis=1)
    M,_ = ipf(seed, imports, np.array([W_T,W_O]))
    # bilateral IPF each child: intl[src,dest] -> row=export margin(cT,by src), col=import margin(M,by dest)
    XT,eT = ipf(intl, cT, M[:,0]*W_T/M[:,0].sum(), zero_diag=True)
    XO,eO = ipf(intl, cO, M[:,1]*W_O/M[:,1].sum(), zero_diag=True)
    fullT = XT.copy(); np.fill_diagonal(fullT, dom*lam)
    fullO = XO.copy(); np.fill_diagonal(fullO, dom*(1-lam))
    children[name]=fullT; children["other_"+str(P)]=fullO
    exp_T = XT.sum(0)   # exports by source (cols summed over dest rows? XT[src,dest]; exports of src=XT[src,:].sum)
    exp_T = XT.sum(1)
    g_real = 100*exp_T[[g-1 for g in GULF]].sum()/exp_T.sum()
    print(f"{name:9s}{lam:8.4f}{100*gulf_tot:12.2f}%{g_real:15.2f}%{max(eT,eO):10.1e}")

np.savez(W / "gloria_split_trade.npz", **{k:v for k,v in children.items()})
print("\nBACI targets: urea27.44 DAP17.35 ammonia24.53 sulfur47.17")
print(f"saved {W / 'gloria_split_trade.npz'}")
