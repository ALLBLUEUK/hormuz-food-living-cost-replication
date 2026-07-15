"""Build CP-format arrays from GLORIA 2023 Markup001 SUT (Make is diagonal ->
industry==product, symmetric 120-sector MRIO). Single streaming pass over the
Use (product) rows; accumulates region-aggregated IO coefficients + bilateral
trade + output. Memory-light (~220MB of accumulators, not the 19,680^2 matrix).
Outputs gloria_cp_raw.npz for formatting into model_data + fertilizer split.
"""
from pathlib import Path
import os
import numpy as np, sys, time, csv
sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
W = Path(os.environ.get("GLORIA_WORK_DIR", ROOT / "data" / "construction_work"))
RAW = Path(os.environ.get("GLORIA_RAW_DIR", ROOT / "data" / "raw_gloria"))
W.mkdir(parents=True, exist_ok=True)
T = RAW / "20260121_120secMother_AllCountries_002_T-Results_2023_060_Markup001(full).csv"
Y = RAW / "20260121_120secMother_AllCountries_002_Y-Results_2023_060_Markup001(full).csv"
V = RAW / "20260121_120secMother_AllCountries_002_V-Results_2023_060_Markup001(full).csv"
NR, NS = 164, 120
GULF = [8,20,75,76,88,118,129,133]  # ARE BHR IRN IRQ KWT QAT(129) OMN(118) SAU(133)

# accumulators
Gun = np.zeros((NS, NS, NR))            # Gun[k,j,n] = product k used by sector j in region n (all sources)
tr_int = np.zeros((NS, NR, NR))         # tr_int[p,r,n] = product p from r used by region n (intermediate)
tr_fd  = np.zeros((NS, NR, NR))         # tr_fd[p,r,n]  = product p from r to final demand of region n

t0 = time.time()
with T.open() as f:
    for idx, line in enumerate(f):                 # 0-based row
        if idx % 240 < 120:                        # industry row -> skip (Make diagonal, no Use here)
            continue
        p = idx % 240 - 120                         # product sector 0-based
        r = idx // 240                              # source region 0-based
        v = np.fromstring(line, sep=",")
        use = v.reshape(NR, 240)[:, :120]          # (dest region n, using sector j) = Z[(r,p),(n,j)]
        Gun[p] += use.T                             # (j,n) accumulate over source r
        tr_int[p, r, :] += use.sum(axis=1)          # product p from r used by region n
print(f"T streamed in {time.time()-t0:.0f}s")

t0 = time.time()
with Y.open() as f:
    for idx, line in enumerate(f):
        if idx % 240 < 120:
            continue
        p = idx % 240 - 120; r = idx // 240
        v = np.fromstring(line, sep=",")
        fd = v.reshape(NR, 6).sum(axis=1)          # final demand of region n for product (r,p)
        tr_fd[p, r, :] += fd
print(f"Y streamed in {time.time()-t0:.0f}s")

# gross output of product (r,s) = use-side row balance = total sales over all destinations
GO = np.zeros((NS, NR))
for s in range(NS):
    GO[s, :] = tr_int[s].sum(axis=1) + tr_fd[s].sum(axis=1)
interm_in = Gun.sum(axis=0)                          # (j,n) intermediate-input bill of sector (j,n)
# IO coefficient G[k,j,n] = Use / intermediate input  (column sum -> 1)
G = np.where(interm_in[None,:,:]>0, Gun/np.where(interm_in==0,1,interm_in)[None,:,:], 0.0)

# Cost-consistent VA share (Codex Finding 1): B = 1 - interm/GO so that (1-B)*GO == interm_in
# exactly -> data_preparation reconstructs the actual Use matrix and CP num = actual final demand.
# (Residual factor cost, not the reported V matrix; at basic prices these coincide up to discrepancy.)
with np.errstate(divide="ignore", invalid="ignore"):
    B = np.where(GO > 0, 1.0 - interm_in/np.where(GO == 0, 1, GO), 0.4)
bad = (B < 0.01) | (B > 0.99) | ~np.isfinite(B)      # negative-VA conflict economies / zero output
for s in range(NS):                                  # replace with sector-typical GO-weighted B, clipped
    val = ~bad[s]
    typ = np.average(B[s, val], weights=GO[s, val]) if (val.any() and GO[s, val].sum() > 0) else 0.4
    B[s, bad[s]] = min(max(typ, 0.05), 0.95)
B = np.clip(B, 0.01, 0.99)
VA = B * GO
print(f"GO total={GO.sum():.3e}  VA total={VA.sum():.3e}  meanB(GO-wtd)={np.average(B,weights=GO):.3f}  cleaned {int(bad.sum())} B cells")

# --- CP accounting gate (Codex required gate): replicate data_preparation num, must be >=0 ---
X0 = (tr_int + tr_fd).sum(axis=1)                    # absorption[k, dest n] = sum over source
interm_recon = np.zeros((NS, NR))
for n in range(NR):
    interm_recon[:, n] = G[:, :, n] @ ((1 - B[:, n]) * GO[:, n])
num = X0 - interm_recon
print(f"CP num (final demand): min={num.min():.3e}  neg cells={int((num<-1e-6).sum())}/{NS*NR}  neg sum={num[num<0].sum():.3e}")

# validation: reproduce Gulf export shares from trade (intermediate+FD, cross-region)
print("\n=== cross-check Gulf export shares from built trade ===")
TARG={26:'oil',27:'gas',38:'sulfur-parent',63:'refined',64:'urea-parent',65:'DAP-parent',67:'ammonia-parent'}
tot_trade = tr_int + tr_fd                          # [p,r,n]
for p,name in TARG.items():
    pi=p-1
    exp = tot_trade[pi].sum(axis=1) - np.diag(tot_trade[pi])  # exports by r (exclude domestic)
    world=exp.sum(); gulf=exp[[g-1 for g in GULF]].sum()
    print(f"  {p:3d} {name:14s} Gulf {100*gulf/world:5.1f}%")
print("(should match earlier: oil42.3 gas26.1 sulfur-par27.5 refined14.8 urea-par18.3 DAP-par4.0 ammonia-par4.3)")

# G column-sum check
cs = G.sum(axis=0)
print(f"\nG col-sum (interm coeff) max|sum-1 where interm>0| = {np.abs(np.where(interm_in>0, cs-1, 0)).max():.2e}")
print(f"B range [{B.min():.3f}, {B.max():.3f}]")

np.savez(W / "gloria_cp_raw.npz", GO=GO, VA=VA, B=B, G=G, tr_int=tr_int, tr_fd=tr_fd, Gun=Gun)
print(f"\nsaved -> {W / 'gloria_cp_raw.npz'}")
