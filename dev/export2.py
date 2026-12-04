"""Final export: fit6 features + growth7 (trend-endpoint base) + 3-way blend."""
import json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fit6 import load_all6, design, fit_logistic, FEATS, INTER
from fit3 import calibrate, phi
from fit import score_of

WA, WB, SIG_EXP = 0.3, 0.6, 0.9
WC = 1.0 - WA - WB

def base_of(r):
    return r["fit_level"] if r["slope"] > 0 else r["level"]

def fit_growth7(rows, lam=30.0, vmax=60000):
    sub = [r for r in rows if r["final"] is not None and r["level"] >= 5 and r["visits"] < vmax]
    X, mu, sd = design(sub)
    y = np.array([math.log((r["final"]-r["visits"])/30.0+1.0) - math.log(base_of(r)+1.0) for r in sub])
    A = X.T@X + lam*np.eye(X.shape[1])
    w = np.linalg.solve(A, X.T@(y-y.mean())); b=float(y.mean())
    resid = y-(X@w+b); sig={}
    for lo,hi in [(-9,0.03),(0.03,0.1),(0.1,9)]:
        rr=[resid[i] for i,r in enumerate(sub) if lo<=r["slope"]<hi]
        sig[(lo,hi)] = float(np.std(rr)) if len(rr)>20 else float(np.std(resid))
    return w,b,mu,sd,sig

def growth_probs7(rows, model):
    w,b,mu,sd,sig = model
    X,_,_ = design(rows,mu,sd); yhat=X@w+b; out=[]
    for r,yh in zip(rows,yhat):
        fut = math.exp(math.log(base_of(r)+1.0)+yh)-1.0
        margin = math.log(max(r["visits"]+30.0*max(fut,0.0),1.0)/100000.0)
        s = sig[(-9,0.03)] if r["slope"]<0.03 else sig[(0.03,0.1)] if r["slope"]<0.1 else sig[(0.1,9)]
        out.append(phi(margin/max(s,0.3)))
    return out

def blend(rows, pl, pg):
    return [max(a,1e-9)**WA*max(c,1e-9)**WB*max(phi(r["proj_margin"]/SIG_EXP),1e-9)**WC
            for r,a,c in zip(rows,pl,pg)]

data = load_all6()
train = [g for _, gs, _ in data for g in gs]
tr = [g for g in train if g["elig"]]
X, mu, sd = design(tr)
y = np.array([g["y"] for g in tr], dtype=float)
w, b = fit_logistic(X, y, lam=3.0, w_pos=3.0)
gm = fit_growth7(train)
gw, gb, gmu, gsd, sig = gm
pl_tr = list(1/(1+np.exp(-(X@w+b)))); pg_tr = growth_probs7(tr, gm)
a_cal, b_cal = calibrate(blend(tr, pl_tr, pg_tr), y)
weights = {
    "feats": FEATS, "inter": [list(p) for p in INTER],
    "wa": WA, "wb": WB, "wc": WC, "sig_exp": SIG_EXP,
    "logistic": {"w": [round(float(v),6) for v in w], "b": round(float(b),6),
                 "mu": [round(float(v),6) for v in mu], "sd": [round(float(v),6) for v in sd]},
    "growth": {"w": [round(float(v),6) for v in gw], "b": round(float(gb),6),
               "mu": [round(float(v),6) for v in gmu], "sd": [round(float(v),6) for v in gsd],
               "sig_lo": round(sig[(-9,0.03)],6), "sig_mid": round(sig[(0.03,0.1)],6),
               "sig_hi": round(sig[(0.1,9)],6)},
    "calib": {"a": a_cal, "b": b_cal},
}
json.dump(weights, open("dev/weights.json","w"), indent=1)
print("calib", a_cal, b_cal)

# in-sample + ex1 check using main.py-style predict
from fit3 import choose_k_points
def probs_of(elig):
    Xte,_,_ = design(elig, mu, sd)
    pl = list(1/(1+np.exp(-(Xte@w+b)))); pg = growth_probs7(elig, gm)
    out=[]
    for p in blend(elig, pl, pg):
        p=min(max(p,1e-6),1-1e-6); z=math.log(p/(1-p)); out.append(1/(1+math.exp(-(a_cal*z+b_cal))))
    return out, pl, pg

for cid, games, T in data:
    elig=[g for g in games if g["elig"]]
    probs,_,_ = probs_of(elig)
    order=sorted(range(len(elig)),key=lambda i:-probs[i])
    ranked=[elig[i]["id"] for i in order]; ps=[probs[i] for i in order]
    k=choose_k_points(ps, elig[0]["drift"])
    print(cid, "k=",k, "score=", round(score_of(ranked[:k],T),3))

# ex1
from features import game_features, week_features
snap=json.load(open('/tmp/rb-in/ex1.in'))
wk=week_features(snap['games']); games=[]
for g in snap['games']:
    f=game_features(g); f.update(wk); f['id']=g['id']; f['elig']=g['visits']<25000; games.append(f)
elig=[g for g in games if g['elig']]
for key in ("level","slope","favr","sess","last3"):
    vals=sorted(g[key] for g in elig)
    for g in games: g["pct_"+key]=sum(1 for v in vals if v<=g[key])/max(1,len(vals))
for g in games:
    lvl=max(g["fit_level"],0.0); sl=g["slope"]; tot=0.0
    for t in range(1,31):
        damp=0.5**(t/10.0); tot+= lvl*math.exp(sl*t*damp) if sl>0 else lvl*math.exp(sl*t)
    g["proj_margin"]=math.log(max(g["visits"]+tot,1.0)/100000.0)
    g["proj_margin_flat"]=math.log(max(g["visits"]+30*g["level"],1.0)/100000.0)
    g["slope_x_level"]=g["slope"]*g["log_level"]; g["drift2"]=g["log_drift"]**2
    g["young"]=1.0 if g["age"]<=5 else 0.0; g["young_level"]=g["young"]*g["log_lastday"]
    g["log_vel"]=math.log1p(g["visits"]/max(g["age"],1.0)); g["log_sum14_nz"]=math.log1p(g["sum14"]/max(g["n_nz"],1.0))
    g["lastday_share"]=g["lastday"]/g["sum14"] if g["sum14"]>0 else 0.0
    g["slope_pos"]=max(g["slope"],0.0); g["slope_neg"]=min(g["slope"],0.0)
    g["sess_x_slope"]=g["sess"]*g["slope_pos"]; g["favr_x_slope"]=g["favr"]*g["slope_pos"]
    g["young_sess"]=g["young"]*g["sess"]; g["young_favr"]=g["young"]*g["favr"]; g["young_slopeneg"]=g["young"]*g["slope_neg"]
    g["clean_slope"]=g["slope_pos"]*g["cons"]*(1.0-g["spike_share"]); g["slope_sq"]=min(g["slope_pos"]**2,0.09)
    g["clean_x_favr"]=g["clean_slope"]*g["favr"]; g["clean_x_drift"]=g["clean_slope"]*g["log_drift"]
probs, pl, pg = probs_of(elig)
print("ex1 pl", round(pl[0],3), "pg", round(pg[0],3), "p_cal", round(probs[0],3))
