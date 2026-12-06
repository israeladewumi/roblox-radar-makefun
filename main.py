import json,os
from math import log1p as lg,log as ln,exp as ep,log2
cl=lambda x:max(min(x,.35),-.05)
fz=lambda dv:next((i for i,x in enumerate(dv) if x>0),14)
md=lambda z:z[len(z)//2] if z else 0.
def slp(y):
 n=len(y)
 if n<2:return 0.
 ly=[ln(v+1) for v in y];sx=n*(n-1)/2;sy=sum(ly);sxy=sum(i*ly[i] for i in range(n));d=n*sum(i*i for i in range(n))-sx*sx
 return (n*sxy-sx*sy)/d if d else 0.
def pj(g,m):
 s=c=0.
 for t in range(1,31):
  c+=g if m==0 else g*.5**(t/10) if m==1 else (g if t<=10 else 0)
  s+=ep(min(c,20))
 return s
mg=lambda v,L,g,m:ln((v+L*pj(g,m))/1e5)
def grq(v,L):
 nd=(1e5-v)/max(L,.5)
 if nd<=30:return -.05
 lo,hi=-.05,.6
 for _ in range(40):
  mid=(lo+hi)/2
  if sum(ep(mid*t) for t in range(1,31))<nd:lo=mid
  else:hi=mid
 return (lo+hi)/2
def gf(g):
 dv=g[5];v=g[1];s=g[3];age=g[4]
 a0=fz(dv);act=dv[a0:] if a0<14 else [0];na=len(act)
 L3=sum(dv[11:])/3;L7=sum(dv[7:])/7;L3a=sum(act[-3:])/min(3,na);L=max(L3a,.5)
 mx=max(dv);sa=slp(act);s7=slp(dv[7:]);s5=slp(dv[9:]);s3=(ln(dv[13]+1)-ln(dv[10]+1))/3
 se=slp(act[:max(2,na//2)]);ga=cl(sa);gr=grq(v,L)
 df=[ln(act[i+1]+1)-ln(act[i]+1) for i in range(na-1)]
 vol=(sum((x-sum(df)/len(df))**2 for x in df)/len(df))**.5 if len(df)>1 else 0.
 cv=(sum((x-sum(act)/na)**2 for x in act)/na)**.5/max(sum(act)/na,1)
 fr=g[2]/max(v,1);sus=sum(x>=.5*L3a for x in dv[7:])/7;sp=slp(act[1:]) if na>=3 else sa
 nd=L/max((1e5-v)/30,1);l7=lg(L7)
 return [s,ln(max(age,1)),lg(dv[13]),l7,sa,se]+[mg(v,L,ga,m) for m in (0,1,3)]+[s7-gr,sa-gr,nd,mx/max(md(sorted(act)),1),L3/max(mx,1),vol,cv,fr*lg(L3),lg(L3a),gr,ln((v+30*L)/1e5),s3-sa,fr*L3a/100,s*L3a/1000,fr*s,l7*fr,s5*s/10,mg(v,L,cl(s7)*na/(na+5),0),dv[13]/max(mx,1),nd*sus,(fr*100+s) if s7<.03 and sa<.03 else 0.,sum(act[i]>act[i-1] for i in range(1,na))/max(na-1,1),s3-s5,sp,mg(v,L,cl(sp*na/(na+6)),1),act[0]/max(L3a,1)],sa,sa-gr,1. if age<=14 else 0.,L3,fr
def ctxf(gs):
 est=[g for g in gs if g[1]>=25000];el=[g for g in gs if g[1]<25000]
 def dr(h):return ln((sum(sum(g[5][7:]) for g in h)+1)/(sum(sum(g[5][:7]) for g in h)+1))
 sls=[];np_=0
 for g in el:
  dv=g[5];a0=fz(dv);act=dv[a0:] if a0<14 else [0]
  L=max(sum(act[-3:])/min(3,len(act)),.5);s7=slp(dv[7:]);sls.append(s7)
  if g[1]+L*pj(cl(s7),0)>1e5:np_+=1
 rt=sorted(ln((sum(g[5][11:])+3)/(sum(g[5][:3])+3)) for g in est);n=max(len(sls),1)
 return [dr(est),dr(gs),sum(x>.08 for x in sls)/n,md(sorted(sls)),np_/10,sum(x>.12 for x in sls)/n,md(rt),dr(el)]
def pct(vs):
 sv=sorted(vs);return [(sv.index(v)+.5*sv.count(v))/len(sv) for v in vs]
USED=[i for i in range(45) if i not in(11,25)]
TREES='''834,.-5k,=k8,8d,81k,0iz,)c1,v-fy,v-dj,v-c4,v-9j,v-9v,v-77,v-66,v-24
$47o,.-5c,(1x,9c6,81k,=hk,.l,v-ec,v-bz,v-b0,v-8q,v-91,v-64,v-5l,v-1q
834,8w,@ez,.-61,=i7,=hk,*-tb,v-d2,v-aw,v-ae,v-7y,v-86,v-56,v-5y,v-1z
$4fk,8w,(1x,$21c,=gz,=jh,C-bo,v-cj,v-ag,v-9b,v-71,v-6y,v-4r,v-2y,vx
834,.-5k,(1k,8a,+-tg,=g9,)c1,v-b5,v-9g,v-7w,v-4o,v-73,v-4o,v-41,v-11
846,.-4n,(1k,8h,+-tg,=g9,2ex,v-9v,v-84,v-6q,v-4d,v-69,v-40,v-2k,vn
$4fk,9nh,(1x,$21c,=jh,86u,C-bo,v-9j,v-7x,v-6x,v-53,v-5n,v-3k,v-29,v10
846,--48,=n6,8o,)-4d,0ij,H2,v-85,v-6m,v-5l,v-3l,v-54,v-3k,v-3d,v-v
.-2r,816,1ba,.-7c,G70,+-b4,#35i,v-7z,v-6l,v-5j,v-4a,v-2s,v-7,v-4c,v-60
929y,--57,Hn,85,#3by,$4xa,=jh,v-7i,v-65,v-4d,v-5y,v-47,v-2l,v-3p,v-j
846,.-4v,J6t,86,#35i,@dw,(2d,v-6n,v-5f,v-3n,v-56,v-3u,v-2h,v-23,v0
85w,9uw,=n6,.-6k,F5f,=gz,F5f,v-5v,v-4r,v-41,v-2d,v-3k,v-26,v-1k,vd
+-tg,81v,/5ng,#3by,F38,Hs,Llm,v-43,v-57,v-3p,v-2c,v-1g,vb,v-4g,v-3c
85w,.-42,=n6,$21c,1ba,=gz,2t9,v-53,v-40,v-2g,v-4a,v-2z,v-1s,v-d,v-3w
+-tg,81v,1a1,.-6k,Ep,/1ud,/5ng,v-4g,v-3h,v-35,v-1x,v-y,v15,v-1w,v-3d
.-2r,9uw,1ba,M1s,G70,882,#35i,v-4m,v-3k,v-33,v-27,v-1o,v0,v-2d,v-3m
946k,#3by,(2d,F53,.-7c,=n6,/1ud,v-2s,v-1s,v-4a,v-3c,v-23,v-x,v-i,v1o
+-tg,--57,0jf,.-7c,Ni9,/5ng,:om,v-3o,v-2w,v-2f,v-1f,v-18,v-2m,v-x,vt
86u,.-42,F53,#35i,F77,<1uw,1a1,v-2e,v-31,v-22,v-v,v-14,v-2g,vh,v-1s
.-2r,38l,1ba,I4xs,F38,+-b4,>2t,v-2k,v-1f,v-1y,v-16,v-z,vi,v-2r,v-1m
882,#3by,F5f,Llm,.-7w,<1uw,18j,v-1v,v-w,v-3e,v-2e,v-n,v-21,v16,v-16
95tz,.-4v,=n6,E1k,E3c,(0,1a1,v-2g,v-1t,v-1k,v-n,v-1h,v-n,vg,v-1k
<-10s,.-69,G72,E2i,=dw,>6o,:om,v-2f,v-1r,v-26,v-1d,v-1k,v-p,v-q,vh
+-tg,#35i,0jf,Ni9,.-7w,#3by,+-b4,v-1h,v-q,v-2p,v-1u,v-x,v-20,v-i,vv
95tz,E2i,(-5,Dxc,915q,I3s4,E2i,v-1c,v-1z,v-1b,v-h,v-1c,v-m,v-b,vs
882,#3by,Llm,G70,.-7w,/2aw,213p,v-1f,v-o,v-2b,v-1l,v-f,v-1n,vv,v-17
.-2a,38l,1ba,J9s,Dxc,C-bo,#35i,v-1f,v-i,v-g,v-17,v-c,v10,v-y,v-1r
97cj,Llm,G70,Dxc,+-nw,0kv,45m7,v-z,v-1j,v-r,v7,v-14,v-b,vl,v-r
#35i,:om,.-7m,Lij,C-ir,F53,1ba,v-11,v-g,v-9,vy,v-1x,v-1g,v-12,v-1m
*-nt,G6y,0jf,$304,9uw,<pg,:om,v-1l,v-14,v-11,v-f,v-i,v-14,v-6,vx
97cj,F77,G70,Dxc,<-10s,0mn,=jh,v-q,v-18,v-n,v4,v-t,v-6,v-k,vl
#35i,:om,0ij,&-b,G6y,Gaq,;3o,v-10,v-f,v-p,va,v-19,v-l,v-15,v-m
882,I4xs,F53,9uw,%34g,0o4,1a1,v-y,v-k,v-k,v9,v-i,v7,vm,v-p
#35i,+-b4,1ba,H0,0iz,83,6-10x,v-t,v-9,v-j,vr,v-1b,v-n,v-1i,v-v
Ni9,>m,=gz,A-12,Ep,0iz,C-ir,v-m,v-10,v-p,v-9,v-r,v3,v-2,vv
C-131,=dw,E2i,/5ng,Nml,Ngi,(-5,v-u,v-1e,v-k,v-3,v-k,v-3,v-j,vh
#35i,&-b,/5ng,:t1,Ni9,.-71,>39,v-q,v-b,v-9,va,v-y,v-h,v-19,v-j
H1,6-10x,:om,2iy,<1uw,A-1g,$52j,v-o,v-1c,v-7,v-v,v2,v-g,v-1,vq
Dvz,#35i,Lpl,Ni9,?6qx,$1ls,&-n,v-8,va,v-r,v-9,v-17,v-l,v1,v1d
H0,Mob,$4xa,&r,$5no,A-1p,Ni9,v-j,v-y,v-7,v-r,v6,v-d,v-3,vj
Kn,#3by,(43,(-g,Bn,240,0jf,v-g,v-4,v-j,v-x,ve,v-8,v-m,vt
F53,>6o,$4xa,A-1g,Dhb,Nml,$5no,v-5,v-i,vd,v-8,v-a,v7,vh,v-j
F8s,Dxc,(43,/5ng,%1is,Fcp,85w,v-4,v-p,v-14,v-h,v7,v-d,v3,v13
:om,>m,526,&y,(-g,Llm,H1,v-f,v-v,v-f,v-4,v6,vu,v-e,v1
G6y,6-10x,Nfn,B10,24w,A-19,=gz,v-f,v-t,v-k,v-3,v1,v-b,v-c,v9
0iz,@0,.18,!ahs,<pg,7-z,:w3,v-2,vx,v-c,v-p,v4,v-8,v9,v18
#3by,C-bo,&y,H0,7du,.-71,>39,v-c,v-1,vp,v-b,v-j,v-6,v-q,v-9
(-l,A-w,526,L9h,Nq2,%42f,!bf4,v-i,v0,v-g,v1,v1i,v6,v-9,v1
J9a,@0,(43,!ahs,0ij,Fcp,!dkw,v-3,vo,v-d,v-3,v8,v-a,v9,v13
/5ng,D3t,>39,882,Aaq,E31,>9b,v8,v1b,v-4,vl,v-n,v-11,v-8,vp
A-1g,J9a,526,:aa,!fl4,Mml,I4xs,v-d,v5,vh,v1b,v17,v0,v-9,v4
:w3,>m,F77,&y,$5no,0ij,-x,v-9,v-o,v-2,v-l,v-8,v5,v2,vq
G6y,6-10x,/5ng,&r,16d,D3t,%5gl,v-8,v-m,v-d,v3,vk,v0,v-m,v5
A-w,Low,89z,;63,85w,/5ng,$5no,v-6,v4,vb,vv,v-6,v-m,v7,v-d
A-1g,Gaq,526,:aa,<-p,Mml,92r,v-a,v5,v8,vr,v13,v1,v-i,v-5
Dxc,1ba,%49e,C-bo,>39,%319,.-4c,v0,vh,v-h,v-1,v-d,v1,v-l,v-7'''.splitlines()
CAL_W=[.9139,.6872,.623,1.174];CAL_B=-2.792;DELTA=[0.,-.06084,.2752,-.3936]
MB_W=[-1.139,-.8776,-1.001,-.754];MB_B=-3.011;MB_MU=[-.01365,.1996,.07268,.3187];MB_SD=[.2001,.1603,.1414,.07308]
MM_W=[[-.1921,-.2993,.4914],[-.2655,-.1778,.4433],[-.3927,.05458,.3381],[-.4112,.07074,.3404],[-.4786,.3336,.1449]]
MM_B=[-.2161,.5016,-.2855];MM_MU=[.06754,6.912,2.651,.02826,.3467];MM_SD=[.164,4.233,1.089,.0208,.06182]
ALPHA=''.join(chr(c) for c in range(33,127) if chr(c) not in '\'"\\,')
def gbm_raw(x):
 tot=0.
 for t in TREES:
  sl=t.split(',');i=0;s=sl[0]
  while s[0]!='v':i=2*i+1 if x[ALPHA.index(s[0])]<=int(s[1:],36)*.001 else 2*i+2;s=sl[i]
  tot+=int(s[1:],36)*.02
 return tot
sig=lambda z:1. if z>30 else 0. if z<-30 else 1/(1+ep(-z))
W=[1/log2(i+1) for i in range(1,11)];S=[0.]
for w in W:S.append(S[-1]+w)
def choose(pbk,post,order,ne):
 bk=0;be=-1.
 for k in range(min(10,len(order))+1):
  epv=0.
  for ki in range(4):
   if post[ki]<1e-4:continue
   p=[pbk[ki][j] for j in order];lo,hi=[(2,4),(4,8),(11,18),(0,0)][ki]
   if ki<3:lo,hi=min(lo,ne),min(hi,ne)
   dist=[1.]
   for q in p[10:]:dist=[dist[0]*(1-q)]+[dist[i]*(1-q)+dist[i-1]*q for i in range(1,len(dist))]+[dist[-1]*q];dist=dist[:31]
   pr=[1.];ea=[0.];ht=[0]
   for i in range(k):
    t=p[i];pr=[x*(1-t) for x in pr]+[x*t for x in pr];ea=ea+[e+W[i] for e in ea];ht=ht+[h+1 for h in ht]
   tot=acc=0.
   for m in range(1<<k):
    if pr[m]<1e-14:continue
    for t,dp in enumerate(dist):
     T=ht[m]+t
     if T<lo or T>hi or dp<1e-14:continue
     wg=pr[m]*dp;tot+=wg;s=ea[m]/S[max(k,min(T,10))] if T else 0;acc+=wg*(5. if T==0 and k==0 else 0. if T==0 else 2.*((s>=.2)+(s>=.4)+(s>=.6)))
   if tot>1e-14:epv+=post[ki]*acc/tot
  if epv>be:be,bk=epv,k
 return order[:bk]
def num(x,d=0.):
 if not isinstance(x,(int,float)) or isinstance(x,bool):return d
 try:x=float(x)
 except Exception:return d
 return x if -1e308<x<1e308 else d
def cg(g):
 if type(g)!=dict:return None
 i=g.get('id')
 if type(i)!=str or not i:return None
 v=num(g.get('visits'),-1)
 if v<0:return None
 dv=g.get('daily_visits');dv=[max(num(x),0) for x in dv] if type(dv)==list else []
 return (i,v,max(num(g.get('favorites')),0),max(num(g.get('avg_session_min')),0),int(num(g.get('days_since_release'))),([0.]*14+dv)[-14:])
def solve(data):
 gi=data.get('games') if type(data)==dict else None
 if type(gi)!=list:return []
 gs=list({c[0]:c for c in map(cg,gi) if c}.values())
 el=[g for g in gs if g[1]<25000]
 if not el:return []
 cx=ctxf(gs);rows=[]
 for g in el:
  f,sa,hd,yg,L3,fr=gf(g);rows.append((g[0],f,sa*min(hd,1.5)*(1-yg),lg(L3),fr*g[3]))
 pL=pct([r[3] for r in rows]);pQ=pct([r[4] for r in rows]);n=len(rows)
 Ws=[.09*gbm_raw([(r[1]+cx+[pL[i],pQ[i]])[j] for j in USED]) for i,r in enumerate(rows)]
 PW=pct(Ws);PS=pct([r[2] for r in rows]);R=[PW[i]+.35*PS[i] for i in range(n)]
 zc=[CAL_B+CAL_W[0]*r+CAL_W[1]*w+CAL_W[2]*p+CAL_W[3]*r*r for r,w,p in zip(R,Ws,PS)]
 pc=[sig(z) for z in zc]
 pn=sig(MB_B+sum(w*(f-m)/s for w,f,m,s in zip(MB_W,[cx[6],cx[1],cx[0],cx[2]],MB_MU,MB_SD)));pa=pn*.47/(pn*.47+1-pn)
 sm=[MM_B[k]+sum(MM_W[i][k]*(f-MM_MU[i])/MM_SD[i] for i,f in enumerate([cx[6],sum(pc),sum(sorted(pc,reverse=True)[:5]),cx[3],cx[2]])) for k in range(3)]
 ev=[ep(s-max(sm))*a for s,a in zip(sm,[18/17,9/17,18/17])];se=sum(ev)
 post=[e/se*(1-pa) for e in ev]+[pa]
 pbk=[[sig(z+DELTA[k]) for z in zc] for k in range(4)]
 return [rows[i][0] for i in choose(pbk,post,sorted(range(n),key=lambda i:-R[i]),n)]
def main():
 try:fs=[f for f in os.listdir('/input') if f.endswith('.in')]
 except Exception:fs=[]
 os.makedirs('/output',exist_ok=True)
 for fn in fs:
  r=[]
  try:
   with open('/input/'+fn,encoding='utf-8-sig') as fh:r=solve(json.load(fh))
  except Exception:r=[]
  with open('/output/'+fn[:-3]+'.out','w') as fh:json.dump({'ranked':r},fh)
if __name__=='__main__':main()
