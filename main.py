import json as j,sys
from math import log,exp,sqrt,erf,log2
from os import path as p,makedirs as md,listdir as ld
from bisect import bisect_left as bl,bisect_right as br
def F(x,d=0):
 try:v=float(x)
 except Exception:return d
 return d if v!=v or abs(v)==1e999 else v
def C(g):
 if not isinstance(g,dict):return None
 i=g.get("id")
 if not isinstance(i,str) or not i:return None
 v=F(g.get("visits"));f=F(g.get("favorites"));s=F(g.get("avg_session_min"));a=F(g.get("days_since_release"),30.)
 d=[];dv=g.get("daily_visits")
 if isinstance(dv,list):
  for x in dv:
   y=F(x);d.append(y if y>0 else 0)
 return i,max(v,0),max(f,0),max(s,0),a if a>=1 else 1,d
def O(p):
 n=len(p)
 if n<2:return 0,(p[0][1] if p else 0),0,0
 x=sum(a for a,b in p)/n;y=sum(b for a,b in p)/n
 e=sum((a-x)**2 for a,b in p)
 s=sum((a-x)*(b-y) for a,b in p)/e if e>0 else 0
 t=sum((b-y)**2 for a,b in p)
 r=sum((b-(y+s*(a-x)))**2 for a,b in p)
 return s,y-s*x,(1-r/t if t>1e-12 else 0),sqrt(r/n)
def G(l,s,m):
 if m<=0 or l<=0:return 0
 if abs(s)<1e-12:return l*m
 e=exp(s)
 if s>0:
  t=int(14/s)
  if t<m:return (l*e*(exp(s*t)-1)/(e-1) if t>0 else 0)+l*exp(14)*(m-t)
 return l*e*(exp(s*m)-1)/(e-1)
def J(l,s,g=30):
 t=G(l,s,g)
 if g<30:
  e=exp(-.15);t+=l*exp(min(s*g,14))*e*(1-exp(-.15*(30-g)))/(1-e)
 return t
def R(l,n):
 if l<=0:return 1
 a,b=-.5,1.2
 for _ in range(24):
  m=.5*(a+b)
  if J(l,m)<n:a=m
  else:b=m
 return .5*(a+b)
def D(l,s,n):
 if l<=0 or G(l,s,60)<n:return 60
 a,b=1,60
 while a<b:
  m=(a+b)//2
  if G(l,s,m)>=n:b=m
  else:a=m+1
 return a
def E(v):
 if not v:return 0
 v=sorted(v);n=len(v)
 return v[n//2] if n%2 else .5*(v[n//2-1]+v[n//2])
def T(gs):
 r=[];s=[]
 for g in gs:
  v,d=g[1],g[5]
  if v>=25000 and len(d)>=6:
   a=sum(d[:3])/3;b=sum(d[-3:])/3
   if a>0:r.append(log((b+1)/(a+1)))
   q=[(i,log(x+1)) for i,x in enumerate(d) if x>0]
   if len(q)>=4:s.append(O(q)[0])
 return E(r),E(s),len(r)
def Q(v,l,s,g=30):return log((v+J(l,s,g))/1e5)
def H(g,dr,ds):
 _,v,fn,s,a,d=g
 n=len(d)
 l3=sum(d[-3:])/min(3,n) if n else 0
 p=[(i,log(x+1)) for i,x in enumerate(d) if x>0]
 nz=len(p)
 sl,ic,r2,rs=O(p)
 if nz>=2:
  tw=sum(sqrt(d[q[0]])+1 for q in p)
  mx=sum((sqrt(d[q[0]])+1)*q[0] for q in p)/tw
  my=sum((sqrt(d[q[0]])+1)*q[1] for q in p)/tw
  de=sum((sqrt(d[q[0]])+1)*(q[0]-mx)**2 for q in p)
  sw=sum((sqrt(d[q[0]])+1)*(q[0]-mx)*(q[1]-my) for q in p)/de if de>0 else sl
 else:sw=sl
 pr=[q for q in p if q[0]>=n-7];pe=[q for q in p if q[0]<n-7]
 sr=O(pr)[0] if len(pr)>=2 else sl
 se=O(pe)[0] if len(pe)>=2 else sl
 b2=len(pr)>=2 and len(pe)>=2
 jm=[]
 for i in range(1,n):
  if d[i-1]>0 and d[i]>0:jm.append(log(d[i]+1)-log(d[i-1]+1))
 mj=max(jm) if jm else 0
 td=sum(d);sp=max(d)/td if td>0 else 0
 rc=max(r2,0);pd=1+max(0,mj-.9)*1.5
 cl=sl*rc/pd;s2=sl*rc
 fv=min(fn/v,1) if v>0 else 0;lf=log(fv+.002);ls=log(s+.3)
 st=(lf-log(.05))+.8*(ls-log(12));nd=max(1e5-v,1);f30=30*l3/nd
 m30=Q(v,l3,cl);mr=Q(v,l3,s2);m14=Q(v,l3,cl,10);m21=Q(v,l3,cl,20)
 dn=D(l3,cl,nd);dnr=D(l3,sr,nd)
 sq=R(l3,nd);sqm=cl-sq
 nv=[x for x in d if x>0];fl=nv[0] if nv else 0
 fr=log((l3+1)/(fl+1)) if nv else 0
 if nv:
  mv=sum(nv)/len(nv);cv=sqrt(sum((x-mv)**2 for x in nv)/len(nv))/mv if mv>0 else 0
 else:cv=0
 ln=a<14;a1=a<=1;a2=a<=2;a5=a<=5
 ft=abs(sl)<.03 and nz>=8;gr=log((l3+1)/(sum(d[:3])/3+1)) if n>=3 else 0
 sh=nz/(nz+4);ra=rc*max(0,(nz-2)/nz) if nz else 0
 cs=sl*ra*sh/pd;su=min(se,sr)*ra if b2 else cs
 if nz>=3:
  mp=sum(q[0] for q in p)/nz;sx=sum((q[0]-mp)**2 for q in p)
  tt=sl/(rs/sqrt(sx)) if sx>0 and rs>1e-9 else 0
  tt=max(-8,min(8,tt))
 else:tt=0
 lv=exp(max(-2,min(12,ic+sl*(n-1))))-1 if nz>=2 else l3
 lu=.5*(l3+lv)
 ms=Q(v,l3,cs);mf=Q(v,lu,cs);md=Q(v,l3,cs+ds)
 dns=D(l3,cs,nd);dnf=D(lu,cs,nd);dnh=max(0,30-dns)/10
 lgf=log(fl+2);fh=ln*max(0,lgf-log(1200))
 lm=Q(v,l3,cs+.03*st) if ln else ms
 cw=sw*ra*sh/pd;mw=Q(v,lu,cw)
 dnw=D(lu,cw,nd);dhw=max(0,30-dnw)/10;sqw=cw-sq
 m4=Q(v,lu,cw,12);s3=O(p[-3:])[0] if nz>=3 else sl;lj=jm[-1] if jm else 0
 du=max(6,min(30,12+5*st));dm=Q(v,lu,cw,round(du))
 fs=fl/v if v>0 else 0;ll=log(l3+2)
 f=[1,log(v+10),ll,l3/1000,rc,rs,sp,s2,fv,lf,s/10,ls,st,log(a),ln,a2,a5,nz/14,min(f30,3),m30,m14,m21,dn/30,sqm,fr,cv,ds,dr*cl,dr*m30,cl*st,ln*ll,ft*ll,0,0,0,gr,mr,dnr/30,cs,ms,dns/30,dnh,dnh*st,su,tt/4,lgf,fh,ln*cs,a1*ll,a2*ll,cs-ds,md,log(lv+2),mf,dnf/30,ra,lm,a1,mw,sqw,dhw,st*st/4,lf*ls/4,m4,cs*st*st/4,s3,lj,dm,dhw*dr,mw*dr,su-ds,dhw*(1-ln),fs,dhw*st]
 return f,mw,dnw
MU=[0,8.07,4.74,.297,.418,.213,.206,.00829,.0525,-3.06,1.39,2.49,-.0613,3.57,.256,.0563,.144,.852,.0999,-2.21,-2.72,-2.41,1.85,-.155,.163,.389,-.00113,.00423,.0867,.00428,1.43,1.46,.497,.496,.497,1.48,-2.15,1.74,.00276,-2.41,1.92,.0172,-.00107,-.0041,.018,4.58,.0173,-.001,.103,.287,.00389,-2.38,4.73,-2.4,1.93,.308,-2.41,.0224,-2.4,-.157,.0154,.236,-1.85,-2.71,.000697,.0103,.0283,-2.72,.00331,.0634,-.00297,.0123,.0948,-.00105]
SD=[1,1.3,1.51,.47,.345,.212,.183,.083,.0298,.568,.775,.599,.969,1.58,.437,.231,.351,.288,.167,1.8,1.29,1.56,.376,.108,.911,.442,.0185,.0169,.576,.0805,2.51,2.06,.289,.289,.289,2.42,1.87,.525,.0347,1.34,.251,.126,.146,.0468,1.06,1.52,.11,.0176,.697,1.2,.0335,1.39,1.49,1.34,.244,.275,1.36,.148,1.35,.0791,.117,.313,.353,1.22,.0137,.297,.488,1.23,.0317,.556,.0449,.104,.179,.133]
WR=[9.05,.0392,-.0249,-.12,-.0259,-.0312,.0604,-.0651,-.0261,.0269,-.0085,.0224,.0268,-.0324,.0671,.0309,.0206,.0127,.0167,.0892,.0634,.0761,-.0429,.138,-.117,-.11,.0355,.0419,.0998,.0406,-.0685,.0129,-.0747,.0329,.0183,-.042,-.149,.024,.0264,.0505,.00105,.0203,-.0288,-.00595,.0927,.0264,-.00408,.00362,.00905,-.0501,.00771,.165,.109,.111,.000919,-.0177,.302,.155,.0768,-.0208,.00867,.00775,-.00967,.0732,-.0283,.00418,.0361,.35,-.014,-.108,-.0208,-.0118,-.0333,.0276]
WL=[-6.26,-.0323,.506,-.65,-.181,-.34,-.261,-.405,-.299,.517,.329,.256,.43,-.366,-.252,-.564,.495,.179,-.677,.244,-.126,.0397,-.531,.0579,-.0119,-.665,.157,.257,.185,.0056,-.267,.422,-.422,.173,.534,.476,.118,-.216,.183,-.029,-.504,.198,-.299,-.159,-.00868,.473,-.693,-.432,.656,-.0972,.103,-.282,.669,-.00339,-.725,-1.07,.397,.102,-.0575,.385,.449,-.295,.318,-.0632,-.112,-.486,.479,.409,-.15,-1.63,-.23,-.203,-.197,.233]
WB=[-.523,.396,.421,.024,.0242,-.0473,-.0852,.165]
SG=[.657,.502,.272]
KP=[(-.2579,2/17),(-.0902,6/17),(.0008,3/17),(.2906,6/17)];RG=[(2,4),(4,8),(11,18)]
W=[1/log2(i+1) for i in range(1,11)];S=[0]
for x in W:S.append(S[-1]+x)
def L(p):p=min(max(p,1e-6),1-1e-6);return log(p/(1-p))
def P(f):
 u=0;z=0
 for x,m,s,r,l in zip(f,MU,SD,WR,WL):
  x=(x-m)/s;u+=r*x;z+=l*x
 z=max(-12,min(12,z));g=0 if f[14]>.5 else 1 if f[38]>.04 else 2
 r=L(.5*(1+erf((u-log(1e5))/SG[g]/sqrt(2))))
 z=WB[0]+WB[1]*r+WB[2]*z+WB[3]*r*r+WB[4]*z*z+WB[5]*r*z+WB[6]*(g==0)+WB[7]*(g==1)
 z=max(-15,min(15,z))
 return 1/(1+exp(-z))
def B(ps,c=25):
 d=[1]+[0]*c
 for p in ps:
  e=[0]*(c+1);q=1-p
  for i in range(c+1):
   x=d[i]
   if x:
    e[i]+=x*q;e[min(i+1,c)]+=x*p
  d=e
 return d
def Y(dr,ps):
 p=[q*exp(-.5*((dr-m)/.05)**2)/.05 for m,q in KP]
 d=B(ps)
 lk=[d[0]]+[sum(d[t] for t in range(lo,min(hi,25)+1)) for lo,hi in RG]
 t=0
 for i in range(4):
  p[i]*=max(lk[i],1e-9);t+=p[i]
 return [x/t for x in p] if t>0 else [0,.4,.2,.4]
def X(ps,po):
 es=[]
 for k in range(11):
  ls=ps[:k];bh={}
  for mk in range(1<<k):
   pr=1;ea=0;h=0
   for i in range(k):
    if mk>>i&1:pr*=ls[i];ea+=W[i];h+=1
    else:pr*=1-ls[i]
   bh.setdefault(h,[]).append((ea,pr))
  ph={};cu={}
  for h,v in bh.items():
   ph[h]=sum(p for e,p in v)
   v.sort(key=lambda x:-x[0])
   t=0;ne=[];ct=[]
   for e,p in v:t+=p;ne.append(-e);ct.append(t)
   cu[h]=(ne,ct)
  def pg(h,th):
   c=cu.get(h)
   if not c:return 0
   i=br(c[0],-th)
   return c[1][i-1] if i else 0
  rt=B(ps[k:]);ep=po[0]*5 if k==0 else 0
  for j,(lo,hi) in enumerate(RG):
   q=po[j+1]
   if q<=0:continue
   nm=0
   for h,pv in ph.items():
    for t,pt in enumerate(rt):
     if lo<=h+t<=hi:nm+=pv*pt
   if nm<=0:continue
   pp=0
   for bar in (.2,.4,.6):
    pb=0
    for h in ph:
     for t,pt in enumerate(rt):
      tt=h+t
      if tt<lo or tt>hi or pt==0:continue
      pb+=pg(h,bar*S[max(k,min(tt,10))]-1e-12)*pt
    pp+=pb/nm
   ep+=q*2*pp
  es.append(ep)
 b=0
 for k in range(1,11):b=k if es[k]>es[b]+1e-12 else b
 return b
def A(sn):
 gr=sn.get("games") if isinstance(sn,dict) else None
 gs=[];sd=set()
 if isinstance(gr,list):
  for x in gr:
   g=C(x)
   if g is None or g[0] in sd:continue
   sd.add(g[0]);gs.append(g)
 return gs
def N(sn):
 gs=A(sn)
 dr,ds,ne=T(gs);rw=[[g[0],g[1]<25000,*H(g,dr,ds),0] for g in gs]
 el=[r for r in rw if r[1]]
 if not el:return []
 for sc,dt in ((39,32),(38,33),(2,34)):
  vs=sorted(r[2][sc] for r in el);m=len(vs)
  for r in el:r[2][dt]=bl(vs,r[2][sc])/m
 if len(gs)<30 or ne<10:
  cd=[r for r in el if r[4]<=32 and r[3]>-.6]
  cd.sort(key=lambda r:(-r[3],r[0]))
  return [r[0] for r in cd[:10]]
 for r in el:r[5]=P(r[2])
 el.sort(key=lambda r:(-r[5],r[0]))
 ps=[r[5] for r in el]
 k=X(ps,Y(dr,ps))
 return [r[0] for r in el[:k]]
def V(sn):
 try:
  gs=A(sn)
  dr,ds,_=T(gs)
  cd=[]
  for g in gs:
   if g[1]>=25000:continue
   _,mw,dw=H(g,dr,ds)
   if dw<=30 and mw>-.3:cd.append((mw,g[0]))
  cd.sort(key=lambda x:(-x[0],x[1]))
  return [c[1] for c in cd[:10]]
 except Exception:return []
def Z(ip,op):
 pk=[]
 try:
  with open(ip,"rb") as fh:raw=fh.read()
  sn=j.loads(raw.decode("utf-8-sig"))
  try:pk=N(sn)
  except Exception:pk=V(sn)
 except Exception:pk=[]
 sd=set();cl=[]
 for q in pk:
  if isinstance(q,str) and q not in sd:
   sd.add(q);cl.append(q)
   if len(cl)==10:break
 tx=j.dumps({"ranked":cl},separators=(",",":"))+"\n"
 d=p.dirname(op)
 if d:md(d,exist_ok=True)
 with open(op,"w",encoding="utf-8") as fh:fh.write(tx)
def M(av):
 if len(av)>=3:Z(av[1],av[2]);return 0
 if p.isdir("/input"):
  for nm in sorted(n for n in ld("/input") if n.endswith(".in")):Z(p.join("/input",nm),p.join("/output",nm[:-3]+".out"))
 return 0
sys.exit(M(sys.argv))
