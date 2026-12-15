# Builds static/face-mesh.json: a procedural low-poly face template (not a real person) for the hero animation.
# Run from the repo root: python tools/build_face_mesh.py
import numpy as np, json, cv2, math
rng=np.random.default_rng(29)
def bez(pts,n):
    pts=np.array(pts,float); out=[]
    # Catmull-Rom through pts
    P=np.vstack([pts[0],pts,pts[-1]])
    for i in range(1,len(P)-2):
        for t in np.linspace(0,1,n,endpoint=False):
            t2,t3=t*t,t*t*t
            out.append(0.5*((2*P[i])+(-P[i-1]+P[i+1])*t+(2*P[i-1]-5*P[i]+4*P[i+1]-P[i+2])*t2+(-P[i-1]+3*P[i]-3*P[i+1]+P[i+2])*t3))
    out.append(pts[-1]); return np.array(out)
def mirror(c): return [(1-x,y) for x,y in c]
strokes={}
jaw=[(0.07,0.40),(0.09,0.60),(0.15,0.80),(0.27,0.97),(0.40,1.07),(0.5,1.09),(0.60,1.07),(0.73,0.97),(0.85,0.80),(0.91,0.60),(0.93,0.40)]
head=[(0.07,0.40),(0.09,0.20),(0.22,0.06),(0.40,0.0),(0.6,0.0),(0.78,0.06),(0.91,0.20),(0.93,0.40)]
browL=[(0.17,0.36),(0.25,0.315),(0.34,0.31),(0.43,0.335)]
eyeLu=[(0.22,0.455),(0.27,0.425),(0.33,0.415),(0.39,0.43),(0.43,0.455)]
eyeLd=[(0.22,0.455),(0.28,0.475),(0.34,0.48),(0.43,0.455)]
noseL=[(0.455,0.44),(0.45,0.56),(0.43,0.665),(0.405,0.70)]
nostril=[(0.405,0.70),(0.43,0.735),(0.47,0.745),(0.5,0.74),(0.53,0.745),(0.57,0.735),(0.595,0.70)]
lipU=[(0.355,0.855),(0.41,0.83),(0.47,0.82),(0.5,0.83),(0.53,0.82),(0.59,0.83),(0.645,0.855)]
mouth=[(0.355,0.855),(0.43,0.865),(0.5,0.868),(0.57,0.865),(0.645,0.855)]
lipD=[(0.355,0.855),(0.42,0.9),(0.5,0.915),(0.58,0.9),(0.645,0.855)]
neckL=[(0.30,1.00),(0.31,1.15),(0.30,1.30)]
cheekL=[(0.16,0.60),(0.22,0.66),(0.30,0.70)]
S={"jaw":jaw,"head":head,"browL":browL,"browR":mirror(browL),"eyeLu":eyeLu,"eyeLd":eyeLd,"eyeRu":mirror(eyeLu),"eyeRd":mirror(eyeLd),
   "noseL":noseL,"noseR":mirror(noseL),"nostril":nostril,"lipU":lipU,"mouth":mouth,"lipD":lipD,"neckL":neckL,"neckR":mirror(neckL)}
pts=[];strk={}
def add(p):
    for i,q in enumerate(pts):
        if (q[0]-p[0])**2+(q[1]-p[1])**2<0.012**2: return i
    pts.append((float(p[0]),float(p[1]))); return len(pts)-1
for k,c in S.items():
    seg=bez(c,3 if k not in("jaw","head") else 4)
    strk[k]=[add(p) for p in seg]
# irises
for cx in (0.325,0.675):
    for t in np.linspace(0,2*np.pi,9,endpoint=False): add((cx+0.024*math.cos(t),0.448+0.024*math.sin(t)))
# interior scatter
outline=np.array(bez(head,4).tolist()+bez(jaw,4)[::-1].tolist(),np.float32)
def inside(p,m=0.0): return cv2.pointPolygonTest(outline*1000,(p[0]*1000,p[1]*1000),True)>=m*1000
for y in np.arange(0.04,1.08,0.075):
    for x in np.arange(0.08,0.95,0.075):
        p=(x+rng.uniform(-0.025,0.025),y+rng.uniform(-0.025,0.025))
        if inside(p,0.015): add(p)
for p in [(0.33,1.2),(0.5,1.15),(0.67,1.2),(0.42,1.28),(0.58,1.28),(0.36,1.06),(0.64,1.06)]: add(p)
LM=[add((0.325,0.448)),add((0.675,0.448)),add((0.5,0.735)),add((0.37,0.855)),add((0.63,0.855))]
P=np.array(pts)
sub=cv2.Subdiv2D((-1000,-1000,3000,3000))
for p in P: sub.insert((float(p[0]*1000),float(p[1]*1000)))
idx={(round(p[0]*1000,1),round(p[1]*1000,1)):i for i,p in enumerate(P)}
def near(v): return int(np.argmin(((P*1000-v)**2).sum(1)))
tris=[]
for t in sub.getTriangleList():
    a=np.array(t).reshape(3,2)
    if np.any(np.abs(a)>2000): continue
    ids=[near(v) for v in a]; q=P[ids]
    L=max(np.linalg.norm(q[i]-q[(i+1)%3]) for i in range(3))
    c=q.mean(0)
    neck= c[1]>1.0 and 0.28<c[0]<0.72
    if L>0.15 or not (inside(c,-0.005) or neck): continue
    tris.append(ids)
# depth for fake 3D: ellipsoid + nose
def z(p):
    x=(p[0]-0.5)/0.5; y=(p[1]-0.55)/0.65
    d=max(0,1-x*x-0.35*y*y)**0.5*0.32
    d+=0.09*math.exp(-((p[0]-0.5)**2/0.004+(p[1]-0.66)**2/0.03))
    return round(d,4)
out={"points":[[round(p[0],4),round(p[1],4),z(p)] for p in P],"tris":tris,"strokes":strk,
     "landmarks":LM}
json.dump(out,open("static/face-mesh.json","w"),separators=(",",":"))
print(len(P),len(tris))
W=500;can=np.full((700,W,3),(32,22,13),np.uint8)
T=lambda p:(int(40+p[0]*420),int(20+p[1]*420))
for t in tris: cv2.polylines(can,[np.int32([T(P[i]) for i in t])],True,(160,150,140),1,cv2.LINE_AA)
for k,s in strk.items(): cv2.polylines(can,[np.int32([T(P[i]) for i in s])],False,(255,245,235),2,cv2.LINE_AA)
cv2.imwrite("face-mesh-preview.png",can) if __import__("sys").argv[1:] == ["--preview"] else None
