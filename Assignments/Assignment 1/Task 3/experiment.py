"""Task 3: tablet colour check with RGB, HSV, CIE L*a*b* and ResNet-18 features.
Default: renders SYNTHETIC blister strips. For real photos: python experiment.py labels.csv
labels.csv columns: file,split(cal/test),light(high/low),x,y,r,colour"""
import sys, csv, json, time
import cv2, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from resnet_features import build, embed

NAMES = ['white', 'yellow', 'pink']; R = 40                 # 8 mm tablet at 0.1 mm/pixel
ALBEDO = {'white': (226,224,218), 'yellow': (232,204,92), 'pink': (232,160,176)}   # sRGB
rng = np.random.default_rng(7)
def to_lin(s): return (np.asarray(s, np.float32)/255.0)**2.2
def to_u8(l): return (np.clip(l, 0, 1)**(1/2.2)*255).round().astype(np.uint8)

def render_strip(colours, exposures):
    """One 120 x 90 mm frame in linear light; the same scene is exposed at each level."""
    lin = np.full((900,1200,3), 0.06, np.float32)                       # dark belt
    foil = 0.34 + cv2.GaussianBlur(rng.normal(0,1,(600,900)).astype(np.float32), (0,0), 6)*0.35
    lin[150:750,150:1050] = foil[...,None]
    pos = [(240+180*c, 300+300*r) for r in range(2) for c in range(5)]
    yy, xx = np.mgrid[0:900, 0:1200]
    for (x,y), name in zip(pos, colours):
        base = to_lin(np.array(ALBEDO[name]) + rng.normal(0,7,3))*0.80*rng.uniform(.9,1.1)
        d = np.hypot(xx-x, yy-y); m = d <= R
        lin[m] = base[::-1]*(1 - 0.25*(d[m]/R)**2)[:,None]              # BGR, domed shading
        gx, gy = x+rng.uniform(-20,20), y+rng.uniform(-20,20)           # specular glare from PVC
        glare = rng.uniform(.3,1.0)*np.exp(-((xx-gx)**2+(yy-gy)**2)/(2*rng.uniform(5,13)**2))
        lin += (glare*m)[...,None].astype(np.float32)
    noise = rng.normal(0, .006, lin.shape).astype(np.float32)
    return [to_u8(lin*e + noise) for e in exposures], pos

def pixels(img, x, y, r=34):
    """All pixels of one tablet (position is taken as known from the pocket layout)."""
    roi = img[y-r:y+r+1, x-r:x+r+1]; yy, xx = np.mgrid[-r:r+1, -r:r+1]
    return roi[xx**2+yy**2 <= r*r].reshape(-1,1,3)

# ---------- features: one 3-value vector per tablet ----------
def f_rgb(p):                       # A: median raw channels, returned as R,G,B
    return np.median(p[:,0,:], axis=0)[::-1]
def f_hsv(p):                       # B: drop highlights and shadow, circular mean of hue
    h = cv2.cvtColor(p, cv2.COLOR_BGR2HSV)[:,0,:].astype(float)
    keep = ~((h[:,2] > 245) & (h[:,1] < 60)) & (h[:,2] > 40)
    if keep.sum() > 50: h = h[keep]
    a = h[:,0]*np.pi/90                                 # OpenCV hue 0..179 -> radians
    hue = (np.arctan2((h[:,1]*np.sin(a)).mean(), (h[:,1]*np.cos(a)).mean())*90/np.pi) % 180
    return np.array([hue, np.median(h[:,1]), np.median(h[:,2])])
def f_lab(p):                       # C: median L*, a*, b* in true CIE units
    l = np.median(cv2.cvtColor(p, cv2.COLOR_BGR2LAB)[:,0,:].astype(float), axis=0)
    return np.array([l[0]*100/255, l[1]-128, l[2]-128])
FEATS = {'RGB': f_rgb, 'HSV': f_hsv, 'Lab': f_lab}

# ---------- classifiers, calibrated on normal-light calibration tablets only ----------
def fit(F, y):
    ref = {k: {c: F[k][y==c].mean(0) for c in range(3)} for k in ('RGB','Lab')}
    T = {'B': (ref['RGB'][0][2]+max(ref['RGB'][1][2], ref['RGB'][2][2]))/2,   # white has high blue
         'G': (ref['RGB'][1][1]+ref['RGB'][2][1])/2,                          # yellow vs pink
         'S': (F['HSV'][y==0,1].max()+F['HSV'][y>0,1].min())/2}
    return ref, T

def predict(kind, v, ref, T):
    if kind == 'RGB': return 0 if v[2] > T['B'] else (1 if v[1] > T['G'] else 2)
    if kind == 'HSV':
        if v[1] < T['S']: return 0
        return 1 if 12 <= v[0] <= 45 else 2             # pink wraps: >45 or <12
    return min(range(3), key=lambda c: np.hypot(*(v[1:]-ref['Lab'][c][1:])))  # a*, b* distance

def main():
    samples = []        # (split, light, label, pixels, crop)
    if len(sys.argv) > 1:
        for row in csv.DictReader(open(sys.argv[1])):
            im = cv2.imread(row['file']); x, y, r = (int(row[k]) for k in 'xyr')
            samples.append((row['split'], row['light'], NAMES.index(row['colour']),
                            pixels(im,x,y,int(r*.85)), im[y-r:y+r+1, x-r:x+r+1]))
    else:
        for split, n in (('cal',3), ('test',6)):
            labels = rng.permutation(np.repeat(np.arange(3), n*10//3))
            for s in range(n):
                lab = labels[s*10:s*10+10]
                imgs, pos = render_strip([NAMES[i] for i in lab], (1.0, 0.5, 2.0))
                for light, im in zip(('high','low','double'), imgs):
                    if split == 'test' and s == 0: cv2.imwrite(f'strip_{light}.png', im)
                    for (x,y), c in zip(pos, lab):
                        samples.append((split, light, int(c), pixels(im,x,y), im[y-R:y+R+1,x-R:x+R+1]))
    pick = lambda sp, li: [s for s in samples if s[0]==sp and s[1]==li]
    cal = pick('cal','high'); ycal = np.array([s[2] for s in cal])
    Fcal = {k: np.array([f(s[3]) for s in cal]) for k, f in FEATS.items()}
    ref, T = fit(Fcal, ycal)

    sess = build('r18.pth')
    E = np.array([embed(sess, s[4]) for s in cal]); E /= np.linalg.norm(E,axis=1,keepdims=True)
    cent = np.array([E[ycal==c].mean(0) for c in range(3)])

    res = {'thr': T, 'ref': {k:{NAMES[c]:ref[k][c].tolist() for c in range(3)} for k in ref}, 'acc':{}, 'swap':{}}
    store = {}
    for light in ('high','low','double'):
        te = pick('test', light)
        if not te: continue
        y = np.array([s[2] for s in te])
        for k, f in FEATS.items():
            F = np.array([f(s[3]) for s in te]); pr = np.array([predict(k,v,ref,T) for v in F])
            store[k,light] = (F, y)
            res['acc'][f'{k},{light}'] = [int((pr==y).sum()), len(y), [int((pr[y==c]==c).sum()) for c in range(3)]]
            sw = np.array([predict(k, f(s[3][...,::-1].copy()), ref, T) for s in te])   # RGB fed as BGR
            res['swap'][f'{k},{light}'] = [int((sw==y).sum()), len(y)]
        Z = np.array([embed(sess, s[4]) for s in te]); Z /= np.linalg.norm(Z,axis=1,keepdims=True)
        pr = (Z @ (cent/np.linalg.norm(cent,axis=1,keepdims=True)).T).argmax(1)
        store['ResNet',light] = (Z, y)
        res['acc'][f'ResNet,{light}'] = [int((pr==y).sum()), len(y), [int((pr[y==c]==c).sum()) for c in range(3)]]

    # hue wrap-around, brightness sensitivity and Delta E to reference
    F, y = store['HSV','high']
    naive = [np.median(cv2.cvtColor(s[3],cv2.COLOR_BGR2HSV)[:,0,0]) for s in pick('test','high')]
    hp = np.concatenate([cv2.cvtColor(s[3],cv2.COLOR_BGR2HSV)[:,0,0] for s in pick('test','high') if s[2]==2]).astype(int)
    res['wrap'] = {'low_frac': float((hp<12).mean()), 'high_frac': float((hp>150).mean()),
                   'arith': float(hp.mean()), 'circ': float((np.angle(np.exp(1j*hp*np.pi/90).mean())*90/np.pi)%180)}
    res['shift'] = {k: np.abs(store[k,'high'][0]-store[k,'low'][0]).mean(0).tolist() for k in FEATS}
    res['dE'] = {}
    for light in ('high','low'):
        F, y = store['Lab',light]
        res['dE'][light] = {NAMES[c]: [float(np.linalg.norm(F[y==c]-ref['Lab'][c],axis=1).mean()),
                  float(np.linalg.norm(F[y==c,1:]-ref['Lab'][c][1:],axis=1).mean())] for c in range(3)}

    # glare stress test: saturate the left part of every test tablet crop
    res['glare'] = {}
    for frac in (0, .2, .4, .6):
        for k, f in FEATS.items():
            ok = 0
            for sm in pick('test','high'):
                p = sm[3].copy(); n = int(frac*len(p))
                if n: p[rng.choice(len(p), n, replace=False)] = 255
                ok += predict(k, f(p), ref, T) == sm[2]
            res['glare'][f'{k},{frac}'] = int(ok)

    # timing: 10 tablets per strip, median of repeats
    ten = pick('test','high')[:10]
    def bench(fn, n):
        t = []
        for _ in range(n):
            a = time.perf_counter(); fn(); t.append((time.perf_counter()-a)*1000)
        return float(np.median(t))
    res['time'] = {k: bench(lambda: [predict(k,f(s[3]),ref,T) for s in ten], 100) for k,f in FEATS.items()}
    res['time']['ResNet'] = bench(lambda: [embed(sess,s[4]) for s in ten], 10)
    big = rng.integers(0,256,(900,1200,3),np.uint8)
    res['conv'] = {'HSV': bench(lambda: cv2.cvtColor(big,cv2.COLOR_BGR2HSV),100),
                   'Lab': bench(lambda: cv2.cvtColor(big,cv2.COLOR_BGR2LAB),100)}
    a, b = np.array([[200]],np.uint8), np.array([[100]],np.uint8)
    res['add'] = [int(cv2.add(a,b)[0,0]), int((a+b)[0,0])]
    if len(sys.argv) == 1:
        im = cv2.imread('strip_high.png')
        res['array'] = {'shape': list(im.shape), 'dtype': str(im.dtype), 'px': im[300,240].tolist(),
                        'nbytes': int(im.nbytes), 'png': len(cv2.imencode('.png', im)[1])}
    json.dump(res, open('results.json','w'), indent=1)

    # ---------- plots ----------
    col = ['0.55', 'goldenrod', 'deeppink']
    axes_info = {'RGB':((2,1),('Blue','Green'),(2,1,0),('R','G','B')),
                 'HSV':((0,1),('Hue (0-179)','Saturation'),None,('H','S','V')),
                 'Lab':((1,2),('a*','b*'),None,('L*','a*','b*'))}
    plt.rcParams.update({'font.family':'serif','font.serif':['Times New Roman','Liberation Serif'],'font.size':13})
    for k, (ij, labels, _, chn) in axes_info.items():
        fig, ax = plt.subplots(2,3,figsize=(10,6.4))
        for r, light in enumerate(('high','low')):
            F, y = store[k,light]
            i, j = (2,1) if k=='RGB' else ij
            for c in range(3): ax[r,0].scatter(F[y==c,i],F[y==c,j],c=col[c],s=18,label=NAMES[c])
            ax[r,0].set(xlabel=labels[0],ylabel=labels[1],title=f'{light} light')
            for n, ch in enumerate((ij[0], ij[1])):
                bins = np.linspace(min(store[k,l][0][:,ch].min() for l in ('high','low')),
                                   max(store[k,l][0][:,ch].max() for l in ('high','low'))+1, 25)
                for c in range(3): ax[r,n+1].hist(F[y==c,ch],bins=bins,color=col[c],alpha=.75)
                ax[r,n+1].set(title=f'{chn[ch]}, {light}', ylabel='tablets')
        ax[0,0].legend(fontsize=10); plt.tight_layout(); plt.savefig(f'plot_{k}.png',dpi=170); plt.close()
    fig, ax = plt.subplots(1,2,figsize=(10,3.8))
    base = store['ResNet','high'][0]; mu = base.mean(0); V = np.linalg.svd(base-mu)[2][:2]
    for n, light in enumerate(('high','low')):
        Z, y = store['ResNet',light]; P = (Z-mu)@V.T
        for c in range(3): ax[n].scatter(*P[y==c].T,c=col[c],s=20,label=NAMES[c])
        ax[n].set(title=f'ResNet-18 features, {light} light',xlabel='PC 1',ylabel='PC 2')
    ax[0].legend(fontsize=10); plt.tight_layout(); plt.savefig('plot_ResNet.png',dpi=170); plt.close()

if __name__ == '__main__': main()
