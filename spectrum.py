import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

def frames(a):
    f=sliding_window_view(a,64,axis=0)[::5]
    f=(f-f.mean(-1,keepdims=True))*np.hanning(64)
    return abs(np.fft.rfft(f,axis=-1)[...,1:]).mean(1).T

def signal(win):
    # 50 data subcarriers, I/Q orientation does not affect these magnitudes
    c=win.astype(float).reshape(250,52,2)[:,2:]
    h=c[:,:,0]+1j*c[:,:,1];a=np.abs(h);norm=np.maximum(a.mean(1,keepdims=True),1)
    spatial=12*a/norm
    ph=h[:,5:]*h[:,:-5].conj()
    ph=ph*np.exp(-1j*np.angle(ph.sum(1,keepdims=True)))/norm**2
    views=[frames(a),frames(spatial),frames(norm),6*frames(np.c_[ph.real,ph.imag])]
    spec=np.stack([z[:16] for z in views])
    return np.rint(26*np.log2(1+spec)).clip(0,255).astype('u1')



def wide(win):
    x=win.astype(float).reshape(250,52,2)[:,2:]
    h=x[:,:,0]+1j*x[:,:,1]; a=abs(h);r=np.maximum(a.mean(1,keepdims=True),1)
    n=h/r
    b=n[:,5:]*n[:,:-5].conj()
    b=b*np.exp(-1j*np.angle(b.sum(1,keepdims=True)))
    # Reference each frame to the normalized subcarrier pattern in the same window.
    ref=n[np.argmin(abs(r[:,0]-np.median(r)))]
    q=n*np.exp(-1j*np.angle((n*ref.conj()).sum(1,keepdims=True)))
    m=12*a/r
    qq=12*np.c_[q.real,q.imag]
    sigs=[a,m,r,6*np.c_[b.real,b.imag],qq]
    # Motion envelope of common-phase aligned temporal differences
    sigs.append(np.linalg.norm(qq-np.roll(qq,1,axis=0),axis=1,keepdims=True)/10)
    def transform(x):
        c=x-x.mean(0,keepdims=True)
        z=np.abs(np.fft.rfft(c*np.hanning(250)[:,None],axis=0)[1:65]).mean(1)
        return np.clip(np.rint(26*np.log2(1+z)),0,255).astype('u1')
    return np.stack([transform(x) for x in sigs])


def groups(p):
    f=p.astype(float)
    top=f[:,:,8:].mean(2,keepdims=True)
    z=f[:,:,:8]-top
    band=np.stack([x.mean(2) for x in np.split(z,[2,4],axis=2)],axis=2)
    def combine(arr):return np.column_stack([x.reshape(len(f),-1) for x in arr])
    def pooled(x):
        return combine([x.mean(-1),x.std(-1),abs(np.diff(x,axis=-1)).mean(-1)])
    def desc2(x):
        return combine([np.percentile(x,q,axis=-1) for q in [15,50,85]]+[np.sqrt(np.mean((x[...,k:]-x[...,:-k])**2,-1)) for k in [1,2,4,8]])
    def local(x):
        return combine([pooled(x),np.abs(np.diff(x,n=2,axis=-1)).mean(-1)])
    def sub(x):
        b=x-x.mean(-1,keepdims=True)
        y=np.abs(np.fft.rfft(b,axis=-1))[:,:, :,1:]
        return combine([pooled(x)]+[g.mean(-1) for g in np.split(y,[2,5,10],axis=-1)])
    return [pooled(band),local(band),pooled(z),desc2(band),sub(band),desc2(z),sub(z),local(z)]
def features(variant,pack):
    t=pack[:,:2048].reshape(-1,4,16,32) if variant!='old' else pack.reshape(-1,4,16,38)
    g=groups(t); local=g[0]
    # Rich server and compact sensor see only bytes in their common packet.
    s=np.column_stack(g)
    if variant=='old':return local,s
    u=pack[:,2048:].reshape(-1,6,64).astype(float)
    a=u-u[:,:,32:].mean(-1,keepdims=True)
    def flat(z):return z.reshape(len(z),-1)
    def peaks(a):
        v=a[:,:,2:18]
        return np.stack([v.argmax(-1),v.max(-1),v.std(-1),v.max(-1)-v.mean(-1),a[:,:,2:8].mean(-1)-a[:,:,8:16].mean(-1),a[:,:,1:16].mean(-1)-a[:,:,16:32].mean(-1)],axis=2)
    p=peaks(a)
    bands=np.stack([a[:,:,i:j].mean(2) for i,j in [(1,4),(4,7),(7,10),(10,16),(16,32)]],2)
    shape=np.column_stack([flat(bands),flat(p)])
    if variant=='dual':local=np.column_stack([local,flat(p)])
    if variant=='band':local=np.column_stack([local,flat(bands),flat(p)])
    if variant=='peak':local=np.column_stack([local,flat(bands)])
    rich=np.column_stack([flat(a[:,:,:24]),shape,flat(np.diff(a[:,:,:24],axis=2))])
    return local,np.column_stack([s,rich]) if variant!='peak' else np.column_stack([local,rich])


def packet(window):
    """Encode one 250 x 52 x 2 real-valued I/Q window into 2,432 uint8 values."""
    window = np.asarray(window)
    if window.shape != (250, 52, 2) or np.iscomplexobj(window) or not np.isfinite(window).all():
        raise ValueError("Expected a finite real array with shape (250, 52, 2)")
    indices = np.rint(np.linspace(0, 37, 32)).astype(int)
    return np.concatenate((signal(window)[:, :, indices].ravel(), wide(window).ravel()))


def descriptors(packets):
    """Return the device and server features for a batch of 8-bit packets."""
    packets = np.asarray(packets)
    if packets.dtype != np.uint8 or packets.ndim != 2 or packets.shape[1] != 2432:
        raise ValueError("Expected a uint8 array with shape (batch, 2432)")
    return features("band", packets)
