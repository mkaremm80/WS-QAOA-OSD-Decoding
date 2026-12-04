import numpy as np
from scipy.stats import norm
def biawgn_CV(snr_es_lin, n=400001):
    sig2=1/(2*snr_es_lin); s=np.sqrt(sig2)
    y=np.linspace(1-12*s,1+12*s,n); f=norm.pdf(y,1,s)
    i=1-np.log2(1+np.exp(-2*y/sig2))
    dy=y[1]-y[0]; C=np.sum(f*i)*dy; V=np.sum(f*(i-C)**2)*dy
    return C,V
def na_bler(n,k,ebn0_db):
    R=k/n; es=R*10**(ebn0_db/10); C,V=biawgn_CV(es)
    return norm.sf((n*C-k+0.5*np.log2(n))/np.sqrt(n*V))
if __name__=='__main__':
    for db in [2,2.5,3,3.5,4,4.5]: print(db, na_bler(128,64,db))
