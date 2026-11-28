"""An exact jet outside the symmetry loci at H_5. Run with NumPy and SymPy."""
from math import gcd, lcm
from functools import reduce
import sys
import numpy as np
from sympy import Matrix
from sympy.polys.matrices import DomainMatrix
from order10_jets import Graph, multiply
from mixed_jets import independent_minor

def pack(a, d=1):
    a = np.asarray(a, dtype=object)
    g = reduce(gcd, (int(v) for v in a.flat), int(d))
    return a//g, d//g

def add(a,b):
    x,d=a; y,e=b; c=gcd(d,e)
    return pack(x*(e//c)+y*(d//c),d*(e//c))

def times(a,b,mat=False):
    x,d=a; y,e=b
    return pack(multiply(x,y,mat),d*e)

def scale(a,n,d=1):
    x,e=a
    return pack(x*n,e*d)

def one(x):
    v=np.zeros((4,)+np.shape(x),dtype=object);v[0]=x
    return (v,1)

def inverse_field_matrix(A):
    a,d=A;n=a.shape[1]
    M=multiply(a[:,:,:,None],np.eye(4,dtype=object)[:,None,None,:])
    Q=DomainMatrix.from_Matrix(Matrix(M.transpose(1,0,2,3).reshape(4*n,4*n).tolist()))
    Z=Q.to_field().inv().to_Matrix()[:,::4]*d
    c=lcm(*(int(v.q) for v in Z))
    v=np.array([int(x*c) for x in Z],dtype=object).reshape(n,4,n).transpose(1,0,2)
    return pack(v,c)

def entries(g,free,rest):
    rhs=add(times((g.jacobian[:,:,g.free],1),free,True),(g.equations(rest[0]),rest[1]))
    piv=scale(times((g.numerator,g.denominator),(rhs[0][:,g.rows],rhs[1]),True),-1)
    den=lcm(piv[1],free[1]);a=np.zeros((4,81),object)
    a[:,g.pivots]=piv[0]*(den//piv[1]);a[:,g.free]=free[0]*(den//free[1])
    return pack(a,den)

def jets(g,U,n):
    logs=[]; exps=[]; eqs=[]; phases=[]
    for j in range(1,n+1):
        r=one(np.zeros((90,10),int))
        for k in range(1,j):
            r=add(r,scale(times(logs[k-1],exps[j-k-1]),k,j))
        X=entries(g,U[j-1] if j<=len(U) else one(np.zeros(8,int)),r)
        logs.append((g.differences(X[0]),X[1]))
        exps.append(add(r,logs[-1]))
        eqs.append(pack(g.equations(exps[-1][0]),exps[-1][1]))
        phases.append(X)
    return eqs,phases

def shift(a,b):
    def idx(h):
        return [5*i+(j+b-2*c*a)%5 for i,c in enumerate(h) for j in range(5)]
    return idx([1,-1]),idx([2,-2])

def dephase(a):
    return a-a[:,0:1,:]-a[:,:,0:1]+a[:,0:1,0:1]

def unit_root(k):
    z=np.zeros(5,dtype=object);z[k%5]=1
    return z[:4]-z[4]

def velocity(g):
    X=entries(g,one(np.arange(1,9)),one(np.zeros((90,10),int)))
    A=np.zeros((4,10,10),object);A[:,1:,1:]=X[0].reshape(4,9,9)
    v=np.zeros_like(A)
    for k in range(5):
        for a,b in [(k,0),(0,k)]:
            row,col=shift(a,b)
            factor=(unit_root(k)+unit_root(-k))[:,None,None]
            v+=multiply(factor,dephase(A[:,row,:][:,:,col]))
    return pack(v[:,1:,1:].reshape(4,81)[:,g.free],5*X[1])

def join(cols):
    d=lcm(*(x[1] for x in cols))
    return pack(np.stack([x*(d//k) for x,k in cols],axis=-1),d)

def jacobian(g,v):
    # Exact derivative of a sextic from values at -3,...,3.
    # The centred seven-point derivative is exact through degree 6.
    out=[]
    for e in np.eye(8,dtype=int):
        col=one(np.zeros(90,int))
        for k,c in [(-3,-1),(-2,9),(-1,-45),(1,45),(2,-9),(3,1)]:
            z=add(v,one(k*e))
            eq=jets(g,[z],6)[0][-1]
            col=add(col,scale(eq,c,60))
        out.append(col)
    return join(out)

def check_real(x,n):
    a=x[0];c=np.zeros_like(a)
    for j in range(4):
        c+=unit_root(-j)[:,None]*a[j]
    assert np.array_equal(c,(-1)**(n+1)*a)

def calculate(n):
    g=Graph();v=velocity(g); U=[v]
    from local_symmetries import symmetries
    X=entries(g,v,one(np.zeros((90,10),int)))
    red=g.reduce(X[0])*pow(int(X[1]),-1,101)%101
    A=np.zeros((10,10),int);A[1:,1:]=red.reshape(9,9)
    fixed=0
    for eps,r,c in symmetries():
        Y=eps*A[np.ix_(r,c)]
        fixed+=np.array_equal((Y-Y[:1,:]-Y[:,:1]+Y[0,0])%101,A)
    assert fixed==1
    print('Only the identity fixes the velocity.',flush=True)
    D=jacobian(g,v);R=(Graph.reduce(D[0])*pow(int(D[1]),-1,101))%101
    row,col=independent_minor(R,101)
    print('transverse rank',len(col),'rows',row.tolist(),'columns',col,flush=True)
    assert len(col)==4
    inv=inverse_field_matrix((D[0][:,row,:][:,:,col],D[1]))
    for k in range(6,n+1):
        E,X=jets(g,U,k)
        if k>6:
            q=scale(times(inv,(E[-1][0][:,row],E[-1][1]),True),-1)
            u=np.zeros((4,8),dtype=object);u[:,col]=q[0]; U.append(pack(u,q[1]))
            E,X=jets(g,U,k)
        assert all(not r[0].any() for r in E),k
        for j,x in enumerate(X):check_real(x,j+1)
        print('order',k,'verified',flush=True)
    return g,v,U
if __name__=='__main__': calculate(int(sys.argv[1]) if len(sys.argv)>1 else 14)
