"""Exact certificate for the additional real components at H_5. Run: python real_branches.py

Requires Python 3, NumPy, SymPy, and the accompanying mixed_jets.py.
Coefficients belong to Q(s), with s=2 cos(pi/10) and s^4=5s^2-5.
"""
from fractions import Fraction as Rat
from itertools import combinations, product
from math import comb
import numpy as np
from sympy.polys.matrices import DomainMatrix
from sympy import Matrix


def q(n=0):
    return np.array([Rat(n), Rat(0), Rat(0), Rat(0)], dtype=object)


def times(x, y, operation=None):
    # Coefficient axis first. Ordinary products broadcast over the other axes.
    if operation is None:
        operation = lambda a, b: a*b
    parts = [0]*7
    for i in range(4):
        for j in range(4):
            parts[i+j] = parts[i+j]+operation(x[i], y[j])
    for k in (6,5,4):
        parts[k-2] = parts[k-2]+5*parts[k]
        parts[k-4] = parts[k-4]-5*parts[k]
    return np.stack(parts[:4])


def mat(A, x):
    return times(A, x, np.matmul)


def inverse_field(x):
    M=times(x[:,None],np.eye(4,dtype=object))
    return rational_inverse(M)[:,0]


def rational_inverse(a):
    domain_matrix=DomainMatrix.from_Matrix(Matrix(a.tolist())).to_field()
    assert str(domain_matrix.domain)=="QQ", domain_matrix.domain
    m=domain_matrix.inv().to_Matrix()
    return np.array([[Rat(int(x.p),int(x.q)) for x in row] for row in m.tolist()],dtype=object)


def inverse_matrix(A):
    # Restriction of scalars gives a rational matrix of order 4n.
    n=A.shape[1]
    blocks=times(A[:,:,:,None],np.eye(4,dtype=object)[:,None,None,:])
    full=blocks.transpose(1,0,2,3).reshape(4*n,4*n)
    result=rational_inverse(full)[:,::4].reshape(n,4,n).transpose(1,0,2)
    assert np.array_equal(mat(A,result), q(1)[:,None,None]*np.eye(n,dtype=object))
    return result


def norm(x):
    return any(v!=0 for v in x.flat)


s=q();s[1]=Rat(1)
phi=times(s,s)-q(2)
assert np.array_equal(times(phi,phi),phi+q(1))
# cos(2 pi/5)=(phi-1)/2, sin(2 pi/5)=s/2.
C=[q(1), (phi-q(1))/2, -phi/2, -phi/2,(phi-q(1))/2]
S=[q(),s/2,times(s,phi-q(1))/2,-times(s,phi-q(1))/2,-s/2]
def pack(entries):return np.array(entries,dtype=object).T

pairs=list(combinations(range(5),2))
a,b=np.array(pairs+[(i,j+5) for i,j in pairs]).T
fixed=[(0,j) for j in range(5)]+[(i,0) for i in range(1,5)]+[(0,5)]
ids=[(i,j) for i in range(5) for j in range(10) if (i,j) not in fixed]
slopes=[1,4];targets=[2,3]
ii,jj=np.indices((10,10))
h=(np.array(targets)[jj//5]-np.array(slopes)[ii//5])%5
exponent=(-(jj-ii)**2*np.array([0,4,2,3,1])[h])%5
sign=np.where(np.isin(h,[1,4]),1,-1)*np.where((ii//5==1)&(jj//5==1),-1,1)*np.where(ii//5==1,-1,1)
weight=(exponent[a]-exponent[b])%5
cos=pack(C)[:,weight]*(sign[a]*sign[b])
sin=pack(S)[:,weight]*(sign[a]*sign[b])
def phases(v):
    # v has shape (4,40) or (40,) for integer coordinates.
    x=np.zeros(v.shape[:-1]+(10,10),dtype=v.dtype)
    for k,(i,j) in enumerate(ids):
        x[...,i,j]=v[...,k];x[...,i+5,(j+5)%10]=-v[...,k]
    return x

delta=phases(np.eye(40,dtype=int))
delta=delta[:,a]-delta[:,b]
J=np.stack([np.stack([(-sin*d).sum(axis=-1),(cos*d).sum(axis=-1)],axis=-1).reshape(4,40) for d in delta],axis=-1)
# First 34 row coordinates and first 34 columns form an invertible minor.
pivot=list(range(34)); rows=list(range(34))
iv=inverse_matrix(J[:,rows,:][:,:,pivot])
assert all(int(c.denominator)%101 for c in iv.flat)
keep=[34,36]
vec=lambda *x:np.stack(x,axis=1)
A=vec(q(2),q(2),-phi,q(),phi+q(1),q())
B=vec(q(),phi,q(),q(1),phi+q(1),q())
C0=vec(q(),q(1),q(2),q(),q(-1),q(3))
def weighted(real,imag):
    return np.stack([(times(cos,real)-times(sin,imag)).sum(axis=-1),
                     (times(sin,real)+times(cos,imag)).sum(axis=-1)],axis=-1).reshape(4,40)

# Taylor coefficients for the line in the 6 real free phases.
def along(x):
    log=[];real=[];imag=[];out=[]
    for n in range(1,7):
        r=np.zeros_like(cos);j=np.zeros_like(cos)
        for k in range(1,n):
            r-=k*times(log[k-1],imag[n-k-1])
            j+=k*times(log[k-1],real[n-k-1])
        r=r/Rat(n);j=j/Rat(n)
        residual=weighted(r,j)
        e=np.zeros((4,40),dtype=object)
        if n==1:e[:,34:]=x
        rhs=-(residual+mat(J,e))
        e[:,pivot]=mat(iv,rhs[:,rows])
        corr=e@delta.reshape(40,-1)
        diff=corr.reshape(4,20,10)
        log.append(diff);real.append(r);imag.append(j+diff)
        value=residual+mat(J,e)
        assert not norm(value[:,rows])
        out.append(value[:,keep])
    return out


def constraints():
    cols=[]
    for k in [35,37,38,39]:
        i,j=int(a[k//2]),int(b[k//2])
        sig=1 if (i//5)==(j//5) else -1
        col=[]
        for l in range(4):
            def entry(x,y,imag):
                power=(exponent[y,l]-exponent[x,l])%5
                return sign[x,l]*sign[y,l]*(-S[power] if imag else C[power])
            col.append(2*(entry(i,j,k%2)+sig*(-1)**(k%2)*entry((i+5)%10,(j+5)%10,k%2)))
        cols.append(col)
    gamma=np.array(cols,dtype=object).transpose(2,1,0)
    inverse_matrix(gamma)
    print('Four column constraints verified',flush=True)


def interpolate(offset=C0):
    # R_d(t(x A+y B+C)) has total degree at most d in x,y.
    # Newton interpolation on the integer simplex of order 6.
    indices=[(i,n-i) for n in range(7) for i in range(n+1)]
    coefficients={k:np.zeros((4,2),dtype=object) for k in indices}
    differences={}
    falling=[[Rat(1)]]
    for n in range(1,7):
        falling.append(np.convolve(falling[-1],[1-n,1])/Rat(n))
    for i,j in indices:
        values=along(i*A+j*B+offset)
        assert all(not norm(v) for v in values[:-1])
        value=values[-1].copy()
        for (k,l),diff in differences.items():
            if k<=i and l<=j:
                value-=int(comb(i,k)*comb(j,l))*diff
        differences[i,j]=value
        for k,l in product(range(i+1),range(j+1)):
            coefficients[k,l]+=falling[i][k]*falling[j][l]*value
    assert all(not norm(v) for (i,j),v in coefficients.items() if i+j not in [2,3])
    return coefficients


def verify_zero(polys):
    # On y=-x the two equations become x^2*(u+vx).
    u,v=[sum(((-1)**j*polys[i,j] for i,j in polys if i+j==d),start=np.zeros((4,2),dtype=object)) for d in (2,3)]
    x=-times(u[:,0],inverse_field(v[:,0]))
    assert norm(x) and not norm(u+times(x[:,None],v))
    for side in range(2):
        assert np.array_equal(u[:,side], q(-1284)+1812*times(s,s)/5)
        assert np.array_equal(v[:,side], q(-1496)/5+2564*times(s,s)/25)
    powers=[q(1)]
    for _ in range(3):powers.append(times(powers[-1],x))
    jac=np.zeros((4,2,2),dtype=object)
    for (i,j),f in polys.items():
        if not norm(f):continue
        value=times(f,powers[i+j-1][:,None])
        jac[:,:,0]+=i*(-1)**j*value
        jac[:,:,1]+=j*(-1)**(j-1)*value if j else 0
    determinant=times(jac[:,0,0],jac[:,1,1])-times(jac[:,0,1],jac[:,1,0])
    assert norm(determinant)
    modulo=sum(int(z.numerator)*pow(int(z.denominator), -1, 101)*9**k
               for k,z in enumerate(determinant))%101
    assert modulo == 6
    print('x, constant first:',x.tolist(),flush=True)
    print('Jacobian determinant:',determinant.tolist(),flush=True)
    assert np.array_equal(x,(q(-690810)+181695*times(s,s))/88409)
    assert np.array_equal(determinant,(q(1552400939153962800)-429073771721360400*times(s,s))/7816151281)
    return x


def verify_symmetries(x):
    t=times(x[:,None],A-B)+C0
    vector=np.zeros((4,40),dtype=object);vector[:,34:]=t
    vector[:,:34]=-mat(iv,mat(J[:,:,:],vector)[:,rows])
    phase=phases(vector)
    def dephase(X):
        return X-X[:,0:1,:]-X[:,:,0:1]+X[:,0:1,0:1]
    for u,v in product(range(5),repeat=2):
        for e in [1,-1]:
            if (u,v,e)==(0,0,1):continue
            def perm(labels):
                return [5*i+(e*j+v-2*h*u)%5 for i,h in enumerate(labels) for j in range(5)]
            moved=phase[:,perm(slopes)][:,:,perm(targets)]
            assert norm(dephase(moved-phase))
    verify_full_rank(phase)
    def perm(labels):
        return [5*labels.index((-pow(h,-1,5))%5)+(j*pow(h,-1,5))%5 for h in labels for j in range(5)]
    r,c=perm(slopes),perm(targets)
    # For entries +/- w^e, check directly that the permuted matrix differs
    # by row and column scalars. The permutation conjugates J to JR on phases.
    ratio_sign=sign[np.ix_(r,c)]*sign
    ratio_exp=(exponent[np.ix_(r,c)]-exponent)%5
    assert not np.any(dephase(ratio_exp[None])%5)
    assert np.array_equal(ratio_sign*ratio_sign[0,0],ratio_sign[:,:1]*ratio_sign[:1,:])
    flip=lambda i:(i+5)%10
    flip_reverse=lambda i:5*(1-i//5)+(-i)%5
    for permuted in [r,c]:
        assert all(permuted[flip(i)]==flip_reverse(permuted[i]) for i in range(10))
    print('All 49 nonidentity actions and the symmetry interchanging J and JR verified',flush=True)


def verify_full_rank(point):
    """Differentiate a directional Taylor coefficient in the full dephased graph."""
    from mixed_jets import hadamard, independent_minor, inverse
    pairs = [(i,j) for i in range(10) for j in range(10) if i != j]
    a,b=np.array(pairs).T
    h=hadamard(5,101,95)
    w=h[a]*np.array([[pow(int(v),-1,101) for v in row] for row in h])[b]%101
    def diff(vector):
        phase=np.zeros((10,10),dtype=np.int64)
        phase[1:,1:]=vector.reshape(9,9)
        return (phase[a]-phase[b])%101
    def equations(array):return (w*array).sum(axis=1)%101
    jac=np.column_stack([equations(diff(e)) for e in np.eye(81,dtype=np.int64)])
    chosen,piv=independent_minor(jac,101)
    free=np.setdiff1d(np.arange(81),piv)
    assert len(piv)==73
    iv=inverse(jac[np.ix_(chosen,piv)],101)
    def jets(direction):
        logs=[];expansion=[];res=[]
        for n in range(1,7):
            known=np.zeros_like(w)
            for k in range(1,n):
                known+=k*logs[k-1]*expansion[n-k-1]
            known=known*pow(n,-1,101)%101
            e=np.zeros(81,dtype=np.int64)
            if n==1:e[free]=direction
            e[piv]=iv@((-equations(known)-jac@e)[chosen]%101)%101
            logs.append(diff(e))
            expansion.append((known+logs[-1])%101)
            res.append(equations(expansion[-1]))
        return np.array(res)
    def reduce(v):
        return sum(int(z.numerator)*pow(int(z.denominator),-1,101)*9**i for i,z in enumerate(v))%101
    def dephased_free(point):
        points=point-point[:,0:1,:]-point[:,:,0:1]+point[:,0:1,0:1]
        return np.array([reduce(z) for z in points[:,1:,1:].reshape(4,81).T[free]])*91%101
    v=dephased_free(point)
    assert v.tolist()==[98,69,4,75,65,37,66,10]
    # R_d is homogeneous. Test the whole degree-5 simplex after setting
    # the first variable to 1, a unisolvent set for every d <= 5.
    from mixed_jets import monomials
    for powers in monomials(5,8):
        test=np.array([1,*powers[1:]],dtype=np.int64)
        assert not jets(test)[:5].any()
    weights=inverse(np.array([[h**k%101 for k in range(7)] for h in range(7)]),101)[1]
    derivatives=np.array([sum(weights[h]*jets((v+h*e)%101)[5] for h in range(7))%101
                          for e in np.eye(8,dtype=np.int64)])
    M=derivatives.T.copy()
    rr,cc=independent_minor(M,101)
    assert len(cc)==4
    print('Leading derivative has rank 4 over F_101 in degree 5.')
    print('Residue rows, free columns, and minor:',rr.tolist(),cc,M[np.ix_(rr,cc)].tolist())


if __name__=='__main__':
    constraints()
    polynomials=interpolate()
    point=verify_zero(polynomials)
    verify_symmetries(point)
