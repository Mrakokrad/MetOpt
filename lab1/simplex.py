from fractions import Fraction as F

def simplex(c,A,b,senses,maximize=True):
    n=len(c)
    rows=[[F(v) for v in row] for row in A]
    rhs=[F(v) for v in b]
    senses=list(senses)
    if len(rows)!=len(rhs) or len(senses)!=len(rhs) or any(len(r)!=n for r in rows):
        raise ValueError('Неверные размеры')
    for i in range(len(rows)):
        if rhs[i]<0:
            rows[i]=[-v for v in rows[i]];rhs[i]=-rhs[i]
            senses[i]={'<=':'>=','>=':'<=','=':'='}[senses[i]]
    names=[f'x{i+1}' for i in range(n)]
    for i,s in enumerate(senses):
        if s not in ('<=','>=','='):
            raise ValueError('Неизвестный знак')
        if s!='=':
            for k,r in enumerate(rows):r.append(F((1 if s=='<=' else -1) if k==i else 0))
            names.append(f'x{len(names)+1}')
    n_struct=len(names)
    basis = []
    for i in range(len(rows)):
        ready = next((j for j in range(n_struct) if all(rows[k][j] == F(k == i) for k in range(len(rows)))), None)
        if ready is not None:
            basis.append(ready)
        else:
            for k, row in enumerate(rows):
                row.append(F(k == i))
            basis.append(len(names))
            names.append(f'x{len(names)+1}')
    canonical = [row.copy() for row in rows]
    tables=[]
    def save(cost,phase,enter=None,leave=None):
        reduced=[cost[j]-sum(cost[basis[i]]*rows[i][j] for i in range(len(rows))) for j in range(len(cost))]
        value=sum(cost[basis[i]]*rhs[i] for i in range(len(rows)))
        tables.append(dict(phase=phase,names=names.copy(),basis=basis.copy(),A=[r.copy() for r in rows],b=rhs.copy(),reduced=reduced,value=value,enter=enter,leave=leave))
        return reduced,value
    def pivot(i,j):
        v=rows[i][j];rows[i]=[x/v for x in rows[i]];rhs[i]/=v
        for k in range(len(rows)):
            if k!=i:
                t=rows[k][j];rows[k]=[a-t*v for a,v in zip(rows[k],rows[i])];rhs[k]-=t*rhs[i]
        basis[i]=j
    def run(cost,phase):
        for _ in range(10000):
            reduced,value=save(cost,phase)
            enter=max((j for j,v in enumerate(reduced) if v>0), key=lambda j: reduced[j], default=None)
            if enter is None:return value
            possible=[(rhs[i]/rows[i][enter],basis[i],i) for i in range(len(rows)) if rows[i][enter]>0]
            if not possible:raise ValueError('Целевая функция не ограничена')
            leave=min(possible)[2];tables[-1].update(enter=enter,leave=leave)
            pivot(leave,enter)
        raise RuntimeError('Лимит симплекс-итераций')
    cost1=[F(0)]*n_struct+[F(-1)]*(len(names)-n_struct)
    if run(cost1,'I')!=0:raise ValueError('Несовместная система ограничений')
    for i in reversed(range(len(rows))):
        if basis[i]>=n_struct:
            j=next((j for j in range(n_struct) if rows[i][j]!=0),None)
            if j is None:del rows[i],rhs[i],basis[i]
            else:pivot(i,j)
    rows=[r[:n_struct] for r in rows];names=names[:n_struct]
    cost2=[F(v)*(1 if maximize else -1) for v in c]+[F(0)]*(n_struct-n)
    run(cost2,'II')
    point=[F(0)]*n_struct
    for i,j in enumerate(basis):point[j]=rhs[i]
    return dict(x=point[:n],value=sum(F(a)*x for a,x in zip(c,point)),tables=tables,canonical=canonical)



if __name__ == '__main__':
    result = simplex([1, 2, 4, 1], [[1, 1, 1, 0], [0, 1, 2, 1], [1, 0, 0, 1]], [10, 6, 2], ['<=', '=', '>='], maximize=False)
    for number, t in enumerate(result['tables'], 1):
        print('Таблица', number, 'фаза', t['phase'])
        print('Базис', *t['names'], 'b')
        for i, row in enumerate(t['A']):
            print(t['names'][t['basis'][i]], *map(str, row), t['b'][i])
        print('Оценки', *[str(-v) for v in t['reduced']], 'W =', -t['value'])
    print('x* =', tuple(map(str, result['x'])))
    print('Wmin =', result['value'])
