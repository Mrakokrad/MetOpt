import ast
import time
import math
import numpy as np
import sympy as sp

x=sp.Symbol('x',real=True)
FUNCTIONS={'sin':sp.sin,'cos':sp.cos,'exp':sp.exp,'log':sp.log,'sqrt':sp.sqrt,'abs':sp.Abs,'Abs':sp.Abs,'tan':sp.tan}

def parse_function(text):
    text = text.split('=', 1)[-1].strip().replace('^', '**')
    def visit(node):
        if isinstance(node,ast.Constant) and type(node.value) in (int,float):return sp.sympify(node.value)
        if isinstance(node,ast.Name) and node.id in ('x','pi','e'):return {'x':x,'pi':sp.pi,'e':sp.E}[node.id]
        if isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
            a=visit(node.operand);return a if isinstance(node.op,ast.UAdd) else -a
        if isinstance(node,ast.BinOp) and isinstance(node.op,(ast.Add,ast.Sub,ast.Mult,ast.Div,ast.Pow)):
            a,b=visit(node.left),visit(node.right)
            if isinstance(node.op,ast.Add):return a+b
            if isinstance(node.op,ast.Sub):return a-b
            if isinstance(node.op,ast.Mult):return a*b
            if isinstance(node.op,ast.Div):return a/b
            if b.free_symbols or abs(float(b))>100:raise ValueError('Степень должна быть числовой от -100 до 100')
            return a**b
        if isinstance(node,ast.Call) and isinstance(node.func,ast.Name) and node.func.id in FUNCTIONS and len(node.args)==1 and not node.keywords:return FUNCTIONS[node.func.id](visit(node.args[0]))
        raise ValueError('Недопустимое выражение')
    if len(text)>1000:raise ValueError('Слишком длинная формула')
    return visit(ast.parse(text,mode='eval').body)

def interval(expr,a,b):
    if expr==x:return a,b
    if not expr.free_symbols:
        val=float(expr)
        if not math.isfinite(val):raise ValueError('Неопределённое значение')
        return val,val
    if expr.is_Add:
        parts=[interval(t,a,b) for t in expr.args]
        return sum(t[0] for t in parts),sum(t[1] for t in parts)
    if expr.is_Mul:
        lo=hi=1.0
        for term in expr.args:
            u,v=interval(term,a,b);q=[lo*u,lo*v,hi*u,hi*v];lo,hi=min(q),max(q)
        return lo,hi
    if expr.is_Pow:
        lo,hi=interval(expr.base,a,b);p=expr.exp
        if p.is_Integer:
            n=int(p)
            if n<0:
                u,v=interval(expr.base**(-n),a,b)
                if u<=0<=v:raise ValueError('Деление на ноль в оценке')
                return min(1/u,1/v),max(1/u,1/v)
            q=[lo**n,hi**n]+([0] if lo<=0<=hi and n%2==0 else [])
            return min(q),max(q)
        if lo<=0:raise ValueError('Для дробной степени нужна положительная нижняя граница')
        q=[lo**float(p),hi**float(p)];return min(q),max(q)
    if expr.func in (sp.sin,sp.cos,sp.sign):return -1.0,1.0
    if expr.func==sp.Abs:
        lo,hi=interval(expr.args[0],a,b)
        return (0.0 if lo<=0<=hi else min(abs(lo),abs(hi))),max(abs(lo),abs(hi))
    if expr.func in (sp.exp,sp.log):
        lo,hi=interval(expr.args[0],a,b)
        fun=math.exp if expr.func==sp.exp else math.log
        return fun(lo),fun(hi)
    raise ValueError('Автоматическая оценка L недоступна; задайте обоснованную L вручную')

def lipschitz_bound(expr,a,b):
    interval(expr,a,b)
    lo,hi=interval(sp.diff(expr,x),a,b)
    return max(abs(lo),abs(hi))*(1+1e-12)+1e-12

def piyavsky(formula,a,b,eps=0.01,L=None,max_nfe=20000,mode='min'):
    if not (np.isfinite(a) and np.isfinite(b) and a<b and np.isfinite(eps) and eps>0):raise ValueError('Нужны a < b и eps > 0')
    if mode not in ('min','max'):raise ValueError('Режим min или max')
    if not isinstance(max_nfe,int) or max_nfe<2:raise ValueError('Бюджет должен быть целым и не меньше двух')
    expr=parse_function(formula) if isinstance(formula,str) else formula
    bound=lipschitz_bound(expr,a,b) if L is None else float(L)
    if not (np.isfinite(bound) and bound>0):raise ValueError('L должна быть положительной и конечной')
    raw=sp.lambdify(x,expr,'numpy');sign=1 if mode=='min' else -1
    def f(t):
        val=float(raw(t))*sign
        if not np.isfinite(val):raise ValueError('Функция не определена в пробной точке')
        return val
    start=time.perf_counter();xs=[float(a),float(b)];ys=[f(a),f(b)];history=[];status='budget'
    while True:
        xx=np.array(xs);yy=np.array(ys);delta=np.diff(xx)
        if np.any(np.abs(np.diff(yy))>bound*delta+1e-9):raise ValueError('Заданная L нарушает условие Липшица на пробах')
        lower=(yy[:-1]+yy[1:]-bound*delta)/2
        j=int(np.argmin(lower));upper=min(ys);lb=min(float(lower[j]),upper);gap=upper-lb
        history.append((len(xs),upper,lb,gap))
        if gap<=eps:status='epsilon';break
        if len(xs)>=max_nfe:break
        candidate=(xx[j]+xx[j+1])/2+(yy[j]-yy[j+1])/(2*bound)
        if not xx[j]<candidate<xx[j+1]:status='precision';break
        ys.insert(j+1,f(float(candidate)));xs.insert(j+1,float(candidate))
    k=int(np.argmin(ys))
    return dict(x=xs[k],f=sign*ys[k],L=bound,lower=lb,upper=upper,gap=gap,nfe=len(xs),iterations=len(xs)-2,seconds=time.perf_counter()-start,status=status,xs=xs,ys=(sign*np.array(ys)).tolist(),history=history,mode=mode,formula=str(expr))

def plot_result(result, path=None):
    import matplotlib.pyplot as plt
    xx = np.linspace(result['xs'][0], result['xs'][-1], 2500)
    f = sp.lambdify(x, parse_function(result['formula']), 'numpy')
    yy = np.broadcast_to(f(xx), xx.shape)
    sign = 1 if result['mode'] == 'min' else -1
    envelope = np.max(sign*np.array(result['ys'])[:, None] - result['L']*np.abs(xx[None, :] - np.array(result['xs'])[:, None]), axis=0)*sign
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(xx, yy, color='black', lw=1.3, label='Исходная функция')
    ax.plot(xx, envelope, color='green', lw=0.9, label='Итоговая ломаная')
    ax.scatter(result['xs'], result['ys'], s=10, color='#287ac0', zorder=3, label='Вычисленные точки')
    ax.scatter([result['x']], [result['f']], s=145, color='red', marker='*', zorder=4, label='Найденный минимум')
    ax.set(xlabel='x', ylabel='W(x)', xlim=(xx[0], xx[-1]))
    ax.grid(alpha=0.25)
    ax.legend(fontsize=9)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=180)
    return fig


if __name__ == '__main__':
    formula = input('Функция f(x): ')
    a = float(input('Левая граница: '))
    b = float(input('Правая граница: '))
    eps = float(input('Точность: '))
    result = piyavsky(formula, a, b, eps)
    for key in ('x', 'f', 'L', 'gap', 'nfe', 'iterations', 'seconds', 'status'):
        print(key, '=', result[key])
    plot_result(result)
    import matplotlib.pyplot as plt
    plt.show()
