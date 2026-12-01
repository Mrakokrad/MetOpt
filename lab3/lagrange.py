import sympy as sp

x, y, lam = sp.symbols("x y lambda", real=True)
f = x**2 + y**2
g = x + y - 6
L = f + lam*g
variables = (x, y, lam)
equations = [sp.diff(L, variable) for variable in variables]
solutions = sp.solve(equations, variables, dict=True)

print("Целевая функция:", f)
print("Ограничение:", g, "= 0")
print("Функция Лагранжа:", L)
print("Система:")
for variable, equation in zip(variables, equations):
    print(f"dL/d{variable} = {equation} = 0")
print("Количество найденных корней:", len(solutions))
for number, solution in enumerate(solutions, 1):
    point = {x: solution[x], y: solution[y]}
    print("Корень", number)
    print("x =", solution[x])
    print("y =", solution[y])
    print("lambda =", solution[lam])
    print("Невязка:", sp.simplify(g.subs(point)))
    print("Значение функции:", sp.simplify(f.subs(point)))
