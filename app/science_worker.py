"""Operaciones reales de SymPy; las entradas nunca pasan a eval ni sympify."""
import ast
import json
import re
import sys

import sympy as s

from .science import request_for, unconfirmed

SYMBOLS = {name: s.Symbol(name, real=True) for name in "xyzt"}
FUNCTIONS = {"sin": s.sin, "sen": s.sin, "cos": s.cos, "tan": s.tan, "exp": s.exp,
             "log": s.log, "ln": s.log, "sqrt": s.sqrt, "abs": s.Abs}
LATEX = s.latex


class Unsupported(Exception):
    """La notación no pertenece al lenguaje del comprobador."""


class Inconclusive(Exception):
    """El cálculo supera los límites o sale del dominio real admitido."""


class Expression:
    def __init__(self, source):
        self.guards = []
        self.names = set()
        self.arithmetic = []
        source = re.sub(r"(?<=\d)(?=[xyzt(])|(?<=\))(?=[xyzt(])", "*", source.strip().replace("^", "**"))
        try:
            tree = ast.parse(source, mode="eval")
        except (SyntaxError, ValueError) as exc:
            raise Unsupported from exc
        if len(list(ast.walk(tree))) > 45:
            raise Inconclusive("La expresión excede el tamaño permitido para este comprobador.")
        self.value = self.build(tree.body, source)
        if self.value.has(s.zoo, s.oo, -s.oo, s.nan) or self.value.is_real is False:
            raise Inconclusive("La expresión no tiene un valor real finito en esos datos.")

    def guard(self, value, relation):
        conditions = {"nz": (s.Ne, r"\ne 0"), "pos": (s.Gt, ">0"), "nonneg": (s.Ge, r"\ge 0")}
        judge, tex = conditions[relation]
        result = judge(value, 0)
        if result == s.false:
            raise Inconclusive("Los datos están fuera del dominio real de la expresión.")
        if result != s.true:
            self.guards.append(LATEX(value) + tex)

    def build(self, node, source):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            token = ast.get_source_segment(source, node)
            if not re.fullmatch(r"\d{1,12}(?:\.\d{1,10})?", token):
                raise Unsupported
            return s.Rational(token)
        if isinstance(node, ast.Name):
            if node.id == "pi":
                return s.pi
            if node.id not in SYMBOLS:
                raise Unsupported
            self.names.add(SYMBOLS[node.id])
            return SYMBOLS[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            value = self.build(node.operand, source)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in FUNCTIONS and len(node.args) == 1 and not node.keywords:
            arg = self.build(node.args[0], source)
            func = FUNCTIONS[node.func.id]
            if func == s.sqrt:
                self.guard(arg, "nonneg")
            elif func == s.log:
                self.guard(arg, "pos")
            elif func == s.tan:
                self.guard(s.cos(arg), "nz")
            return func(arg)
        if not isinstance(node, ast.BinOp) or not isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
            raise Unsupported
        if isinstance(node.op, ast.Pow):
            # Un exponente anidado o calculado puede crecer aun en expresiones cortas.
            exp = node.right
            if isinstance(exp, ast.UnaryOp) and isinstance(exp.op, ast.USub):
                exp = exp.operand
            if not isinstance(exp, ast.Constant) or type(exp.value) is not int or abs(exp.value) > 12 or any(isinstance(n, ast.Pow) for n in ast.walk(node.left)):
                raise Inconclusive("Este comprobador admite potencias enteras simples entre menos doce y doce.")
        left = self.build(node.left, source)
        right = self.build(node.right, source)
        if isinstance(node.op, ast.Pow):
            if right <= 0:
                self.guard(left, "nz")
            result, operation = left**right, s.Pow(left, right, evaluate=False)
        elif isinstance(node.op, ast.Div):
            self.guard(right, "nz")
            result, operation = left/right, s.Mul(left, s.Pow(right,-1,evaluate=False), evaluate=False)
        elif isinstance(node.op, ast.Mult):
            result, operation = left*right, s.Mul(left, right, evaluate=False)
        else:
            term = right if isinstance(node.op, ast.Add) else -right
            result, operation = left+term, s.Add(left, term, evaluate=False)
        if not (left.free_symbols or right.free_symbols):
            self.arithmetic.append(fr"\({LATEX(operation)}={LATEX(result)}\).")
        return result


def row(role, text, brief=None):
    return {"role": role, "text": text, **({"brief": brief} if brief else {})}


def checked(data, steps, result, evidence, result_brief=None):
    return {"status": "verified", "steps": [
        row("datos", data), *steps, row("resultado", result, result_brief), row("comprobacion", evidence)]}


def tan_integral(x):
    name = LATEX(x)
    cos = s.cos(x)
    # En cada componente cos tiene signo fijo. Las dos expresiones reales tienen
    # la misma derivada, incluso donde log(cos(x)) solo no sería real.
    derivatives = [s.trigsimp(s.diff(-s.log(sign*cos), x)-s.tan(x)) for sign in (1, -1)]
    if derivatives != [0, 0]:
        raise Inconclusive("No se confirmó la derivada en las dos ramas.")
    return checked(
        fr"Trabajamos en cada intervalo real donde \(\cos {name}\ne 0\). Los ángulos están en radianes.",
        [row("paso", fr"Escribí \(\tan {name}=\sin {name}/\cos {name}\). La derivada del denominador es el opuesto del numerador."),
         row("paso", fr"Al sustituir \(u=\cos {name}\), se obtiene \(du=-\sin {name}\,d{name}\) y queda \(-\int du/u\).")],
        fr"\(-\ln\left|\cos {name}\right|+C\), con una constante independiente en cada intervalo.",
        fr"SymPy derivó las dos ramas de \(-\ln|\cos {name}|\). En ambas, la diferencia con \(\tan {name}\) se simplificó a cero.",
        "El resultado es menos el logaritmo natural del valor absoluto del coseno, más una constante por intervalo.")


def sqrt_tan_integral(x):
    name = LATEX(x)
    u = s.Symbol("u", positive=True)
    r = s.sqrt(2)
    minus, plus = u*u-r*u+1, u*u+r*u+1
    transformed = 2*u*u/(1+u**4)
    primitive = s.log(minus/plus)/(2*r) + (s.atan(r*u-1)+s.atan(r*u+1))/r
    jacobian = s.diff(s.tan(x), x).subs(s.tan(x), u**2)/(2*u)
    if s.simplify(s.diff(primitive,u)-transformed) != 0 or s.cancel(transformed*jacobian-u) != 0:
        raise Inconclusive("No se confirmó la primitiva después de la sustitución.")
    return checked(
        fr"Tomamos la raíz principal en intervalos reales con \(\cos {name}\ne0\) y \(\tan {name}\ge 0\).",
        [row("paso", fr"Elegí \(u=\sqrt{{\tan {name}}}\). Al derivar \(u^2=\tan {name}\) resulta \(2u\,du=(1+u^4)\,d{name}\)."),
         row("paso", r"El factor del diferencial transforma la integral en \(\int\frac{2u^2}{1+u^4}\,du\).",
             "El integrando transformado es dos u al cuadrado dividido por la suma de uno y u a la cuarta."),
         row("paso", r"Definí \(D_{\pm}=u^2\pm\sqrt{2}u+1\). Ambos son positivos y su producto es \(1+u^4\). Por fracciones parciales el integrando es \((u/D_{-}-u/D_{+})/\sqrt{2}\)."),
         row("paso", r"Separá la derivada de cada denominador y completá cuadrados. Obtenés \(G(u)=\frac{1}{2\sqrt{2}}\ln\frac{D_{-}}{D_{+}}+\frac{\arctan(\sqrt{2}u-1)+\arctan(\sqrt{2}u+1)}{\sqrt{2}}\).",
             "La primitiva racional combina un logaritmo del cociente de los dos factores con dos arcotangentes. Podés reproducir el paso en detalle.")],
        fr"\(F({name})=G(\sqrt{{\tan {name}}})+C\) dentro de cada intervalo del dominio.",
        r"SymPy verificó \(G'(u)=2u^2/(1+u^4)\) y que al multiplicar por \(du/dx\) se recupera la raíz en el interior del intervalo. El extremo con raíz cero se alcanza por continuidad.".replace("du/dx","du/d"+name),
        "Volvé a sustituir u por la raíz cuadrada de la tangente y sumá la constante del intervalo.")


# Unidades multiplicativas. Los exponentes corresponden a longitud, masa y tiempo.
UNITS = {
    "m": (1,(1,0,0)), "cm": (s.Rational(1,100),(1,0,0)), "mm": (s.Rational(1,1000),(1,0,0)),
    "km": (1000,(1,0,0)), "kg": (1,(0,1,0)), "g": (s.Rational(1,1000),(0,1,0)),
    "s": (1,(0,0,1)), "min": (60,(0,0,1)), "h": (3600,(0,0,1)),
    "N": (1,(1,1,-2)), "J": (1,(2,1,-2)), "W": (1,(2,1,-3)), "Pa": (1,(-1,1,-2)),
    "Hz": (1,(0,0,-1)), "L": (s.Rational(1,1000),(3,0,0)),
}


def unit_data(source):
    scale, dimensions = s.S.One, [0,0,0]
    parts = re.split(r"([*/·])", source)
    sign = 1
    for index, token in enumerate(parts):
        if index % 2:
            sign = -1 if token == "/" else 1
            continue
        match = re.fullmatch(r"([A-Za-z]+)(?:\^([0-6]))?",token)
        if not match or match[1] not in UNITS:
            raise Unsupported
        factor, powers = UNITS[match[1]]
        power = sign * int(match[2] or 1)
        scale *= s.Integer(factor)**power if isinstance(factor,int) else factor**power
        dimensions = [a + power*b for a,b in zip(dimensions,powers)]
    return scale, dimensions


def convert(number, before, after):
    original = s.Rational(number.replace(",","."))
    initial, initial_dimension = unit_data(before)
    final, final_dimension = unit_data(after)
    if initial_dimension != final_dimension:
        return unconfirmed("Las dimensiones de origen y destino difieren. Una conversión multiplicativa entre estas unidades sería incorrecta.")
    value = original*initial/final
    if value*final != original*initial:
        raise Inconclusive("La reconversión no recuperó el valor inicial.")
    return checked(fr"Valor inicial \({LATEX(original)}\,\mathrm{{{before}}}\). Buscamos su equivalente en \(\mathrm{{{after}}}\).",
                   [row("paso", fr"En la base metro–kilogramo–segundo, el factor de la unidad de origen es \({LATEX(initial)}\) y el de destino \({LATEX(final)}\). Multiplicá por su cociente.")],
                   fr"\({LATEX(value)}\,\mathrm{{{after}}}\).",
                   "Las dimensiones coinciden y la conversión inversa con factores racionales exactos recuperó el valor inicial.")


def compute(command):
    kind, *args = command
    if kind == "units":
        return convert(*args)
    parsed = Expression(args[0])
    expr = parsed.value
    if kind in {"number", "short_number"}:
        if parsed.names:
            raise Unsupported
        approx = expr.evalf(18)
        if approx.is_finite is not True or approx.is_real is not True:
            raise Inconclusive("No se obtuvo un número real finito.")
        if kind == "short_number":
            return {"status": "verified", "steps": [row("resultado", fr"\({LATEX(expr)}\)")]}
        operations = [row("paso", operation) for operation in parsed.arithmetic]
        return checked("Evaluamos la expresión en los reales, operando primero dentro de los paréntesis y redondeando al final.",
                       operations or [row("paso", fr"Se evalúa la función en \(\mathbb{{R}}\) para obtener \({LATEX(expr)}\).")],
                       fr"Valor exacto \({LATEX(expr)}\). Aproximación \({LATEX(approx)}\).",
                       "SymPy evaluó la expresión y calculó su aproximación a 18 cifras de precisión; el redondeo solo describe este valor.")
    variable = args[1]
    if not variable and len(parsed.names) > 1:
        raise Inconclusive("Indicá respecto de qué variable querés operar.")
    x = SYMBOLS[variable] if variable else next(iter(parsed.names), SYMBOLS["x"])
    restrictions = list(dict.fromkeys(parsed.guards))
    data = fr"Variable real \({x}\), expresión \({LATEX(expr)}\)."
    if parsed.names - {x}:
        data += " Las demás variables se mantienen constantes."
    if restrictions:
        data += " Requerimos " + " y ".join(r"\("+condition+r"\)" for condition in restrictions) + "."
    if kind == "integral":
        if expr in (s.tan(x), s.sqrt(s.tan(x))):
            card = tan_integral(x) if expr == s.tan(x) else sqrt_tan_integral(x)
            native = {LATEX(s.cos(x))+r"\ne 0", LATEX(s.tan(x))+r"\ge 0"}
            extra = [guard for guard in restrictions if guard not in native]
            if extra:
                card["steps"][0]["text"] += " En la expresión de partida también exigimos " + " y ".join(r"\("+g+r"\)" for g in extra) + "."
            return card
        result = s.integrate(expr, x)
        if result.has(s.Integral, s.Piecewise) or s.simplify(s.diff(result,x)-expr) != 0:
            raise Inconclusive("SymPy no confirmó una primitiva diferenciable con estas hipótesis.")
        positive_logs = [r"\("+LATEX(term.args[0])+r">0\)" for term in result.atoms(s.log) if term.args[0].is_positive is not True]
        if positive_logs:
            data += " Para esta rama logarítmica real, además exigimos " + " y ".join(sorted(positive_logs)) + "."
        return checked(data, [row("paso", fr"Buscamos una función cuya derivada respecto de \({x}\) sea el integrando. SymPy obtuvo la candidata \({LATEX(result)}\).")],
                       fr"\({LATEX(result)}+C\) en cada intervalo real donde la primitiva es diferenciable.",
                       fr"Se derivó la candidata respecto de \({x}\) y SymPy simplificó la diferencia con el integrando a cero.")
    if kind == "derivative":
        h = s.Dummy("h",real=True)
        quotient = (expr.subs(x,x+h)-expr)/h
        result = s.diff(expr,x)
        sides = [s.limit(quotient,h,0,dir=direction) for direction in ("-", "+")]
        if result.has(s.Piecewise,s.DiracDelta,s.sign) or any(s.simplify(v-result) != 0 for v in sides):
            raise Inconclusive("Los límites del cociente incremental no confirmaron la derivada con estas hipótesis.")
        return checked(data, [row("paso", fr"Variamos solo \({x}\) y formamos el cociente de incrementos \(\frac{{f({x}+h)-f({x})}}{{h}}\). En los puntos interiores diferenciables tomamos \(h\) tendiendo a cero.")],
                       fr"\(\frac{{\partial f}}{{\partial {x}}}={LATEX(result)}\).",
                       "SymPy calculó la derivada y obtuvo el mismo resultado al simplificar los límites laterales del cociente incremental.")
    point = {"pi":s.pi,"+pi":s.pi,"-pi":-s.pi,"inf":s.oo,"+inf":s.oo,"-inf":-s.oo}.get(args[2])
    if point is None:
        point = s.Rational(args[2])
    if expr.free_symbols - {x} or any(token in guard for guard in parsed.guards for token in (r"\ge",">0")):
        raise Inconclusive("Se necesitan hipótesis adicionales sobre los parámetros o los lados del dominio real.")
    if abs(point) == s.oo:
        evaluated = s.limit(expr,x,point)
        if evaluated.has(s.Limit,s.AccumBounds,s.zoo,s.nan):
            raise Inconclusive("No se confirmó un límite determinado.")
        return checked(data,[row("paso",fr"Estudiamos el comportamiento al alejarnos hacia \({LATEX(point)}\).")],
                       fr"\(\lim_{{{x}\to {LATEX(point)}}} {LATEX(expr)}={LATEX(evaluated)}\).",
                       "SymPy calculó el límite simbólico en la dirección solicitada.")
    left, right = [s.limit(expr,x,point,dir=direction) for direction in ("-","+")]
    if any(side.has(s.Limit,s.AccumBounds,s.nan,s.zoo) for side in (left,right)):
        raise Inconclusive("No se obtuvieron dos límites laterales determinados.")
    result = fr"El límite es \({LATEX(left)}\)." if left == right else "El límite bilateral no existe."
    return checked(data,[row("paso",fr"Al acercarse a \({LATEX(point)}\) por la izquierda se obtiene \({LATEX(left)}\) y por la derecha \({LATEX(right)}\).")],
                   result,"SymPy calculó ambos límites laterales. Un límite bilateral requiere que coincidan.")


def solve(question):
    request = request_for(question)
    if request is None:
        return None
    try:
        return compute(request)
    except Unsupported:
        return None
    except Inconclusive as exc:
        return unconfirmed(str(exc))
    except (ValueError, TypeError, ArithmeticError, NotImplementedError, RecursionError):
        return unconfirmed("El motor simbólico no pudo establecer el resultado con los datos y dominios indicados.")


if __name__ == "__main__":
    print(json.dumps(solve(sys.stdin.buffer.read(1500).decode("utf-8")),ensure_ascii=True))

