"""Datos numéricos comunes para el laboratorio y el renderizador de Manim."""
from __future__ import annotations

import math
import re
from uuid import uuid4

import numpy as np

GOLD, CYAN, PINK, MINT = "#ffc469", "#55d8ff", "#f786a8", "#69e6be"


def path(x, y, color=CYAN, *, fill=False, dots=False):
    points = np.column_stack((x, y))
    if not np.isfinite(points).all():
        raise ValueError("Se encontraron puntos no finitos.")
    return dict(points=points.round(4).tolist(), color=color, fill=fill, dots=dots)


def _samples(expression, **coordinates):
    """Expresiones matemáticas introducidas en el laboratorio, jamás Python ejecutable."""
    import ast
    from .scientific_scene import compile_safe_numpy_expr, validate_math_ast
    expression = re.sub(r"\bsen\(", "sin(", expression)
    tree = validate_math_ast(expression, set(coordinates))
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            exp = node.right.operand if isinstance(node.right, ast.UnaryOp) else node.right
            if not isinstance(exp, ast.Constant) or abs(exp.value)>12:
                raise ValueError("Usa exponentes constantes entre −12 y 12 o la función exp.")
        if isinstance(node, ast.Call) and len(node.args)!=1:
            raise ValueError("Usa funciones de un solo argumento.")
    fn = compile_safe_numpy_expr(expression,set(coordinates),preserve_nonfinite=True)
    with np.errstate(all="ignore"):
        y = np.broadcast_to(fn(**coordinates), np.broadcast(*coordinates.values()).shape)
    if not np.isfinite(y).all() or np.max(np.abs(y))>1e10:
        raise ValueError("La fórmula tiene singularidades o excede el rango de esta vista.")
    return y


def _evolution(expression):
    x = np.linspace(-6,6,241)
    t = np.linspace(0,8,161)
    y = _samples(expression, x=x, t=t[:,None])
    if np.allclose(y,y[0]):
        raise ValueError("La expresión no cambia con el tiempo en la ventana mostrada.")
    amplitude=float(np.max(np.abs(y)))
    frames=[]
    for instant, row in zip(t,y):
        curves=[path([-6,6],[0,0],"#395871"),path([0,0],[-2.35,2.35],"#395871"),
                path(x,2.3*row/amplitude,MINT)]
        frames.append(dict(paths=curves,label=f"t = {instant:.2f} s   ·   máx |y| = {max(abs(row)):.3g}"))
    return ("Evolución de una función",f"−6 ≤ x ≤ 6    ·    Escala fija ±{amplitude:.3g}",
            "y(x,t) = "+expression,"Evalué tu expresión durante ocho segundos con una escala vertical fija.",8,frames)


def _fourier(expression=None):
    # Transformada en R de dos gaussianas desplazadas. Cuadratura de la
    # inversa de frecuencia positiva (sumando el conjugado) hasta 4 Hz.
    x = np.linspace(-3, 3, 221)
    signal = np.zeros_like(x)
    df = 0.05
    f = np.arange(81) * df
    omega = 2 * np.pi * f
    spectrum = np.zeros_like(f, dtype=complex)
    for a, center, sigma in [(1, -0.65, 0.31), (-0.72, 0.47, 0.16)]:
        signal += a * np.exp(-0.5 * ((x-center)/sigma)**2)
        spectrum += a * sigma * np.sqrt(2*np.pi) * np.exp(-0.5*(sigma*omega)**2 - 1j*center*omega)
    gain=1.0
    if expression:
        grid=np.linspace(-3,3,1321)
        vals=_samples(expression,t=grid)
        signal=vals[::6]
        # Ventana finita explícita para señales sin transformada analítica conocida.
        kernel=np.exp(-1j*omega[:,None]*grid)
        kernel[:,[0,-1]]*=.5
        spectrum=(kernel@vals)*(grid[1]-grid[0])
        gain=max(float(np.max(abs(vals))),1e-10)
    weights = np.full_like(f, 2*df)
    weights[[0, -1]] *= .5
    phase = omega[:, None]*x
    cosine = (weights*spectrum.real)[:, None] * np.cos(phase)
    sine = -(weights*spectrum.imag)[:, None] * np.sin(phase)
    partial = (cosine + sine).cumsum(axis=0)
    if expression:
        gain=max(gain,float(np.max(abs(partial))))
    frames = []
    cosine, sine = cosine/gain, sine/gain
    for i in range(len(f)):
        traces = [path([-6, 6], [1.1, 1.1], "#395871"),
                  path(2*x, 1.1 + signal*1.35/gain, GOLD),
                  path(2*x, 1.1 + partial[i]*1.35/gain, MINT)]
        # Mantener visibles los modos integrados con mayor amplitud.
        for j in (4, 9, 16):
            if i >= j:
                traces.append(path(0.92*x-3.15, -1.4+cosine[j]*7, CYAN))
                traces.append(path(0.92*x+3.15, -1.4+sine[j]*7, PINK))
        traces += [path(.92*x-3.15, -1.4+cosine[i]*7, CYAN), path(.92*x+3.15, -1.4+sine[i]*7, PINK)]
        rms = float(np.sqrt(np.mean((signal-partial[i])**2)))
        frames.append(dict(paths=traces, label=f"0 ≤ f ≤ {f[i]:.2f} Hz    ·    Error RMS {rms:.4f}", rms=rms))
    if expression:
        return ("Fourier · Ventana de −3 a 3 segundos",
                "Original en oro · Suma en verde · Cosenos en azul y senos en rosa (×7)",
                f"x(t) = {expression}    ·    Δf = 0,05 Hz",
                "Integré la señal entre menos tres y tres segundos. La reconstrucción incorpora frecuencias hasta cuatro hercios.",12,frames)
    return ("Fourier · Reconstrucción de una señal aperiódica",
            "Original en oro · Suma en verde · Cosenos en azul y senos en rosa (×7)",
            "x(t) ≈ 2 ∫₀ᶠ [Re X(ν) cos(2πνt) − Im X(ν) sen(2πνt)] dν",
            "Transformada continua de dos pulsos gaussianos. Integro su inversa por bandas de frecuencia.",
            12, frames)


def _pendulum():
    # Ecuaciones de Euler–Lagrange, masas puntuales y varillas ideales.
    from scipy.integrate import solve_ivp

    def rhs(t, y):
        a, b, u, v = y
        c, s = math.cos(a-b), math.sin(a-b)
        p, q = -19.62*math.sin(a)-v*v*s, -9.81*math.sin(b)+u*u*s
        return u, v, (p-c*q)/(2-c*c), (2*q-c*p)/(2-c*c)

    result = solve_ivp(rhs, (0, 16), [1.9, 1.1, 0, 0], t_eval=np.linspace(0, 16, 481),
                       rtol=1e-9, atol=1e-11, method="DOP853")
    if not result.success:
        raise ValueError("No convergió la integración del péndulo.")
    a, b, u, v = result.y
    energy = u*u+.5*v*v + u*v*np.cos(a-b) - 9.81*(2*np.cos(a)+np.cos(b))
    if np.ptp(energy) > 1e-5:
        raise ValueError("Error en la conservación de energía.")
    x, y = 1.22*np.sin(a), .32-1.22*np.cos(a)
    X, Y = x+1.22*np.sin(b), y-1.22*np.cos(b)
    frames = []
    for i, t in enumerate(result.t):
        tail = slice(max(0, i-52), i+1)
        curves = [path([0, x[i], X[i]], [.32, y[i], Y[i]], CYAN),
                  path([0, x[i], X[i]], [.32, y[i], Y[i]], GOLD, dots=True)]
        if i:
            curves.insert(0, path(X[tail], Y[tail], "#307e91"))
        frames.append(dict(paths=curves, label=f"t = {t:.2f} s    ·    E = {energy[i]:.5f} J", energy=float(energy[i])))
    return ("Doble péndulo · Euler–Lagrange", "m₁ = m₂ = 1 kg    ·    L₁ = L₂ = 1 m    ·    g = 9,81 m/s²",
            "L = θ̇₁² + θ̇₂²/2 + θ̇₁θ̇₂ cos(θ₁−θ₂) + g(2 cos θ₁ + cos θ₂)",
            "Integro las dos ecuaciones de Euler y Lagrange con masas y longitudes unitarias, sin rozamiento.", 16, frames)


def _geometry(kind):
    frames = []
    for p in np.linspace(0, 1, 101):
        if kind == "heat":
            x = np.linspace(0, 1, 151)
            temp = np.sin(np.pi*x)*np.exp(-.08*np.pi**2*p*5)
            curves = [path(x*11-5.5, 3*temp-1, GOLD), path([-5.5, 5.5], [-1, -1], CYAN)]
            for j in range(30):
                hot = temp[j*5+2]
                color = "#%02x%02x%02x" % (int(45+210*hot), int(153-62*hot), int(249-218*hot))
                curves.append(path([j*11/30-5.5, (j+1)*11/30-5.5], [-1.8]*2, color))
            caption = f"t = {p*5:.2f} s    ·    Temperatura máxima {max(temp):.3f}"
            meta = ("Difusión del calor en una barra", "Extremos a cero · Difusividad 0,08 m²/s · Longitud 1 m",
                    "∂T/∂t = α ∂²T/∂x²     ·     T(x,t) = sen(πx) exp(−απ²t)",
                    "Se muestra la solución exacta con perfil inicial sinusoidal y extremos a cero.", 5)
        elif kind == "projection":
            base = np.array([-2., -1.6])
            v, u = np.array([4.5, 1.]), np.array([1.6, 3.7])
            w = v*(v@u)/(v@v)
            z = u+(w-u)*p
            curves = [path(*np.array([base, base+v]).T, CYAN), path(*np.array([base, base+u]).T, GOLD),
                      path(*np.array([base+u, base+z]).T, PINK), path(*np.array([base, base+z]).T, MINT),
                      path(*(base+z), MINT, dots=True)]
            caption = f"Proyección = ({w[0]:.3f}, {w[1]:.3f})    ·    (u − Pᵥu) · v = 0"
            meta = ("Proyección ortogonal", "u = (1,6 ; 3,7) en oro    ·    v = (4,5 ; 1) en azul",
                    "Pᵥu = (u · v / v · v) v", "Proyecto el vector dorado sobre la dirección azul.", 5)
        else:
            diff = kind == "difference"
            side = 5-2*p if diff else 3+2*p
            def rect(x, y, w, h, color):
                return path((np.array([x,x+w,x+w,x,x])-2.5)*.82,
                            (np.array([y,y,y+h,y+h,y])-2.5)*.82, color, fill=True)
            small, large = (side, 5) if diff else (3, side)
            curves = [rect(0,0,small,small,MINT),rect(0,small,small,large-small,CYAN),
                      rect(small,0,large-small,small,PINK),rect(small,small,large-small,large-small,GOLD)]
            caption = f"b = {2*p:.2f}    ·    Área {'verde' if diff else 'total'} = {side**2:.2f}"
            meta = ("Diferencia al cuadrado" if diff else "Suma al cuadrado",
                    "a = 5 · Se retiran dos franjas y se compensa su intersección" if diff else "a = 3 · Dos franjas y el cuadrado de la esquina",
                    "(a − b)² = a² − 2ab + b²" if diff else "(a + b)² = a² + 2ab + b²",
                    "La animación recorre valores de b desde cero hasta dos.", 6)
        frames.append(dict(paths=curves, label=caption))
    return *meta, frames


def lesson(kind: str, expression=None) -> dict:
    if kind=="evolution" and not expression:
        raise ValueError("Falta la expresión temporal.")
    if kind not in {"fourier","pendulum","heat","difference","sum","projection","evolution"}:
        raise ValueError("Modelo de animación desconocido.")
    title, legend, equation, explanation, duration, frames = (
        _evolution(expression) if kind=="evolution" else _fourier(expression) if kind == "fourier" else _pendulum() if kind == "pendulum" else _geometry(kind)
    )
    return dict(kind="lesson_motion", model=kind, id=uuid4().hex, title=title, legend=legend,
                equation=equation, explanation=explanation, duration=duration, frames=frames)


def motion_command(q):
    """Enrutar por magnitud y objeto, antes de asociar palabras sueltas con ejemplos."""
    if re.search(r"\b(?:no (?:quiero|muestres|simules)|sin (?:mostrar|simular)|solo (?:texto|explica)|codigo fuente)\b", q):
        return None
    formula = re.search(r"\b[xyfu]\(\s*(x\s*,\s*)?t\s*\)\s*=\s*(.+)$",q)
    if formula and re.search(r"\b(?:anim\w*|simul\w*|manim|fourier)\b",q):
        if formula[1] and "fourier" not in q or not formula[1] and "fourier" in q:
            return dict(action="lesson_motion", model="evolution" if formula[1] else "fourier",
                        expression=formula[2].strip(), manim="manim" in q, requires_ack=True)
    if re.search(r"\b(?:mueve|desplaza|adelanta|ajusta|pon|lleva|cambia|modula|mover|desplazar)\w*\b", q) and re.search(
        r"\b(?:slider|deslizador|particula|tiempo|instante|animacion)\b", q
    ):
        seek = re.search(r"\b(?:tiempo|instante|a|al|hasta|en|t\s*=)\s*(?:el\s+)?(?:instante\s+)?(\d+(?:[,.]\d+)?)\s*(%|s\b|segundos?)?", q)
        if seek or re.search(r"\b(?:slider|deslizador|mueve|mover|desplaza|reanuda|modula|en movimiento)\b",q):
            return dict(action="motion_time", playing=not seek, t=float(seek[1].replace(",", ".")) if seek else None,
                        relative=bool(seek and seek[2]=="%"), requires_ack=True)
    if re.fullmatch(r"(?:por favor )?(?:reanuda|pausa|deten|continua|reinicia)(?: la| el)? (?:animacion|simulacion|movimiento|particula)(?: por favor)?", q):
        return dict(action="motion_time", t=0 if "reinicia" in q else None, relative=False,
                    playing=not re.search(r"pausa|deten",q), requires_ack=True)
    if not re.search(r"\b(?:quiero|necesito) (?:un|una|el|la) (?:helicoide|vortice|brazo robotico|doble pendulo|pendulo doble|proyeccion ortogonal)\b",q) and not re.search(r"\b(?:ver|ponme|pon|haz\w*|hag\w*|mostr\w*|muestr\w*|visual\w*|simul\w*|anim\w*|ilustr\w*|represent\w*|manim|laboratorio|proyeccion ortogonal|escena|3d|grafic\w*|dibuja\w*|geometric\w*|genera\w*|crea\w*|modela\w*|vortice)\b", q):
        return None
    if re.search(r"\b(?:evalua|demuestre|calcule|encuentre|inciso|teorema de stokes|integral de superficie)\b", q):
        return None
    if re.search(r"\b(?:helicoide|helicoidal|rotacional|vortice|brazo robotico|manipulador)\b",q):
        if re.search(r"\b(?:brazo robotico|manipulador)\b",q) and re.search(r"\b(?:[124-9]|cuatro|seis) (?:grados|gdl)", q):
            return None
        return dict(action="sci3d_build", prompt=q, intent_class="ACTION", requires_ack=True)
    if re.search(r"\b(?:ecuacion (?:del? )?calor|difusion (?:termica|del calor)|calor en (?:la|una) barra)\b", q):
        model="heat"
    elif re.search(r"\b(?:doble pendulo|pendulo doble)\b",q):
        model="pendulum"
    elif re.search(r"\bproyeccion ortogonal\b",q):
        model="projection"
    elif re.search(r"\b(?:diferencia (?:al )?cuadrado|binomio de resta|cuadrado de (?:la |una )?diferencia)\b|\(a\s*-\s*b\)\s*\^2",q):
        model="difference"
    elif "manim" in q and "binomio" in q:
        model="sum"
    elif "fourier" in q and not re.search(r"\b(?:serie de fourier|ecuacion|periodica pura|imagen|2d)\b",q):
        model="fourier"
    else:
        return None
    if re.search(r"\b(?:3d|bidimensional|tridimensional|con rozamiento|amortiguado|amortiguada|forzado|forzada|gaussiana centrada|triangular|rectangular)\b|(?:=|\d\s*(?:kg|metros|hz)\b)|\(\s*-?\d+\s*,",q):
        return None
    return dict(action="lesson_motion", model=model, manim="manim" in q, requires_ack=True)


def spatial_model(q):
    if re.search(r"\b(?:no (?:quiero|muestres)|interseccion|friccion|gravedad|fuerza|geodesica|inversa|obstaculo|eliptico|turbulento)\b|=|\d\s*(?:metros|cm|rad|m/s)",q):
        return ""
    if re.search(r"\b(?:helicoide|helicoidal)\b",q) and re.search(r"\b(?:particula|bolita|trayectoria|punto movil)\b",q):
        return "helicoid_motion"
    if re.search(r"\b(?:rotacional|vortice)\b",q) and not re.search(r"\b(?:flujo|integral|teorema|ejercicio|potencial|gauss|electrico|magnetico|irrotacional)\b",q):
        return "vortex"
    if re.search(r"\b(?:brazo robotico|manipulador)\b",q) and re.search(r"\b(?:tres|3) (?:grados|gdl)", q):
        return "arm3"
    return ""


def spatial_spec(model):
    if model == "helicoid_motion":
        return dict(title="Helicoide · Partícula sobre la superficie",
                    description="Trayectoria prescrita a radio 1,2. El tiempo corresponde al ángulo en radianes a velocidad unitaria.",
                    equations={"latex": r"r(u,v)=(v\cos u,v\sin u,0.24u),\quad v=1.2,\ u=t"},
                    objects=[dict(type="parametric_surface", id="sheet", x_expr="v*cos(u)", y_expr="v*sin(u)",
                                  z_expr=".24*u", u_range=[0,4*math.pi], v_range=[-1.65,1.65], nu=88, nv=21, opacity=.58,
                                  material={"wireframe_overlay": False}),
                             dict(type="particle_motion", id="point", parent_object_id="sheet", motion_regime="surface_constrained",
                                  v_offset=1.2, speed=1, radius=.11, color=GOLD)])
    if model == "vortex":
        return dict(title="Vórtice · F = (−y, x, 0) · rot F = (0, 0, 2)",
                    description="Rotación sólida. Las flechas del campo rodean al eje z. En verde, el rotacional uniforme.",
                    equations={"latex": r"\mathbf F=(-y,x,0),\quad\nabla\times\mathbf F=(0,0,2)"},
                    objects=[dict(type="vector_field", id="flow", fx="-y", fy="x", fz="0", domain=[-1.8,1.8]),
                             dict(type="vectors", kind="vectors", id="curl", vectors=[
                                 dict(origin=[0,-1,0],dir=[0,2,0],mag=2,color=MINT)]),
                             dict(type="particle_motion", id="tracer", x_expr="1.4*cos(t)", y_expr="1.4*sin(t)",
                                  z_expr="0", t_range=[0,2*math.pi], color=PINK)])
    if model != "arm3":
        raise ValueError("Modelo espacial desconocido")
    # Rz(q1) Ry(-q2) Ry(-q3). Cinemática directa, sin enviar órdenes a ningún dispositivo.
    frames = []
    for t in np.linspace(0, 10, 241):
        p = t*math.pi/5
        q1,q2,q3 = p, .55+.35*math.sin(p), -.8+.55*math.cos(2*p)
        def link(angle, length):
            return length*np.array([math.cos(q1)*math.cos(angle), math.sin(angle), math.sin(q1)*math.cos(angle)])
        shoulder = np.array([0.,1.2,0.])
        elbow = shoulder+link(q2, 1.5)
        tip = elbow+link(q2+q3, 1.15)
        joints = np.array([[0,0,0],shoulder,elbow,tip])
        frames.append(dict(t=round(float(t),5),positions=joints.round(5).tolist()))
    nodes = dict(type="particles",kind="particles",id="joints",frames=frames,
                 bodies=[dict(name=n, radius=.1, color=c) for n,c in zip(("Base","Hombro","Codo","Efector"),(GOLD,CYAN,MINT,PINK))])
    rods=[]
    for k, color in enumerate((GOLD, CYAN, MINT)):
        series = [dict(t=f["t"], positions=sum(f["positions"][k:k+2], [])) for f in frames]
        rods.append(dict(type="line", kind="line", id=f"link_{k}", vertices=series[0]["positions"], frames=series, color=color))
    return dict(title="Brazo robótico 3R · Cinemática directa",
                description="Tres articulaciones de rotación. Base vertical, hombro y codo. Longitudes 1,2, 1,5 y 1,15.",
                equations={"latex": r"T=R_z(q_1)T_z(1.2)R_y(-q_2)T_x(1.5)R_y(-q_3)T_x(1.15)"},
                camera_state={"position":[5.7,5.7,6.9],"target":[0,1,0]},objects=rods+[nodes])
