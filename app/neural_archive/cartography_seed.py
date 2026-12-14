"""Cartografía científica, matemática y tecnológica inicial de Juan Andrés Grisales (Secciones 23–26).

Reglas inviolables de honestidad epistémica:
- Conserva intactas todas las notas existentes de la bóveda (jamás sobrescribe contenido del usuario).
- No asume que el interés en una disciplina equivale a dominarla (`validated: false` sin evidencias).
- No inventa ecuaciones, fechas pasadas, especificaciones de proyectos (p. ej. Frey Láser) ni resultados.
- Marca explícitamente como pendientes de recuperación los archivos históricos aún no incorporados.
- Permite pertenencia multi-dominio (`secondary_domains`) sin duplicar documentos.
"""
from __future__ import annotations

from typing import Any

# ---------------------------------------------------------------------------
# 1. Competencias complementarias (16 adicionales -> 27 totales, todas validated=False)
# ---------------------------------------------------------------------------
EXTENDED_COMPETENCY_SPECS: list[dict[str, Any]] = [
    {
        "id": "comp-pde",
        "title": "Ecuaciones diferenciales parciales",
        "domain": "mathematics",
        "secondary_domains": ["physics", "engineering"],
        "track": "Cálculo → Física Matemática y Campos",
        "learning_state": "pending-study",
        "prerequisites": ["comp-ode"],
        "learning_objectives": [
            "Clasificar y resolver ecuaciones de onda, calor, Laplace y Poisson con condiciones de frontera.",
            "Aplicar separación de variables, problemas de Sturm-Liouville y funciones de Green.",
        ],
    },
    {
        "id": "comp-complex-analysis",
        "title": "Análisis complejo",
        "domain": "mathematics",
        "secondary_domains": ["physics", "engineering"],
        "track": "Análisis → Física Teórica",
        "learning_state": "pending-study",
        "prerequisites": ["comp-diff-calculus"],
        "learning_objectives": [
            "Dominar holomorfía, ecuaciones de Cauchy-Riemann, integración de contorno y teorema de residuos.",
            "Aplicar continuación analítica y polos en integrales físicas y funciones de respuesta.",
        ],
    },
    {
        "id": "comp-fourier-laplace",
        "title": "Transformadas de Laplace y Fourier",
        "domain": "mathematics",
        "secondary_domains": ["physics", "engineering", "electronics"],
        "track": "Métodos Matemáticos → Control y Ondas",
        "learning_state": "in-training",
        "prerequisites": ["comp-ode"],
        "relations": [
            {
                "target": "comp-control-theory",
                "relation": "applies_to",
                "justification": "La transformada de Laplace fundamenta funciones de transferencia, estabilidad y análisis de respuesta en teoría de control.",
            },
            {
                "target": "disc-em-waves-optics",
                "relation": "applies_to",
                "justification": "El análisis de Fourier describe espectros, difracción, dispersión y propagación de ondas.",
            },
        ],
        "learning_objectives": [
            "Transformar ecuaciones diferenciales lineales al dominio de Laplace y analizar polos y estabilidad.",
            "Aplicar series y transformadas de Fourier al análisis espectral de señales y ondas.",
        ],
    },
    {
        "id": "comp-numerical-methods",
        "title": "Métodos numéricos",
        "domain": "mathematics",
        "secondary_domains": ["computing", "physics", "astronomy", "engineering"],
        "track": "Computación Científica y Simulación",
        "learning_state": "in-application",
        "prerequisites": ["comp-linear-algebra", "comp-ode"],
        "learning_objectives": [
            "Implementar integración numérica (Euler, Runge-Kutta), factorización LU, interpolación y búsqueda de raíces.",
            "Evaluar orden de convergencia, estabilidad numérica y análisis de error en simulaciones físicas.",
        ],
    },
    {
        "id": "comp-variational-calculus",
        "title": "Cálculo variacional",
        "domain": "mathematics",
        "secondary_domains": ["physics"],
        "track": "Cálculo → Formulación Lagrangiana",
        "learning_state": "pending-study",
        "prerequisites": ["comp-diff-calculus", "comp-ode"],
        "learning_objectives": [
            "Derivar ecuaciones de Euler-Lagrange para funcionales con ligaduras y multiplicadores de Lagrange.",
            "Vincular variaciones de acción con geodésicas y conservación mediante simetrías.",
        ],
    },
    {
        "id": "comp-group-theory",
        "title": "Teoría de grupos y simetrías",
        "domain": "mathematics",
        "secondary_domains": ["physics"],
        "track": "Álgebra → Física Teórica",
        "learning_state": "pending-study",
        "prerequisites": ["comp-linear-maps"],
        "learning_objectives": [
            "Comprender grupos discretos y de Lie (SO(3), SU(2), grupo de Lorentz y Poincaré) y sus representaciones.",
            "Conectar generadores de simetrías continuas con leyes de conservación y clasificación de campos.",
        ],
    },
    {
        "id": "comp-functional-analysis",
        "title": "Análisis funcional y espacios de Hilbert",
        "domain": "mathematics",
        "secondary_domains": ["physics"],
        "track": "Análisis → Mecánica Cuántica y QFT",
        "learning_state": "pending-study",
        "prerequisites": ["comp-vector-spaces", "comp-complex-analysis", "comp-pde"],
        "learning_objectives": [
            "Formalizar espacios de Hilbert separables, operadores autoadjuntos, espectros y distribuciones.",
            "Sustentar matemáticamente el formalismo de observables en mecánica cuántica.",
        ],
    },
    {
        "id": "comp-special-relativity",
        "title": "Relatividad especial",
        "domain": "physics",
        "secondary_domains": ["mathematics"],
        "track": "Física Fundamental → Relatividad y Campos",
        "learning_state": "in-training",
        "prerequisites": ["comp-linear-algebra", "comp-analytical-mechanics"],
        "learning_objectives": [
            "Derivar transformaciones de Lorentz, métrica de Minkowski, cuadrivectores e invariantes relativistas.",
            "Formular dinámica relativista y electrodinámica en notación covariante.",
        ],
    },
    {
        "id": "comp-hamiltonian",
        "title": "Formulación hamiltoniana y espacio de fases",
        "domain": "physics",
        "secondary_domains": ["mathematics"],
        "track": "Cálculo → Formulación Lagrangiana",
        "learning_state": "pending-study",
        "prerequisites": ["comp-lagrangian", "comp-variational-calculus"],
        "learning_objectives": [
            "Construir el Hamiltoniano por transformación de Legendre, ecuaciones de Hamilton y corchetes de Poisson.",
            "Analizar transformaciones canónicas, teorema de Liouville y geometría del espacio de fases.",
        ],
    },
    {
        "id": "comp-electromagnetism",
        "title": "Electromagnetismo y ecuaciones de Maxwell",
        "domain": "physics",
        "secondary_domains": ["mathematics", "photonics", "electronics"],
        "track": "Física Fundamental → Electromagnetismo y Óptica",
        "learning_state": "in-training",
        "prerequisites": ["comp-diff-calculus", "comp-pde"],
        "learning_objectives": [
            "Formular leyes de Gauss, Faraday y Ampère-Maxwell en forma diferencial, integral y potencial.",
            "Derivar propagación de ondas electromagnéticas, interacción en medios y formulación tensorial.",
        ],
    },
    {
        "id": "comp-quantum-mechanics",
        "title": "Mecánica cuántica",
        "domain": "physics",
        "secondary_domains": ["mathematics"],
        "track": "Física Fundamental → Cuántica y QFT",
        "learning_state": "pending-study",
        "prerequisites": ["comp-hamiltonian", "comp-pde", "comp-functional-analysis"],
        "learning_objectives": [
            "Resolver la ecuación de Schrödinger, álgebra de operadores, momento angular, espín y efecto túnel.",
            "Analizar incertidumbre, entrelazamiento, sistemas cuánticos abiertos y fundamentos.",
        ],
    },
    {
        "id": "comp-qft",
        "title": "Teoría cuántica de campos",
        "domain": "physics",
        "secondary_domains": ["mathematics"],
        "track": "Física Fundamental → Cuántica y QFT",
        "learning_state": "exploratory-interest",
        "prerequisites": [
            "comp-quantum-mechanics",
            "comp-special-relativity",
            "comp-field-theory",
            "comp-group-theory",
            "comp-complex-analysis",
        ],
        "learning_objectives": [
            "Cuantizar campos escalares, fermiónicos y gauge a partir de densidades lagrangianas y teorema de Noether.",
            "Estudiar QED, estructura del Modelo Estándar, renormalización y vacío cuántico.",
        ],
    },
    {
        "id": "comp-general-relativity",
        "title": "Relatividad general",
        "domain": "physics",
        "secondary_domains": ["mathematics", "astronomy"],
        "track": "Física Fundamental → Gravitación y Cosmología",
        "learning_state": "exploratory-interest",
        "prerequisites": ["comp-diff-geometry", "comp-special-relativity"],
        "learning_objectives": [
            "Formular geodésicas, tensor de Riemann/Ricci y ecuaciones de campo de Einstein.",
            "Analizar soluciones de agujeros negros, ondas gravitacionales y modelos cosmológicos.",
        ],
    },
    {
        "id": "comp-quantum-gravity",
        "title": "Gravedad cuántica",
        "domain": "physics",
        "secondary_domains": ["mathematics", "research"],
        "track": "Física Fundamental → Frontera Teórica (Largo Plazo)",
        "learning_state": "exploratory-interest",
        "prerequisites": ["comp-general-relativity", "comp-qft"],
        "learning_objectives": [
            "Examinar las incompatibilidades estructurales entre relatividad general y mecánica cuántica.",
            "Explorar teorías efectivas de campo, teoría de cuerdas (Nambu-Goto/Polyakov/Virasoro), LQG y principio holográfico.",
        ],
    },
    {
        "id": "comp-control-theory",
        "title": "Teoría de control",
        "domain": "engineering",
        "secondary_domains": ["mathematics", "electronics"],
        "track": "Mecatrónica → Control y Robótica",
        "learning_state": "in-training",
        "prerequisites": ["comp-ode", "comp-fourier-laplace", "comp-linear-algebra"],
        "learning_objectives": [
            "Modelar sistemas dinámicos con funciones de transferencia y espacio de estados.",
            "Diseñar controladores PID, digitales y óptimos verificando estabilidad y respuesta en frecuencia.",
        ],
    },
    {
        "id": "comp-robotics",
        "title": "Robótica y cinemática",
        "domain": "engineering",
        "secondary_domains": ["electronics", "computing", "mathematics"],
        "track": "Mecatrónica → Control y Robótica",
        "learning_state": "in-training",
        "prerequisites": ["comp-linear-algebra", "comp-control-theory"],
        "learning_objectives": [
            "Formular transformaciones homogéneas, cinemática directa/inversa, dinámica y planificación de trayectorias.",
            "Integrar percepción, fusión sensorial, actuadores e interacción humano-robot.",
        ],
    },
]


# ---------------------------------------------------------------------------
# 2. Notas estructurales reales de la cartografía (Secciones 23.1–23.15)
#    Solo hechos declarados por el usuario; cero datos inventados.
# ---------------------------------------------------------------------------
CARTOGRAPHY_NOTES: list[dict[str, Any]] = [
    # --- 23.2 Física fundamental y teórica ---
    {
        "id": "domain-physics-fundamental",
        "rel_path": "02_Physics/Cartografía de Física Fundamental y Teórica.md",
        "title": "Cartografía de Física Fundamental y Teórica",
        "type": "knowledge-domain",
        "domain": "physics",
        "secondary_domains": ["mathematics", "research"],
        "subregion": "Física fundamental y teórica",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-mathematics", "relation": "requires", "justification": "La física teórica se sustenta en cálculo, álgebra lineal, EDO/EDP, geometría diferencial y teoría de grupos."},
            {"target": "project-phi", "relation": "related_to", "justification": "La investigación del Campo Φ se articula con gravitación clásica y principio de equivalencia."},
            {"target": "acad-unal-ing-fisica", "relation": "belongs_to", "justification": "Eje troncal de la formación en Ingeniería Física (UNAL)."},
        ],
        "body": (
            "# Cartografía de Física Fundamental y Teórica\n\n"
            "> [!info] Estado epistémico\n"
            "> Este mapa organiza áreas en formación académica, investigación activa e intereses de largo plazo. "
            "**El interés en una línea teórica avanzada no implica dominio acreditado.**\n\n"
            "## Subregiones\n\n"
            "### Mecánica clásica (`en formación`)\n"
            "- Cinemática y dinámica, leyes de Newton, sistemas de referencia, conservación del momento lineal/angular, energía y trabajo.\n"
            "- Fuerzas centrales, sistemas de partículas, cuerpos rígidos, oscilaciones acopladas.\n"
            "- Mecánica analítica, principio de mínima acción, cálculo variacional, formulación lagrangiana y hamiltoniana, espacio de fases, sistemas dinámicos y teoría del caos.\n\n"
            "### Gravitación (`en formación / investigación activa`)\n"
            "- Gravitación newtoniana, masa inercial, masa gravitacional activa y pasiva, campo y potencial gravitacional.\n"
            "- Principio de equivalencia, universalidad de la caída libre, mecánica orbital, problema de los N cuerpos.\n"
            "- [[05_Research/Project Phi/Overview|Investigación de la propiedad Φ]], consistencia dimensional y restricciones experimentales.\n\n"
            "### Relatividad especial (`en formación`)\n"
            "- Postulados de Einstein, transformaciones de Lorentz, dilatación temporal, contracción de longitudes, simultaneidad, espacio-tiempo de Minkowski, cuadrivectores, invariantes y electromagnetismo relativista.\n\n"
            "### Relatividad general (`interés exploratorio / pendiente de estudio`)\n"
            "- Geometría diferencial, variedades, tensor métrico, geodésicas, símbolos de Christoffel, tensores de Riemann y Ricci, ecuaciones de Einstein, agujeros negros, ondas gravitacionales y soluciones cosmológicas.\n\n"
            "### Mecánica cuántica (`pendiente de estudio / formación`)\n"
            "- Dualidad onda-partícula, función de onda, ecuación de Schrödinger, interpretación probabilística, espacios de Hilbert, operadores, incertidumbre, espín, efecto túnel, entrelazamiento, sistemas cuánticos abiertos y fundamentos.\n\n"
            "### Teoría cuántica de campos (`interés exploratorio`)\n"
            "- Campos clásicos, densidades lagrangianas, Euler-Lagrange para campos, teorema de Noether, cuantización, campos escalares/fermiónicos/gauge, QED, Modelo Estándar, renormalización, vacío cuántico y desintegración del falso vacío.\n\n"
            "### Gravedad cuántica (`interés científico de largo plazo — no dominada`)\n"
            "- Compatibilidad RG/MC, cuantización perturbativa, gravitón, teoría de cuerdas (Nambu-Goto, Polyakov, hoja de mundo, Virasoro, dimensiones adicionales), gravedad cuántica de bucles, teorías efectivas de campo, principio holográfico y fundamentos cuánticos del espacio-tiempo.\n"
        ),
    },
    # --- 23.3 Electromagnetismo, ondas y óptica ---
    {
        "id": "disc-em-waves-optics",
        "rel_path": "02_Physics/Electromagnetismo, Ondas y Óptica.md",
        "title": "Electromagnetismo, Ondas y Oscilaciones",
        "type": "discipline",
        "domain": "physics",
        "secondary_domains": ["photonics", "mathematics", "electronics"],
        "subregion": "Electromagnetismo y ondas",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-physics-fundamental", "relation": "belongs_to", "justification": "Subregión fundamental de física clásica y de campos."},
            {"target": "domain-photonics", "relation": "supports", "justification": "Las ecuaciones de Maxwell y la teoría ondulatoria fundamentan la óptica física y fotónica."},
            {"target": "comp-electromagnetism", "relation": "related_to", "justification": "Competencia asociada en el árbol curricular."},
        ],
        "body": (
            "# Electromagnetismo, Ondas y Oscilaciones\n\n"
            "## Electromagnetismo\n"
            "- Electrostática y magnetostática; leyes de Coulomb, Gauss, Faraday y Ampère-Maxwell.\n"
            "- Ecuaciones de Maxwell, potenciales electromagnéticos, ondas EM, medios materiales, radiación, formulación tensorial e interacción luz-materia.\n\n"
            "## Ondas y oscilaciones\n"
            "- Movimiento armónico simple, oscilaciones amortiguadas y forzadas, resonancia, sistemas acoplados.\n"
            "- Ecuación de onda, superposición, interferencia, difracción, ondas estacionarias, dispersión, transformadas de Fourier y análisis espectral.\n"
        ),
    },
    {
        "id": "domain-photonics",
        "rel_path": "02_Physics/Optics & Photonics/Fotónica, Láseres y Tecnologías Ópticas.md",
        "title": "Fotónica, Láseres y Tecnologías Ópticas",
        "type": "knowledge-domain",
        "domain": "photonics",
        "secondary_domains": ["physics", "engineering"],
        "subregion": "Óptica y fotónica",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "disc-em-waves-optics", "relation": "derives_from", "justification": "La óptica física y fotónica derivan del electromagnetismo y la teoría ondulatoria."},
            {"target": "project-frey-laser", "relation": "related_to", "justification": "Interés previo registrado en sistemas láser (Frey Láser, sin especificaciones inventadas)."},
            {"target": "project-holographic-bench", "relation": "related_to", "justification": "Exploración óptica y distinción rigurosa entre reflexión Pepper's Ghost y holografía física."},
        ],
        "body": (
            "# Fotónica, Láseres y Tecnologías Ópticas\n\n"
            "## Alcance disciplinar\n"
            "- Óptica geométrica y óptica física: reflexión, refracción, polarización, coherencia, interferencia y difracción.\n"
            "- Espectroscopia y espectrometría.\n"
            "- Láseres: emisión estimulada, cavidades ópticas, pulsos láser e interacción luz-materia.\n"
            "- Fotónica integrada, sistemas de proyección y holografía física.\n\n"
            "## Conexiones de proyecto\n"
            "- [[06_Projects/Frey Láser/Overview|Frey Láser]] (interés previo; no finalizado, sin especificaciones inventadas).\n"
            "- [[06_Projects/Banco Holográfico/Overview|Banco holográfico de simulaciones]] (diferenciando reflexión óptica Pepper's Ghost de holografía física).\n"
        ),
    },
    # --- 23.8 Mecánica de fluidos, termodinámica y energía ---
    {
        "id": "disc-fluids-thermo-energy",
        "rel_path": "02_Physics/Mecánica de Fluidos, Termodinámica y Energía.md",
        "title": "Mecánica de Fluidos, Termodinámica y Energía",
        "type": "discipline",
        "domain": "physics",
        "secondary_domains": ["engineering", "mathematics", "computing"],
        "subregion": "Fluidos, termodinámica y energía",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-physics-fundamental", "relation": "belongs_to", "justification": "Área física aplicada con enlace directo a ingeniería."},
            {"target": "domain-engineering-mechatronics", "relation": "related_to", "justification": "Aplicaciones de fluidos, redes hidráulicas y sistemas energéticos en ingeniería."},
        ],
        "body": (
            "# Mecánica de Fluidos, Termodinámica y Energía\n\n"
            "## Mecánica de fluidos\n"
            "- Densidad, viscosidad, hidrostática, presión, principio de Pascal.\n"
            "- Conservación de masa y energía, ecuación de continuidad, ecuación de Bernoulli.\n"
            "- Flujo laminar y turbulento, número de Reynolds, pérdidas de carga, bombas, redes hidráulicas y caudales.\n"
            "- Simulación hidráulica mediante **EPANET** (experiencia aplicada) y **CFD** registrada como línea de profundización futura.\n\n"
            "## Termodinámica y energía\n"
            "- Leyes de la termodinámica, energía interna, trabajo, calor, entropía, procesos termodinámicos.\n"
            "- Transferencia de calor (conducción, convección, radiación), máquinas térmicas y termodinámica estadística.\n"
            "- Conversión energética, eficiencia, almacenamiento, renovables y sistemas energéticos autónomos.\n"
        ),
    },
    # --- 23.4 Astronomía, astrofísica y ciencias espaciales ---
    {
        "id": "domain-astronomy",
        "rel_path": "02_Physics/Astronomy & Astrophysics/Astronomía, Astrofísica y Ciencias Espaciales.md",
        "title": "Astronomía, Astrofísica y Ciencias Espaciales",
        "type": "knowledge-domain",
        "domain": "astronomy",
        "secondary_domains": ["physics", "computing", "ai", "engineering"],
        "subregion": "Astronomía y ciencias espaciales",
        "status": "in-application",
        "learning_state": "in-application",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-physics-fundamental", "relation": "requires", "justification": "La astrofísica y la mecánica celeste aplican gravitación, óptica, espectroscopia y relatividad."},
            {"target": "project-nasa-2025", "relation": "related_to", "justification": "Proyecto histórico NASA Space Apps 2025 en mecánica celeste y defensa planetaria."},
            {"target": "project-astral-sentinels-spherex", "relation": "related_to", "justification": "Proyecto NASA Space Apps 2026 — Astral Sentinels (Planet & SPHEREx)."},
        ],
        "body": (
            "# Astronomía, Astrofísica y Ciencias Espaciales\n\n"
            "Área con experiencia previa en proyectos científicos y computacionales.\n\n"
            "## Subregiones\n"
            "- **Mecánica celeste:** leyes de Kepler, órbitas elípticas/parabólicas/hiperbólicas, velocidad de escape, transferencias, perturbaciones, integración numérica, problema de los N cuerpos, asteroides y defensa planetaria.\n"
            "- **Astrofísica:** evolución y formación estelar, nebulosas, cúmulos estelares, estrellas variables, espectros, luminosidad, SEDs, objetos compactos, agujeros negros, medio interestelar y galaxias.\n"
            "- **Cosmología:** expansión, historia térmica, materia y energía oscura, CMB, inflación y modelos cosmológicos.\n"
            "- **Astronomía observacional y computacional:** procesamiento científico, coordenadas, archivos FITS, datos multiespectrales, falso color, catálogos, SPHEREx, JWST y observaciones multitemporales.\n\n"
            "## Proyectos vinculados\n"
            "- [[06_Projects/NASA Space Apps 2025/Overview|NASA Space Apps 2025 — Defensa planetaria y N cuerpos]]\n"
            "- [[06_Projects/NASA Space Apps 2026 - Astral Sentinels/Overview|NASA Space Apps 2026 — Astral Sentinels (Planet & SPHEREx)]]\n"
        ),
    },
    # --- 23.5 Matemáticas puras y aplicadas ---
    {
        "id": "domain-mathematics",
        "rel_path": "03_Mathematics/Cartografía de Matemáticas Puras y Aplicadas.md",
        "title": "Cartografía de Matemáticas Puras y Aplicadas",
        "type": "knowledge-domain",
        "domain": "mathematics",
        "secondary_domains": ["physics", "engineering", "computing", "ai"],
        "subregion": "Matemáticas puras y aplicadas",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "comp-linear-algebra", "relation": "related_to", "justification": "Base del árbol de álgebra lineal hacia cálculo tensorial."},
            {"target": "comp-numerical-methods", "relation": "related_to", "justification": "Área con trabajo académico y aplicaciones computacionales previas."},
            {"target": "comp-fourier-laplace", "relation": "related_to", "justification": "Puente directo hacia ondas y teoría de control."},
        ],
        "body": (
            "# Cartografía de Matemáticas Puras y Aplicadas\n\n"
            "Segundo eje transversal de toda la formación científica y tecnológica.\n\n"
            "## Subregiones\n"
            "1. **Fundamentos:** lógica matemática, conjuntos, relaciones y funciones, métodos de demostración, axiomas y análisis dimensional.\n"
            "2. **Cálculo y análisis:** límites, continuidad, ε-δ, derivación, integración, series de Taylor, multivariable, optimización, análisis real y complejo.\n"
            "3. **Álgebra lineal:** vectores, matrices, espacios vectoriales, transformaciones lineales, valores propios, diagonalización, producto interno, formas multilineales, SVD.\n"
            "4. **Geometría:** vectorial y analítica, cambios de base, geometría diferencial, variedades, riemanniana, espacio-tiempo y topología (interés formativo).\n"
            "5. **Cálculo vectorial y tensorial:** gradiente, divergencia, rotacional, laplaciano, Gauss y Stokes, tensores covariantes/contravariantes, convenio de Einstein, derivadas covariantes.\n"
            "6. **Ecuaciones diferenciales:** EDO, EDP, PVI, PVF, onda, calor, Laplace, Poisson, Schrödinger y difusión.\n"
            "7. **Métodos matemáticos de la física:** Laplace, Fourier, funciones especiales y de Green, cálculo variacional, teoría de grupos, perturbaciones, sistemas dinámicos y análisis funcional.\n"
            "8. **Probabilidad y estadística:** distribuciones, inferencia, correlación, regresión, incertidumbre experimental y modelos probabilísticos.\n"
            "9. **Métodos numéricos (`en aplicación`):** Euler, Runge-Kutta, Taylor, métodos iterativos, LU, interpolación, integración numérica, análisis de error y estabilidad.\n"
        ),
    },
    # --- 23.6 Ingeniería mecatrónica y robótica ---
    {
        "id": "domain-engineering-mechatronics",
        "rel_path": "04_Engineering/Mecatrónica, Robótica y Teoría de Control.md",
        "title": "Mecatrónica, Robótica y Teoría de Control",
        "type": "knowledge-domain",
        "domain": "engineering",
        "secondary_domains": ["electronics", "mathematics", "computing"],
        "subregion": "Ingeniería mecatrónica y robótica",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "acad-itm-ing-mecatronica", "relation": "belongs_to", "justification": "Núcleo formativo de Ingeniería Mecatrónica (ITM)."},
            {"target": "comp-control-theory", "relation": "related_to", "justification": "Competencia estructural de modelado dinámico y control."},
            {"target": "comp-robotics", "relation": "related_to", "justification": "Competencia estructural de cinemática y robótica."},
            {"target": "project-industrial-mixer", "relation": "related_to", "justification": "Proyecto académico previo de automatización industrial."},
        ],
        "body": (
            "# Mecatrónica, Robótica y Teoría de Control\n\n"
            "## Subregiones\n"
            "- **Robótica:** cinemática directa/inversa, GDL, transformaciones homogéneas, manipuladores, dinámica, trayectorias, robots móviles, percepción, fusión sensorial, actuadores e interacción humano-robot.\n"
            "- **Teoría de control:** modelado dinámico, funciones de transferencia, Laplace, diagramas de bloques, PID, estabilidad, respuesta transitoria/frecuencia, espacio de estados, control digital, adaptativo y óptimo.\n"
            "- **Diseño mecánico:** estática, dinámica, resistencia de materiales, transmisiones, torque, engranajes, CAD, impresión 3D, prototipado, materiales y diseño paramétrico.\n"
            "- **Procesos mecánicos e industriales:** automatización industrial, sensores/actuadores, instrumentación, control de procesos y validación de prototipos (incluye [[06_Projects/Mezcladora Industrial Automatizada/Overview|Mezcladora industrial automatizada]]).\n"
        ),
    },
    # --- 23.13 Ingeniería aeroespacial y sistemas autónomos ---
    {
        "id": "disc-aerospace-autonomous",
        "rel_path": "04_Engineering/Ingeniería Aeroespacial y Sistemas Autónomos.md",
        "title": "Ingeniería Aeroespacial y Sistemas Autónomos",
        "type": "discipline",
        "domain": "engineering",
        "secondary_domains": ["astronomy", "physics", "electronics"],
        "subregion": "Aeroespacial y sistemas autónomos",
        "status": "exploratory-interest",
        "learning_state": "exploratory-interest",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-astronomy", "relation": "related_to", "justification": "Comparte mecánica orbital y defensa planetaria con ciencias espaciales."},
            {"target": "project-nasa-2025", "relation": "related_to", "justification": "Experiencia previa documentada en simulación orbital y defensa planetaria (no vehículos físicos)."},
        ],
        "body": (
            "# Ingeniería Aeroespacial y Sistemas Autónomos\n\n"
            "> [!note] Distinción de madurez\n"
            "> Se distingue explícitamente la **experiencia previa en simulación orbital y defensa planetaria** "
            "([[06_Projects/NASA Space Apps 2025/Overview|NASA Space Apps 2025]]) de los **futuros proyectos de vehículos físicos** "
            "(drones, aeronaves y robótica espacial), actualmente en estado de interés exploratorio.\n\n"
            "## Temas del dominio\n"
            "- Mecánica orbital, aerodinámica, propulsión, dinámica de vuelo y control de aeronaves.\n"
            "- Navegación autónoma, drones, vehículos no tripulados, sistemas espaciales, instrumentación aeroespacial, sensores remotos, robótica espacial, ingeniería de misiones y defensa planetaria.\n"
        ),
    },
    # --- 23.7 Electrónica, instrumentación y sistemas embebidos ---
    {
        "id": "domain-electronics",
        "rel_path": "04_Engineering/Electronics & Embedded/Electrónica, Instrumentación y Sistemas Embebidos.md",
        "title": "Electrónica, Instrumentación y Sistemas Embebidos",
        "type": "knowledge-domain",
        "domain": "electronics",
        "secondary_domains": ["engineering", "computing"],
        "subregion": "Electrónica y sistemas embebidos",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-engineering-mechatronics", "relation": "supports", "justification": "Base de hardware, sensores, potencia y control embebido para mecatrónica."},
            {"target": "project-seraph-droid", "relation": "related_to", "justification": "Arquitectura hardware documentada para SERAPH Droid (RPi 5, ESP32, potencia)."},
        ],
        "body": (
            "# Electrónica, Instrumentación y Sistemas Embebidos\n\n"
            "## Tecnologías con uso formativo/aplicado\n"
            "- **Electrónica:** circuitos DC/AC, Kirchhoff, electrónica analógica y digital, amplificadores, transistores, ADC, electrónica de potencia, reguladores DC-DC, fuentes, audio, diseño de PCB e integridad de señales.\n"
            "- **Sistemas digitales:** álgebra booleana, lógica combinacional/secuencial, FSM, **FPGA**, **Verilog**, **Basys 3** y **Vivado**.\n"
            "- **Sistemas embebidos:** **Arduino**, **ESP32**, **Raspberry Pi**, GPIO, PWM, UART, I2C, SPI, Linux embebido, sensores, motores, servomotores y **PCA9685**.\n"
            "- **Energía y alimentación:** baterías **LiFePO4**, **BMS**, conversión de voltaje, distribución de potencia, consumo, gestión térmica y dimensionamiento energético de robots.\n\n"
            "## Intereses de desarrollo futuro (no acreditados como producción consolidada)\n"
            "- **Instrumentación científica y biomédica:** adquisición de datos, calibración, procesamiento de señales, incertidumbre, **sensores electromiográficos (EMG)** e interfaces biomédicas.\n"
        ),
    },
    # --- 23.9 Computación científica e ingeniería de software ---
    {
        "id": "domain-computing",
        "rel_path": "04_Engineering/Computing/Computación Científica e Ingeniería de Software.md",
        "title": "Computación Científica e Ingeniería de Software",
        "type": "knowledge-domain",
        "domain": "computing",
        "secondary_domains": ["mathematics", "ai", "engineering"],
        "subregion": "Computación científica y software",
        "status": "in-application",
        "learning_state": "in-application",
        "epistemic_status": "established",
        "relations": [
            {"target": "comp-numerical-methods", "relation": "applies_to", "justification": "Implementación de algoritmos numéricos con NumPy/SciPy/MATLAB."},
            {"target": "project-seraph", "relation": "supports", "justification": "Infraestructura Python, FastAPI, WebSockets, SQLite y Three.js de SERAPH."},
        ],
        "body": (
            "# Computación Científica e Ingeniería de Software\n\n"
            "## Subregiones\n"
            "- **Programación:** Python, C, C++, JavaScript, TypeScript, Verilog; POO, estructuras de datos, algoritmos, arquitectura modular, pruebas y optimización.\n"
            "- **Computación científica:** NumPy, SciPy, Matplotlib, MATLAB, Simulink, Jupyter, Google Colab, resolución computacional de EDO/EDP y simulación física.\n"
            "- **Arquitectura informática:** Linux, Windows, Git/GitHub, FastAPI, REST, WebSockets, eventos, SQLite, MCP, sistemas distribuidos, automatización; seguridad informática y criptografía (interés formativo).\n"
            "- **Motores gráficos:** Three.js, WebGL, visualización 3D, geometría computacional, shaders, representación de campos físicos y enseñanza científica interactiva.\n"
        ),
    },
    # --- 23.10 Inteligencia artificial y aprendizaje automático ---
    {
        "id": "domain-ai",
        "rel_path": "04_Engineering/AI & ML/Inteligencia Artificial y Aprendizaje Automático.md",
        "title": "Inteligencia Artificial y Aprendizaje Automático",
        "type": "knowledge-domain",
        "domain": "ai",
        "secondary_domains": ["computing", "mathematics", "astronomy"],
        "subregion": "Inteligencia artificial y ML",
        "status": "in-application",
        "learning_state": "in-application",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-computing", "relation": "requires", "justification": "Se apoya en ingeniería de software, Python y cómputo numérico."},
            {"target": "project-seraph", "relation": "supports", "justification": "Base de agentes, voz, visión, RAG y memoria cognitiva en SERAPH."},
            {"target": "project-astral-sentinels-spherex", "relation": "applies_to", "justification": "Autoencoders, embeddings espectrales y similitud coseno en datos astronómicos."},
        ],
        "body": (
            "# Inteligencia Artificial y Aprendizaje Automático\n\n"
            "## Subregiones\n"
            "- **Fundamentos:** aprendizaje supervisado/no supervisado, redes neuronales, optimización, descenso de gradiente, representaciones latentes, generalización y validación.\n"
            "- **Arquitecturas:** CNNs, Transformers, Autoencoders, Embeddings, modelos multimodales y generativos, LLMs, segmentación, reducción dimensional; aprendizaje por refuerzo (línea de interés).\n"
            "- **Visión artificial:** OpenCV, YOLO, MediaPipe, CLIP, detección, gestos, seguimiento de manos, profundidad y segmentación semántica.\n"
            "- **Lenguaje y voz:** STT, TTS, interpretación contextual, invocación de herramientas, agentes, memoria persistente, RAG, búsqueda semántica y grafos de conocimiento.\n"
            "- **IA científica:** descubrimiento de patrones, representaciones espectrales, imágenes astronómicas, asistencia matemática y simulación física.\n"
        ),
    },
    # --- 23.11 Neurociencia e inteligencia biológica ---
    {
        "id": "disc-neuroscience",
        "rel_path": "05_Research/Emerging & Neuroscience/Neurociencia e Inteligencia Biológica.md",
        "title": "Neurociencia e Inteligencia Biológica",
        "type": "discipline",
        "domain": "emerging-tech",
        "secondary_domains": ["ai"],
        "subregion": "Neurociencia exploratoria",
        "status": "exploratory-interest",
        "learning_state": "exploratory-interest",
        "epistemic_status": "unclassified",
        "relations": [
            {"target": "domain-ai", "relation": "related_to", "justification": "Interés conceptual en la relación entre inteligencia biológica y artificial."},
        ],
        "body": (
            "# Neurociencia e Inteligencia Biológica\n\n"
            "> [!warning] Área estrictamente exploratoria\n"
            "> Registrada únicamente como **interés interdisciplinario exploratorio**, no como proyecto neurocientífico consolidado ni área dominada.\n\n"
            "## Temas de exploración futura\n"
            "- Arquitectura neuronal, dendritas y axones, sinapsis, plasticidad sináptica, excitación e inhibición, pesos sinápticos y relación señal-ruido.\n"
            "- Procesamiento biológico de información, aprendizaje y memoria, neurociencia computacional, modelos matemáticos de neuronas, interfaces cerebro-computador y arquitecturas cognitivas.\n"
        ),
    },
    # --- 23.12 Ciencia de materiales, química y tecnologías emergentes ---
    {
        "id": "disc-materials-emerging",
        "rel_path": "05_Research/Emerging & Neuroscience/Ciencia de Materiales, Química y Tecnologías Emergentes.md",
        "title": "Ciencia de Materiales, Química y Tecnologías Emergentes",
        "type": "discipline",
        "domain": "emerging-tech",
        "secondary_domains": ["physics", "photonics", "engineering"],
        "subregion": "Materiales y tecnologías emergentes",
        "status": "exploratory-interest",
        "learning_state": "exploratory-interest",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-physics-fundamental", "relation": "requires", "justification": "Física atómica, estado sólido y cuántica fundamentan materiales avanzados y computación cuántica."},
            {"target": "domain-photonics", "relation": "related_to", "justification": "Materiales ópticos y fotónica integrada."},
        ],
        "body": (
            "# Ciencia de Materiales, Química y Tecnologías Emergentes\n\n"
            "> [!note] Nivel de avance diferenciado\n"
            "> Estas áreas y ramas futuras se mantienen explícitamente por debajo del nivel de avance de las disciplinas con trabajo académico o tecnológico documentado.\n\n"
            "## Líneas de estudio y vigilancia tecnológica\n"
            "- Química general, estructura atómica, enlaces químicos, interacciones moleculares.\n"
            "- Propiedades físicas de materiales, semiconductores, conductores/dieléctricos, materiales ópticos, materiales compuestos, nanotecnología, física del estado sólido.\n"
            "- Computación cuántica, física nuclear, instrumentación médica y tecnologías biomédicas.\n\n"
            "## Ramas futuras interdisciplinarias (`interés exploratorio de largo plazo`)\n"
            "- Biología molecular, genética, ingeniería genética y bioingeniería.\n"
        ),
    },
    # --- 23.4 Proyectos NASA Space Apps ---
    {
        "id": "project-nasa-2025",
        "rel_path": "06_Projects/NASA Space Apps 2025/Overview.md",
        "title": "NASA Space Apps 2025 — Simulación de N Cuerpos y Defensa Planetaria",
        "type": "research-project",
        "domain": "astronomy",
        "secondary_domains": ["physics", "mathematics", "computing", "engineering", "research"],
        "subregion": "Defensa planetaria y mecánica celeste",
        "status": "completed",
        "project_state": "completed",
        "epistemic_status": "experimental-result",
        "relations": [
            {"target": "domain-astronomy", "relation": "belongs_to", "justification": "Proyecto histórico en mecánica celeste y defensa planetaria."},
            {"target": "sim-orbits-nbody", "relation": "related_to", "justification": "Comparte modelado gravitacional de N cuerpos e integración numérica orbital."},
        ],
        "body": (
            "# NASA Space Apps 2025 — Simulación de N Cuerpos y Defensa Planetaria\n\n"
            "Proyecto histórico de trabajo científico y computacional.\n\n"
            "## Componentes desarrollados\n"
            "- Modelado gravitacional de N cuerpos y simulación de trayectorias de asteroides.\n"
            "- Evaluación de escenarios de impacto y análisis de mitigación mediante cambios de velocidad (Δv).\n"
            "- Modelado de escenarios físicos y visualización computacional.\n\n"
            "## Estado de archivos originales\n"
            "> [!warning] Pendiente de recuperación documental\n"
            "> Los parámetros físicos exactos, ecuaciones implementadas, código fuente y decisiones metodológicas originales "
            "quedan **pendientes de recuperación y verificación** a partir de los archivos del proyecto; no se fabrican cifras.\n"
        ),
    },
    {
        "id": "project-astral-sentinels-spherex",
        "rel_path": "06_Projects/NASA Space Apps 2026 - Astral Sentinels/Overview.md",
        "title": "NASA Space Apps 2026 — Astral Sentinels (Planet & SPHEREx)",
        "type": "research-project",
        "domain": "astronomy",
        "secondary_domains": ["ai", "computing", "physics", "research", "projects"],
        "subregion": "Astronomía computacional y SPHEREx",
        "status": "in-application",
        "project_state": "in-progress",
        "epistemic_status": "experimental-result",
        "relations": [
            {"target": "domain-astronomy", "relation": "belongs_to", "justification": "Línea principal de astronomía observacional y computacional."},
            {"target": "domain-ai", "relation": "applies_to", "justification": "Usa autoencoders, embeddings espectrales y similitud coseno."},
            {"target": "domain-computing", "relation": "applies_to", "justification": "Visor científico FITS y procesamiento multiespectral."},
        ],
        "body": (
            "# NASA Space Apps 2026 — Astral Sentinels (Planet & SPHEREx)\n\n"
            "También referida en conversaciones previas como *Planet X & Sphere X*.\n\n"
            "## Componentes trabajados\n"
            "- Visor científico de datos astronómicos y análisis de archivos FITS.\n"
            "- Procesamiento multiespectral de datos de SPHEREx y visualización temporal.\n"
            "- Embeddings de características espectrales mediante autoencoders, similitud coseno, comparación de píxeles y segmentación de regiones espectralmente similares.\n"
            "- Análisis de señales y luminosidad; integración futura prevista con datos JWST.\n\n"
            "## Parámetros históricos sujetos a recuperación y verificación\n"
            "> [!caution] Parámetros experimentales históricos — NO constantes universales\n"
            "- 102 canales espectrales de SPHEREx.\n"
            "- Embeddings de 64 dimensiones.\n"
            "- Umbral experimental de similitud coseno de `0.72`.\n"
            "- Conjunto de archivos FITS asociado con **IC 1805**.\n\n"
            "## Registros observacionales vinculados (pendientes de incorporación)\n"
            "- Observaciones astronómicas de **VV1343 Cas** (pendiente de cargar registros originales).\n"
            "- Observaciones astronómicas de **NGC 1027** (pendiente de cargar registros originales).\n"
        ),
    },
    # --- 23.3 Frey Láser (suspendido, sin specs inventadas) ---
    {
        "id": "project-frey-laser",
        "rel_path": "06_Projects/Frey Láser/Overview.md",
        "title": "Frey Láser",
        "type": "project",
        "domain": "photonics",
        "secondary_domains": ["physics", "electronics", "projects"],
        "subregion": "Proyectos láser",
        "status": "suspended",
        "project_state": "suspended",
        "epistemic_status": "unclassified",
        "relations": [
            {"target": "domain-photonics", "relation": "belongs_to", "justification": "Interés previo registrado en el área de láseres y fotónica."},
        ],
        "body": (
            "# Frey Láser\n\n"
            "> [!note] Registro honesto sin especificaciones inventadas\n"
            "> Se documenta únicamente el interés previo en proyectos láser (Frey Láser). "
            "No se declaran especificaciones técnicas no verificadas ni se marca el proyecto como terminado. "
            "Estado actual: **suspendido / pendiente de documentación por el autor**.\n"
        ),
    },
    # --- 23.6 Mezcladora industrial automatizada ---
    {
        "id": "project-industrial-mixer",
        "rel_path": "06_Projects/Mezcladora Industrial Automatizada/Overview.md",
        "title": "Mezcladora Industrial Automatizada",
        "type": "project",
        "domain": "engineering",
        "secondary_domains": ["electronics", "projects", "academic"],
        "subregion": "Automatización industrial",
        "status": "completed",
        "project_state": "completed",
        "epistemic_status": "experimental-result",
        "relations": [
            {"target": "domain-engineering-mechatronics", "relation": "belongs_to", "justification": "Proyecto académico previo de procesos mecánicos e industriales."},
            {"target": "acad-itm-ing-mecatronica", "relation": "related_to", "justification": "Vinculado a la formación en Ingeniería Mecatrónica."},
        ],
        "body": (
            "# Mezcladora Industrial Automatizada\n\n"
            "Proyecto académico previo en automatización de procesos industriales, integración de sensores/actuadores y validación de prototipo.\n\n"
            "## Documentación original\n"
            "Planos, esquemáticos y resultados técnicos quedan pendientes de incorporar si se recuperan los archivos académicos originales.\n"
        ),
    },
    # --- 23.14 Ecosistema de proyectos tecnológicos ---
    {
        "id": "project-seraph",
        "rel_path": "06_Projects/SERAPH/Overview.md",
        "title": "SERAPH — Ecosistema Científico y Tecnológico",
        "type": "project",
        "domain": "projects",
        "secondary_domains": ["ai", "computing", "engineering", "electronics", "mathematics", "physics"],
        "subregion": "Ecosistema SERAPH",
        "status": "in-application",
        "project_state": "in-progress",
        "epistemic_status": "established",
        "relations": [
            {"target": "project-seraph-neural-archive", "relation": "extends", "justification": "Neural Archive (Ophanim) es el segundo cerebro científico de SERAPH."},
            {"target": "project-seraph-droid", "relation": "related_to", "justification": "Manifestación física futura documentada del ecosistema SERAPH."},
            {"target": "project-solidcraft", "relation": "related_to", "justification": "Propuesta futura de integración CAD paramétrica."},
            {"target": "project-sim-bank", "relation": "related_to", "justification": "Banco transversal de simulaciones científicas verificadas."},
        ],
        "body": (
            "# SERAPH — Ecosistema Científico y Tecnológico\n\n"
            "Proyecto tecnológico central interdisciplinario.\n\n"
            "## Líneas de desarrollo\n"
            "- Inteligencia conversacional, personalidad, sistemas de voz, visión artificial y reconocimiento gestual.\n"
            "- Motores matemáticos, motores de simulación física y motores gráficos.\n"
            "- Memoria científica, [[06_Projects/SERAPH/Neural Archive/Overview|Neural Archive — Ophanim]], SERAPH Desktop y SERAPH Workspace.\n"
            "- Coordinación de herramientas, automatización científica, integración CAD ([[06_Projects/SolidCraft/Overview|SolidCraft]]), hardware ([[06_Projects/SERAPH Droid/Overview|SERAPH Droid]]) y arquitectura distribuida futura.\n"
        ),
    },
    {
        "id": "project-seraph-droid",
        "rel_path": "06_Projects/SERAPH Droid/Overview.md",
        "title": "SERAPH Droid",
        "type": "project",
        "domain": "projects",
        "secondary_domains": ["engineering", "electronics", "ai", "computing"],
        "subregion": "Robótica física SERAPH",
        "status": "proposal",
        "project_state": "proposal",
        "epistemic_status": "unclassified",
        "relations": [
            {"target": "project-seraph", "relation": "belongs_to", "justification": "Manifestación física planificada dentro del ecosistema SERAPH."},
            {"target": "domain-electronics", "relation": "requires", "justification": "Integra Raspberry Pi 5 8 GB, ESP32, potencia, amplificadores y controladores de actuadores."},
            {"target": "comp-robotics", "relation": "requires", "justification": "Requiere cinemática, control de actuadores, diseño mecánico e interacción humano-robot."},
        ],
        "body": (
            "# SERAPH Droid\n\n"
            "> [!info] Representación documental\n"
            "> Manifestación física proyectada de SERAPH. Esta ficha registra exclusivamente la arquitectura documental; no implementa control de hardware.\n\n"
            "## Componentes registrados\n"
            "- Cómputo y control embebido: **Raspberry Pi 5 de 8 GB** y **ESP32**.\n"
            "- Percepción y audio: cámara, micrófonos, parlantes y amplificadores.\n"
            "- Actuación y estructura: servomotores, controladores de actuadores, cabeza y torso robóticos, brazo robótico, base móvil y diseño mecánico.\n"
            "- Energía y fiabilidad: sistemas de alimentación, autonomía, gestión térmica e interacción humano-robot.\n"
        ),
    },
    {
        "id": "project-holographic-bench",
        "rel_path": "06_Projects/Banco Holográfico/Overview.md",
        "title": "Banco Holográfico de Simulaciones",
        "type": "project",
        "domain": "projects",
        "secondary_domains": ["photonics", "computing", "physics", "engineering"],
        "subregion": "Proyección óptica y visualización",
        "status": "in-progress",
        "project_state": "in-progress",
        "epistemic_status": "experimental-result",
        "relations": [
            {"target": "domain-photonics", "relation": "requires", "justification": "Exige precisión óptica para diferenciar reflexión Pepper's Ghost de holografía física."},
            {"target": "project-sim-bank", "relation": "applies_to", "justification": "Proyecta simulaciones matemáticas y físicas en entornos educativos."},
        ],
        "body": (
            "# Banco Holográfico de Simulaciones\n\n"
            "Proyecto orientado a la representación física y educativa de modelos científicos.\n\n"
            "> [!important] Precisión óptica obligatoria\n"
            "> Este proyecto distingue rigurosamente las **ilusiones ópticas de reflexión** (efecto *Pepper's Ghost* sobre acrílicos o PETG transparente) "
            "de la **holografía física** (registro y reconstrucción de frente de onda coherente por interferencia/difracción) "
            "y de los **sistemas volumétricos** de visualización.\n\n"
            "## Líneas de exploración registradas\n"
            "- Proyección mediante superficies transparentes: efecto Pepper's Ghost, geometrías piramidales, cápsulas ópticas, proyección envolvente y configuraciones de 360 grados.\n"
            "- Materiales y hardware: acrílicos, PETG transparente, pantallas, sistemas embebidos y control gestual.\n"
            "- Software: renderizado tridimensional, visualización matemática, proyección de simulaciones físicas e interacción educativa.\n\n"
            "## Registro de experimentos fallidos, limitaciones y rediseños\n"
            "- Espacio reservado para documentar con honestidad problemas de luminosidad, reflejos parásitos, interferencias visuales, pruebas fallidas y propuestas de rediseño conforme se registren.\n"
        ),
    },
    {
        "id": "project-solidcraft",
        "rel_path": "06_Projects/SolidCraft/Overview.md",
        "title": "SERAPH CAD Studio — SolidCraft",
        "type": "project",
        "domain": "projects",
        "secondary_domains": ["engineering", "computing", "ai"],
        "subregion": "CAD paramétrico futuro",
        "status": "proposal",
        "project_state": "proposal",
        "epistemic_status": "unclassified",
        "relations": [
            {"target": "project-seraph", "relation": "belongs_to", "justification": "Propuesta de integración CAD futura de SERAPH."},
            {"target": "domain-engineering-mechatronics", "relation": "applies_to", "justification": "Modelado paramétrico de componentes mecánicos y robóticos."},
        ],
        "body": (
            "# SERAPH CAD Studio — SolidCraft\n\n"
            "> [!note] Propuesta pendiente de implementación y validación\n"
            "> Registrado exclusivamente como especificación futura de integración; no desarrollado ni validado todavía dentro de esta intervención.\n\n"
            "## Capacidades propuestas\n"
            "- Diseño paramétrico, modelado CAD y geometría computacional.\n"
            "- Integración MCP, exportación **STEP** y **STL**, visualización **GLB** en Three.js.\n"
            "- Diseño asistido por lenguaje natural, edición por voz, modelado de componentes robóticos y exploración futura de **URDF** y **MJCF**.\n"
        ),
    },
    {
        "id": "project-sim-bank",
        "rel_path": "06_Projects/Simulaciones Científicas/Overview.md",
        "title": "Banco de Simulaciones Científicas",
        "type": "project",
        "domain": "projects",
        "secondary_domains": ["physics", "mathematics", "astronomy", "computing", "engineering"],
        "subregion": "Simulación científica verificable",
        "status": "in-application",
        "project_state": "in-progress",
        "epistemic_status": "established",
        "relations": [
            {"target": "project-seraph", "relation": "belongs_to", "justification": "Módulo transversal de modelado y simulación científica."},
            {"target": "comp-numerical-methods", "relation": "requires", "justification": "Toda simulación requiere métodos numéricos verificados y análisis de estabilidad."},
        ],
        "body": (
            "# Banco de Simulaciones Científicas\n\n"
            "Región especializada para modelos computacionales verificables.\n\n"
            "## Familias cubiertas\n"
            "- Movimiento de partículas, sistemas de N cuerpos, órbitas, leyes de Kepler, osciladores, ondas.\n"
            "- Campos vectoriales, electromagnetismo, mecánica clásica, sistemas de control, fluidos, relatividad especial.\n"
            "- Ecuaciones diferenciales, límites y continuidad, cálculo diferencial y ecuación de Schrödinger (línea de desarrollo).\n\n"
            "## Estándar documental obligatorio por simulación\n"
            "Cada simulación registrada debe especificar explícitamente:\n"
            "1. Ecuaciones gobernantes.\n"
            "2. Parámetros físicos y unidades.\n"
            "3. Método numérico de integración/discretización.\n"
            "4. Supuestos y dominio de validez.\n"
            "5. Limitaciones conocidas.\n"
            "6. Resultados verificables (invariantes, conservación, convergencia).\n"
        ),
    },
    {
        "id": "sim-orbits-nbody",
        "rel_path": "06_Projects/Simulaciones Científicas/Simulación de Órbitas y Problema de N Cuerpos.md",
        "title": "Simulación de Órbitas y Problema de N Cuerpos",
        "type": "concept",
        "domain": "physics",
        "secondary_domains": ["mathematics", "astronomy", "computing", "engineering", "projects"],
        "subregion": "Simulación orbital interdisciplinaria",
        "project": "project-sim-bank",
        "status": "in-application",
        "learning_state": "in-application",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-physics-fundamental", "relation": "applies_to", "justification": "Aplica gravitación newtoniana y conservación de energía/momento angular."},
            {"target": "comp-ode", "relation": "requires", "justification": "Sistema de EDO acopladas de segundo orden."},
            {"target": "comp-numerical-methods", "relation": "requires", "justification": "Integración numérica estable (RK4 / simplécticos) con control de error."},
            {"target": "domain-computing", "relation": "applies_to", "justification": "Implementación en Python (NumPy/SciPy) y visualización científica 3D."},
            {"target": "domain-astronomy", "relation": "applies_to", "justification": "Modelado de órbitas keplerianas y trayectorias en astrofísica."},
            {"target": "disc-aerospace-autonomous", "relation": "applies_to", "justification": "Mecánica orbital y trayectorias de defensa planetaria."},
        ],
        "body": (
            "# Simulación de Órbitas y Problema de N Cuerpos\n\n"
            "Ejemplo canónico de **entidad interdisciplinaria sin duplicación documental** (Sección 24): "
            "un único documento articula gravitación, EDO, métodos numéricos, Python, astrofísica, ingeniería aeroespacial y visualización científica.\n\n"
            "## Parámetros y criterios de verificación\n"
            "- **Ecuaciones:** interacción gravitacional newtoniana $\\ddot{\\mathbf{r}}_i = -G \\sum_{j \\ne i} m_j \\frac{\\mathbf{r}_i - \\mathbf{r}_j}{|\\mathbf{r}_i - \\mathbf{r}_j|^3}$.\n"
            "- **Unidades:** SI o unidades astronómicas consistentes (AU, años, masas solares).\n"
            "- **Métodos numéricos:** Runge-Kutta de orden 4 / integradores simplécticos (Velocity Verlet) para conservación de energía a largo plazo.\n"
            "- **Supuestos y limitaciones:** régimen newtoniano clásico (sin correcciones post-newtonianas ni colisiones inelásticas salvo extensión explícita).\n"
        ),
    },
    {
        "id": "project-future-devices",
        "rel_path": "06_Projects/Ecosistema de Dispositivos Futuros/Overview.md",
        "title": "Ecosistema de Dispositivos Futuros (Mapa Documental)",
        "type": "project",
        "domain": "projects",
        "secondary_domains": ["engineering", "electronics", "ai", "photonics"],
        "subregion": "Dispositivos futuros",
        "status": "exploratory-interest",
        "project_state": "proposal",
        "epistemic_status": "unclassified",
        "relations": [
            {"target": "project-seraph", "relation": "related_to", "justification": "Horizonte futuro de integración documental sin implementación física actual."},
        ],
        "body": (
            "# Ecosistema de Dispositivos Futuros (Mapa Documental)\n\n"
            "> [!warning] Solo representación documental\n"
            "> Esta ficha prepara la organización futura de documentación; **no implementa control físico ni drivers** en esta fase.\n\n"
            "## Categorías contempladas\n"
            "- Drones, vehículos autónomos y vehículos de control remoto.\n"
            "- Sistemas domóticos, iluminación inteligente y dispositivos IoT.\n"
            "- Robots adicionales, instrumentos científicos y sistemas de proyección holográfica.\n"
        ),
    },
    # --- 23.15 Formación académica y metodología científica ---
    {
        "id": "acad-unal-ing-fisica",
        "rel_path": "07_Academic/UNAL Ingeniería Física/Programa Ingeniería Física — UNAL.md",
        "title": "Ingeniería Física — Universidad Nacional de Colombia",
        "type": "knowledge-domain",
        "domain": "academic",
        "secondary_domains": ["physics", "mathematics", "photonics"],
        "subregion": "Formación universitaria UNAL",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-physics-fundamental", "relation": "related_to", "justification": "Formación troncal en física fundamental y aplicada."},
            {"target": "domain-mathematics", "relation": "requires", "justification": "Soporte matemático riguroso de la carrera."},
            {"target": "acad-scientific-methodology", "relation": "requires", "justification": "Rigor experimental y teórico transversal."},
        ],
        "body": (
            "# Ingeniería Física — Universidad Nacional de Colombia\n\n"
            "Región académica destinada a organizar asignaturas, temarios, prerrequisitos, talleres, exámenes, laboratorios, "
            "ejercicios, demostraciones, errores conceptuales, competencias, bibliografía y resultados académicos.\n\n"
            "## Estado documental\n"
            "Estructura lista para recibir asignaturas reales y registros de estudio sin fechas ni calificaciones inventadas.\n"
        ),
    },
    {
        "id": "acad-itm-ing-mecatronica",
        "rel_path": "07_Academic/ITM Ingeniería Mecatrónica/Programa Ingeniería Mecatrónica — ITM.md",
        "title": "Ingeniería Mecatrónica — Instituto Tecnológico Metropolitano",
        "type": "knowledge-domain",
        "domain": "academic",
        "secondary_domains": ["engineering", "electronics", "computing"],
        "subregion": "Formación universitaria ITM",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "domain-engineering-mechatronics", "relation": "related_to", "justification": "Núcleo de robótica, control, diseño mecánico y automatización."},
            {"target": "domain-electronics", "relation": "related_to", "justification": "Electrónica, sistemas digitales (FPGA/Basys 3/Vivado) y sistemas embebidos."},
        ],
        "body": (
            "# Ingeniería Mecatrónica — Instituto Tecnológico Metropolitano\n\n"
            "Región académica destinada a organizar asignaturas, laboratorios, proyectos de automatización, "
            "sistemas digitales/embebidos, competencias y registros de estudio.\n\n"
            "## Proyectos académicos vinculados\n"
            "- [[06_Projects/Mezcladora Industrial Automatizada/Overview|Mezcladora industrial automatizada]]\n"
        ),
    },
    {
        "id": "acad-scientific-methodology",
        "rel_path": "07_Academic/Metodología Científica y Epistemología.md",
        "title": "Metodología Científica y Epistemología",
        "type": "discipline",
        "domain": "academic",
        "secondary_domains": ["research", "physics", "mathematics"],
        "subregion": "Metodología y epistemología",
        "status": "in-training",
        "learning_state": "in-training",
        "epistemic_status": "established",
        "relations": [
            {"target": "project-phi", "relation": "applies_to", "justification": "Regula falsabilidad, consistencia matemática y registro honesto de contradicciones."},
        ],
        "body": (
            "# Metodología Científica y Epistemología\n\n"
            "Línea transversal que gobierna la calidad epistémica de todo Neural Archive.\n\n"
            "## Pilares\n"
            "- Formulación explícita de hipótesis y construcción de modelos desde primeros principios.\n"
            "- Falsabilidad, validación experimental, consistencia matemática y reproducibilidad.\n"
            "- Análisis de incertidumbre, evaluación crítica de resultados y lectura rigurosa de publicaciones científicas.\n"
        ),
    },
    {
        "id": "acad-outreach-teaching",
        "rel_path": "07_Academic/Divulgación y Enseñanza Científica.md",
        "title": "Divulgación y Enseñanza de Física y Matemáticas",
        "type": "discipline",
        "domain": "academic",
        "secondary_domains": ["physics", "mathematics", "computing"],
        "subregion": "Enseñanza y divulgación",
        "status": "in-application",
        "learning_state": "in-application",
        "epistemic_status": "established",
        "relations": [
            {"target": "project-holographic-bench", "relation": "related_to", "justification": "Visualización física y educativa de modelos científicos."},
            {"target": "project-sim-bank", "relation": "applies_to", "justification": "Simulaciones interactivas para enseñanza de cálculo y física."},
        ],
        "body": (
            "# Divulgación y Enseñanza de Física y Matemáticas\n\n"
            "Línea orientada a la comunicación clara, visualización matemática interactiva y enseñanza rigurosa "
            "de física y matemáticas mediante simulaciones verificadas.\n"
        ),
    },
]
