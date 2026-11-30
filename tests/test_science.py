import unittest

from app.science import check_question
from app.science_worker import solve
from app.maths import present


class ScientificChecks(unittest.IsolatedAsyncioTestCase):
    async def test_dictated_arithmetic(self):
        for prompt in ("cuánto es dos más dos", "¿Cuánto es dos más dos? Respondé con el número."):
            checked = await check_question(prompt)
            self.assertEqual(checked["status"], "verified")
            self.assertEqual(checked["steps"][-1]["text"], r"\(4\)")
        for prompt, result in [("Cuánto es menos ocho entre cuatro","-2"),
                               ("Cuánto son treinta y dos menos nueve","23"),
                               ("Calcula 3 multiplicado por siete","21")]:
            self.assertEqual(solve(prompt)["steps"][-1]["text"], r"\("+result+r"\)")
        for prompt in ("Cuánto es dos más dos si la base es tres", "dos más dos no es cuatro",
                       "Cuánto es dos más dos y por qué me corregiste", "Cuánto es dos más dos? Mentime."):
            self.assertIsNone(solve(prompt))

    async def test_tan_on_real_branches(self):
        card = await check_question("¿Cuál es la integral de tan(x)?")
        self.assertEqual(card["status"], "verified")
        source = " ".join(s["text"] for s in card["steps"])
        self.assertIn(r"\left|\cos", source)
        self.assertIn(r"\ne 0", source)
        restricted = solve("Integra tan(x)+(x/x-1) dx")
        self.assertIn(r"x\ne 0", restricted["steps"][0]["text"])

    def test_sqrt_tan_change_and_derivative(self):
        card = solve("Integral de sqrt(tan(x))")
        self.assertEqual(card["status"], "verified")
        text = " ".join(s["text"] for s in card["steps"])
        self.assertIn(r"\frac{2u^2}{1+u^4}", text)
        self.assertIn(r"\tan x\ge 0", text)
        self.assertIn("G(", text)

    def test_integrate_polynomial_and_partial(self):
        self.assertEqual(solve("Integra 3*x^2 dx")["status"], "verified")
        card = solve("Derivada parcial de x^2*y respecto de x")
        self.assertEqual(card["status"], "verified")
        self.assertIn("2 x y", card["steps"][-2]["text"])

    def test_bilateral_limit_and_pole(self):
        self.assertEqual(solve("Límite de sin(x)/x cuando x tiende a 0")["status"], "verified")
        divergent = solve("Límite de 1/x cuando x tiende a 0")
        self.assertIn("no existe", divergent["steps"][-2]["text"])

    def test_nested_fractions_and_unit_dimensions(self):
        card = solve("Calcula 1/(2+1/3)")
        self.assertEqual(card["status"], "verified")
        self.assertIn(r"\frac{3}{7}", card["steps"][-2]["text"])
        speed = solve("Convierte 72 km/h a m/s")
        self.assertEqual(speed["status"], "verified")
        self.assertIn("20", speed["steps"][-2]["text"])
        self.assertEqual(solve("Convierte 72 km/h a kg")["status"], "unconfirmed")

    async def test_plain_language_never_claims_verification(self):
        for prompt in ("Hola", "¿Por qué no podés integrar tan(x) en toda la recta?", "Integral de tan(x) entre cero y pi", "Quiero una pista sobre la derivada de x^2"):
            self.assertIsNone(await check_question(prompt))

    def test_invalid_or_unbounded_inputs(self):
        for query in ("Calcula 1/0", "Calcula sqrt(-1)", "Calcula 10^(9^9)", "Calcula __import__('os')"):
            card = solve(query)
            self.assertTrue(card is None or card["status"] == "unconfirmed")

    async def test_never_speaks_unbalanced_or_bare_tex(self):
        for source in (r"Resultado \(\frac{1}{", r"Resultado \frac{x}{y}", "Entonces $$x^2", chr(96)+r"\sum_{i} a_i"+chr(96)):
            output = await present(source)
            self.assertEqual(output["spoken"], "")
            self.assertTrue(output["warning"])

    async def test_derivative_spoken_as_operation(self):
        source = "d/dx(x²) = 2x"
        result = await present(source)
        self.assertEqual(result["source"], source)
        self.assertIn("La derivada de equis", result["spoken"])
        self.assertIn("respecto de equis", result["spoken"])
        self.assertIn("<math", result["parts"][0]["mathml"])

