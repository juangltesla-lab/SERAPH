import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from app.cognitive.audio_filters import classify_audio_segment
from app.cognitive.executive_engine import ExecutiveCycleRunner, ExecutiveOperationalState, plan_executive_goal
from app.cognitive.viz_engine import update_dynamic_simulation
from app.neural_archive.engine import NeuralArchiveEngine
from app.neural_archive.tools import register_neural_archive_tools
from app.tools import ToolRegistry, ToolSpec, tool_registry


class Session:
    def __init__(self):
        self.active_simulation = None
        self.app_state = SimpleNamespace(last_lab_simulation=None)
        self.executive = ExecutiveOperationalState()
        self.ack = True
        self.sent = []

    def _ensure_executive(self):
        return self.executive

    async def _dispatch_ui_events(self, events):
        self.sent.extend(events)
        return [dict(ok=self.ack, action=e["action"]) for e in events if e.get("require_ack")]


class TestGrounded(unittest.IsolatedAsyncioTestCase):
    def test_new_scene_does_not_inherit_fourier_or_its_confirmation(self):
        self.state.sync_canonical_lab_artifact({
            "simulation_id": "fft-1", "kind": "fourier_generative", "version": 17,
            "parameters": [{"key": "K_modes", "value": 50}],
        }, visibility=True)
        scene = self.state.sync_canonical_lab_artifact({
            "scene_id": "surface-2", "representation_type": "surface_constrained",
        }, renderer="webgl_3d")
        self.assertEqual(scene["artifact_id"], "surface-2")
        self.assertEqual(scene["scientific_kind"], "surface_constrained")
        self.assertFalse(scene["simulation_id"])
        self.assertFalse(scene["controls"])
        self.assertFalse(scene["visibility"])
        self.assertIsNone(scene["last_verified_revision"])
        self.assertEqual(scene["revision"], 1)

    def setUp(self):
        self.session = Session()
        self.state = self.session.executive
        self.reg = ToolRegistry()
        register_neural_archive_tools(self.reg, ToolSpec)
        self.ctx = dict(session=self.session, executive_state=self.state)
        self.opened = []

    def vault(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        (root / "vault").mkdir()
        engine = NeuralArchiveEngine(vault_root=root/"vault", state_dir=root/"state", start_watcher=False)
        self.addCleanup(engine.stop_watcher)
        self.ctx["archive_engine"] = engine

        def open_note(target, **kwargs):
            note = engine.read_note(kwargs["note_id"])["note"]
            self.opened.append(note["note_id"])
            return dict(note, active_file=note["rel_path"], ok=True, confirmed=True, visible=self.session.ack)

        engine.open_note = open_note
        return engine

    async def execute(self, user, *, verified=True):
        if "archive_engine" in self.ctx:
            self.state.title_catalog = self.ctx["archive_engine"].indexer.title_catalog()
        goal = plan_executive_goal(user, self.state)
        self.assertIsNotNone(goal, user)
        archive = self.reg

        class Registry:
            async def execute(self, name, *args, **kwargs):
                if name.startswith("archive."):
                    assert "archive_engine" in args[1]
                    return await archive.execute(name, *args, **kwargs)
                assert name.startswith(("simulation.", "sci3d.", "scene."))
                return await tool_registry.execute(name, *args, **kwargs)

        out = await ExecutiveCycleRunner(Registry(), self.state).execute_goal(goal, self.ctx)
        self.assertEqual(out["verified"], verified, out["reply"][:400])
        return out

    async def test_new_subject_beats_pending_and_active_simulation(self):
        out = await self.execute("Quiero estudiar una señal aperiódica formada por dos pulsos gaussianos separados temporalmente. Me interesa observar su transformada de Fourier y cómo podemos reconstruirla progresivamente utilizando sus componentes espectrales. Llévame al laboratorio y ejecútalo.")
        self.assertEqual(self.session.active_simulation["math_object"], "two_shifted_gaussian_pulses")
        self.assertNotIn("RMSE", out["spoken_reply"])
        await self.execute("Quiero visualizar una superficie de N per en tres dimensiones. Coloca sobre ella una partícula que siga una curva paramétrica contenida en la superficie y deja visible su trayectoria.")
        event = next(e for e in self.session.sent if e["action"] == "sci3d_load")
        spec = (event.get("payload") or event.get("scene"))["spec"]
        self.assertEqual(spec["objects"][1]["parent_object_id"], "enneper_0")

    async def test_spoken_geometry_and_visibility_after_signal(self):
        await self.execute("Genera una señal cuya frecuencia aumenta cuadráticamente durante 6 segundos, con envolvente gaussiana. Muéstrame el espectrograma.")
        await self.execute("Superpón ambas señales y reproduce la evolución.")
        old = self.session.active_simulation
        await self.execute("Ahora cambiemos de tema. Muéstrame una superficie de NPR en tres dimensiones con una partícula recorriendo una trayectoria contenida en ella.")
        original = self.session._sci3d_store.active_payload
        self.assertIn("Enneper", original["title"])
        self.assertEqual(self.state.canonical_lab_artifact["renderer"], "webgl_3d")
        self.assertTrue(self.session.sent[-1]["verify_motion"])
        await self.execute("Ok, pero no veo la partícula.")
        scene = self.session._sci3d_store.active_payload
        self.assertEqual(original["scene_id"], scene["scene_id"])
        self.assertGreater(scene["revision"], original["revision"])
        particles = [g for g in scene["geometries"] if g["kind"] == "particles"]
        self.assertEqual(len(particles), 1)
        self.assertGreater(len({tuple(f["positions"][0]) for f in particles[0]["frames"]}), 5)
        self.assertEqual(particles[0]["metadata"]["parent_object_id"], "enneper_0")
        attempted = await tool_registry.execute("simulation.update_parameters", {"parameters":{"duration":2}}, self.ctx)
        self.assertFalse(attempted["ok"])
        self.assertEqual(old["id"], self.session.active_simulation["id"])

    async def test_live_control_names_multiple_edits(self):
        await self.execute("Genera una señal cuya frecuencia aumenta cuadráticamente durante 6 segundos. Muéstrame el espectrograma.")
        before = self.session.active_simulation["id"]
        await self.execute("Fija la frecuencia inicial en 7 Hz y lleva la frecuencia final a 42 Hz")
        current = self.session.active_simulation
        self.assertEqual(before, current["id"])
        values = {p["key"]:p["value"] for p in current["parameters"]}
        self.assertEqual([values["f0"],values["f1"]],[7,42])

    async def test_project_repairs_missing_objectives_without_touching_previous_scene(self):
        self.vault()
        self.state.sync_canonical_lab_artifact({"id":"old","kind":"chirp"}, visibility=True)
        draft = dict(titulo="Sensor interferométrico", texto="La respuesta del interferómetro depende de la diferencia de camino óptico.", objetivos=["Calibrar", "Comparar"])
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json",
                   side_effect=[json.dumps(draft),json.dumps({"objetivos":["Calibrar","Estimar el ruido"]})]) as generate:
            await self.execute("Organiza una investigación sobre sensores ópticos basados en interferómetros de Mach-Zehnder. Incluye fundamentos físicos y tres objetivos. Guárdala dentro de Photonics y déjame ver el documento de Obsidian.")
        self.assertEqual(generate.await_count, 2)
        saved = self.ctx["archive_engine"].read_note(self.opened[-1])["note"]
        self.assertIn("3. Estimar el ruido", saved["body"])
        self.assertIn("2. Comparar", saved["body"])
        await self.execute("Pues no la veo, tío. ¿Puedes abrirla?")
        self.assertEqual(self.opened[-1], saved["note_id"])

    async def test_no_quota_gets_optical_model_locally(self):
        self.vault()
        self.session.privacy_local_only = True
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json") as cloud:
            await self.execute("Organiza una investigación sobre sensores ópticos basados en interferómetros de Mach-Zehnder, incluye fundamentos físicos y tres objetivos. Guárdala en fotónica y déjame viendo el documento en Obsidian.")
            cloud.assert_not_called()
        saved = self.ctx["archive_engine"].read_note(self.opened[-1])["note"]
        self.assertIn("cuadratura", saved["body"])
        self.assertIn("3. Cuantificar", saved["body"])

    async def test_no_resurrection_after_archive_failure(self):
        self.vault()
        self.state.sync_canonical_lab_artifact({"id":"old","kind":"chirp"}, visibility=True)
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json", return_value="{}"), \
             patch("app.cognitive.local_reasoning.local_json",return_value="{}"):
            await self.execute("Organiza una investigación sobre sensores ópticos de temperatura. Incluye fundamentos y tres objetivos. Déjame viendo el documento en Obsidian.", verified=False)
        self.assertIsNotNone(self.state.pending_research)
        self.state._recent_domain = "windows"
        result = await self.execute("Pero ábrelo, ábrelo.",verified=False)
        self.assertIn("no se guardó",result["reply"])
        self.assertFalse(self.opened)
        draft = dict(titulo="Termometría", texto="La temperatura modifica el índice de refracción del cristal.",objetivos=["Medir","Calibrar","Comparar"])
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json",return_value=json.dumps(draft)):
            await self.execute("No, pero quiero que eso lo anotes, por favor, en Obsidian en la sección de fotónica")
        self.assertTrue(self.opened)
        self.assertIsNone(self.state.pending_research)

    async def test_chirp(self):
        await self.execute("Genera una señal cuya frecuencia aumenta cuadráticamente con el tiempo durante seis segundos, aplícale una envolvente gaussiana y muéstrame su espectro y espectrograma.")
        first = self.session.active_simulation
        peaks = first["computed_metrics"]["stft_peak_hz"]
        self.assertLess(peaks[10], peaks[-10])
        self.assertEqual(first["computed_metrics"]["samples"], 768)
        await self.execute("Invierte la evolución temporal. Conserva la señal original para compararlas.")
        rev = self.session.active_simulation
        self.assertEqual(first["id"], rev["id"])
        self.assertNotEqual(first["svg"], rev["svg"])
        self.assertGreater(rev["version"], first["version"])
        self.assertLess(rev["computed_metrics"]["reversal_difference"], 1e-8)
        await self.execute("No lo veo, ahora superpón ambas señales y reproduce la evolución.")
        self.assertTrue(self.session.active_simulation["running"])

    async def test_fourier_edit_and_wrong_target(self):
        await self.execute("Genera la transformada de Fourier de dos pulsos gaussianos desplazados.")
        first = self.session.active_simulation
        await self.execute("Reduce el número de componentes espectrales a cinco.")
        await self.execute("Ahora aumenta progresivamente hasta cien componentes espectrales y duplica el ancho del primer pulso.")
        updated = self.session.active_simulation
        self.assertEqual(first["id"], updated["id"])
        self.assertEqual(updated["frames"][0]["k_modes"], 5)
        self.assertEqual(updated["frames"][-1]["k_modes"], 100)
        self.assertAlmostEqual(self.state.active_simulation["parameters"]["sigma1"], 0.7)
        from app.cognitive.tool_pertinence import tool_pertinence_guard
        verdict = tool_pertinence_guard.evaluate("simulation.update_parameters", {"parameters":{"K_modes":50}},
                user_text="Muéstrame una superficie de Enneper", executive_state=self.state)
        self.assertFalse(verdict.allowed)

    async def test_named_target_wins_and_background_is_not_visible(self):
        e = self.vault()
        e.create_research_line("Mecánica cuántica")
        target = e.create_research_line("Álgebra lineal")
        await self.execute("Quisiera que abroas un poco la parte de mecánica cuántica, porfa")
        self.session.ack = False
        result = await self.execute("Mecánica cuántica. Ahora álgebra lineal también, porque va a ser necesario.", verified=False)
        self.assertEqual(self.opened[-1], target["note_id"])
        self.assertIn("primer plano", result["reply"])

    async def test_different_titles_do_not_open_first_result(self):
        e = self.vault()
        e.create_research_line("Resonancia acústica de placas")
        e.create_research_line("Resonancia acústica de tubos")
        await self.execute("Abre la investigación de resonancia acústica por favor", verified=False)
        self.assertEqual(self.opened, [])

    def test_no_claim_without_tool(self):
        from app.cognitive.executive_engine import verify_executive_claims
        for answer in ("Abro el bloc de notas en este instante.", "**Operación ejecutada:** Actualización de parámetros con compare=True"):
            self.assertFalse(verify_executive_claims(answer, [], self.state)["ok"])

    async def test_project_followup(self):
        e = self.vault()
        e.create_research_line("Álgebra lineal")
        await self.execute("Abre el de álgebra lineal porfa")
        old = self.opened[-1]
        draft = dict(titulo="Interferometría de Mach-Zehnder", texto="La diferencia de camino óptico determina el desfase entre los brazos.", objetivos=["Calibrar", "Comparar", "Cuantificar"])
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json", return_value=json.dumps(draft)):
            await self.execute("Vamos a crear una investigación de Mach-Zender para medir deformaciones. Organízala en fotónica, plantea fundamentos y tres objetivos. Déjame viendo el documento.")
        self.assertNotEqual(self.opened[-1], old)
        await self.execute("¿Me la puedes abrir, porfa? ¿Me puedes mostrar?")
        self.assertEqual(self.opened[-1], self.opened[-2])
        draft = dict(texto="### Fuentes de incertidumbre\n\nVariaciones de temperatura y ruido del detector.", conceptos=["coherencia óptica"])
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json", return_value=json.dumps(draft)):
            out = await self.execute("Añádele una sección de incertidumbre experimental a la investigación de fotónica y vincula coherencia óptica.", verified=False)
        note = e.read_note(self.opened[-1])["note"]
        self.assertIn("Cuantificar", note["body"])
        self.assertIn("incertidumbre", note["body"])
        self.assertIn("Sin coincidencia", out["reply"])
        self.assertEqual(note["domain"], "photonics")

    async def test_diffraction(self):
        e = self.vault()
        e.create_research_line("Transformada de Fourier")
        q = ("Quiero comenzar una investigación sobre la difracción de la luz. Primero establece el modelo de Fraunhofer. "
             "Construye una simulación interactiva donde pueda modificar el ancho de la rendija, longitud de onda y distancia. "
             "Una vez comprobado crea un proyecto en Neural Archive dentro de fotónica y registra las ecuaciones. Vincúlalo con Fourier y finalmente muéstrame el documento en Obsidian.")
        self.session.ack = False
        await self.execute(q, verified=False)
        self.assertEqual(len(e.indexer.title_catalog()), 1)
        self.session.ack = True
        await self.execute(q)
        self.assertIn("[[05_Research/", e.read_note(self.opened[-1])["note"]["body"])
        sim = self.session.active_simulation
        updated = update_dynamic_simulation(sim["id"], {"width_um": 120})
        self.assertLess(updated["computed_metrics"]["first_minimum_mm"], sim["computed_metrics"]["first_minimum_mm"])

    def test_side_by_side(self):
        goal = plan_executive_goal("Fue una notificación de mi PC. Abre por favor el bloc de notas y organízalo al lado de tu interfaz.", self.state)
        self.assertEqual([a.tool_name for a in goal.actions], ["os.launch_app", "os.arrange_side_by_side"])
        self.assertEqual(goal.actions[1].depends_on, [goal.actions[0].action_id])

    def test_tone(self):
        from app.providers import coherent_dictation
        self.assertEqual(coherent_dictation("La con cavidad y los puntos de inflexión"), "La concavidad y los puntos de inflexión")
        self.assertEqual(coherent_dictation("Un sensor con cavidad óptica"), "Un sensor con cavidad óptica")
        t = np.arange(5120)/16000
        tone = np.sin(2*np.pi*880*t)*6000
        self.assertEqual(classify_audio_segment(tone.astype("<i2").tobytes()).sound_type, "notification_tone")
        mixed = tone + np.sin(2*np.pi*190*t)*6500
        self.assertNotEqual(classify_audio_segment(mixed.astype("<i2").tobytes()).sound_type, "notification_tone")
