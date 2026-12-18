"""Regression cases from spoken desktop sessions, no microphone, API key or personal vault."""
import asyncio
import json
import shutil
import subprocess
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app import providers
from app.cognitive.executive_engine import ExecutiveOperationalState, plan_executive_goal
from app.cognitive.semantic_planner import plan_with_llm, StructuredUnavailable
from app.cognitive.speech_hypotheses import (
    contextual_revision, quantities_conflict, sentence_relation, restore_terms,
)
from app.neural_archive.research_draft import research_draft


class TestSpeech(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.state = ExecutiveOperationalState()

    def test_transcribed_layout(self):
        for text in (
            "abril blog de no estar como de los juntos en tu ventana para que pueda tomar a puntes",
            "Abre el blog de notas y acomodarlo junto a tu ventana para que pueda tomar apuntes",
            "Abre el bloc de nota si acomoda lo junto a tu ventana para que pueda tomar apuntes",
            "¿Podrías abrir Notepad en la otra mitad de la pantalla?",
        ):
            goal = plan_executive_goal(providers.coherent_dictation(text), self.state)
            self.assertIsNotNone(goal, text)
            self.assertEqual([a.tool_name for a in goal.actions], ["os.launch_app","os.arrange_side_by_side"])
            self.assertEqual(goal.actions[1].args,dict(left_target="seraph",right_target="notepad"))
        self.assertIsNone(plan_executive_goal("No abras el bloc de notas ni lo pongas a la izquierda", self.state))

    def test_natural_concepts(self):
        for phrase in ("superficie de NPR", "superficie de NEPER", "superficie de n per"):
            self.assertIn("Enneper", providers.coherent_dictation(phrase))
        self.assertEqual(restore_terms("mi entrevista en NPR"), "mi entrevista en NPR")
        self.assertIn("concavidad", restore_terms("derivada y conc avidad"))
        self.assertIn("Mach-Zehnder",restore_terms("interferómetros de match sender"))
        self.assertIn("equis al cubo", restore_terms("derivada de, quizal cubo"))
        self.assertEqual(restore_terms("sensor con cavidad óptica"), "sensor con cavidad óptica")
        self.assertEqual(sentence_relation("Una señal del laboratorio", "Abre el bloc de notas"), "REEMPLAZA")
        self.assertEqual(sentence_relation("Una señal del laboratorio", "Y guarda el resultado en Obsidian"), "AMPLIA")
        self.assertTrue(quantities_conflict(["fija 0.5", "fija 0.7"]))
        self.assertFalse(quantities_conflict(["5,00", "5.0"]))

    def test_multi_domain_and_spoken_calculus(self):
        question = "Calcula la derivada de equis al cubo menos dos equis y muestra su concavidad. Luego abre el bloc de notas junto a tu ventana"
        goal = plan_executive_goal(question,self.state)
        self.assertEqual([a.tool_name for a in goal.actions],["calculus.analyze_function","os.launch_app","os.arrange_side_by_side"])
        self.assertEqual(goal.actions[0].args["expr"].replace(" ",""),"x**3-2*x")
        self.assertEqual(goal.actions[1].depends_on,[goal.actions[0].action_id])

    def test_quantity_clarification_only_changes_the_selected_value(self):
        from app.cognitive.speech_hypotheses import conflicting_values, resolve_value_reply
        request = "En 5.00 segundos cambia la frecuencia a 9 Hz"
        pairs = conflicting_values([request, "En 5 segundos cambia la frecuencia a 6 Hz"])
        self.assertEqual(pairs, [("9","6")])
        self.assertEqual(resolve_value_reply(request, pairs[0], "el segundo"), request.replace("9","6"))
        self.assertEqual(resolve_value_reply(request, pairs[0], "seis"), request.replace("9","6"))
        self.assertFalse(resolve_value_reply(request, pairs[0], "no, seis"))
        self.assertFalse(resolve_value_reply(request, pairs[0], "mejor abre Obsidian"))
        self.assertFalse(resolve_value_reply("9 a 6", pairs[0], "6"))

    def test_retrieval_without_opening(self):
        for utterance in (
            "Tengo que consultar mis apuntes de termodinámica. Averigua cuáles tengo en mi archivo sin abrirlos.",
            "Localiza nuestras notas sobre termodinámica en Obsidian sin mostrarlas.",
        ):
            goal = plan_executive_goal(utterance, self.state)
            self.assertEqual([a.tool_name for a in goal.actions], ["archive.search"])
            self.assertEqual(goal.actions[0].args["query"], "termodinamica")

    async def test_removes_generated_placeholders_from_retrieval(self):
        response = {"actions":[{"tool_name":"archive.search", "args":{
            "query":"tema", "filters":{"negation":"true"}, "limit":10}}]}
        with patch("app.cognitive.local_reasoning.local_json", return_value=json.dumps(response)):
            plan = await plan_with_llm("Quiero consultar mis apuntes sobre óptica física sin abrirlos",
                                        self.state,SimpleNamespace(),available_tools=["archive.search"],local_only=True)
        self.assertEqual(plan.actions[0]["args"],{"query":"optica fisica", "limit":8})

    async def test_long_request_and_malformed_plan(self):
        from app.cognitive.semantic_planner import _local_action_plan
        text = "Investiga " + ("un material óptico " * 65) + "y al final abre el documento."
        with patch("app.cognitive.local_reasoning.local_json", return_value="") as local:
            await _local_action_plan(text, ["archive.search"], self.state, "archive")
            self.assertIn(text, local.await_args.args[0])
        for response in ({"confidence":"probable"}, {"actions":[{}, "mal"]}, {"expected_visual_state":True}):
            stub = SimpleNamespace(generate_short=AsyncMock(return_value=json.dumps(response)))
            self.assertIsNone(await plan_with_llm(text,self.state,stub,available_tools=["archive.search"]))

    async def test_repair_preserves_valid_goals_in_malformed_draft(self):
        wrong = {"titulo":"Sensor", "texto":["entrada errónea"]*15, "objetivos":["Calibrar"]}
        fixed = {"texto":"La fase óptica en las dos ramas depende de la diferencia de caminos.",
                 "objetivos":["Comparar","Medir"]}
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json",
                   side_effect=[json.dumps(wrong), json.dumps(fixed)]):
            _, body, _ = await research_draft("Sensor con tres objetivos")
            self.assertIn("3. Medir",body)
            self.assertIn(fixed["texto"],body)
            self.assertNotIn("entrada errónea",body)

    async def test_candidate_selection(self):
        async def fast_source(_):
            return "abril blog de no estar"
        with patch.object(providers, "transcribe_gemini_audio", fast_source), \
             patch.object(providers._whisper_local, "available",return_value=True), \
             patch.object(providers,"_local_stt",AsyncMock(return_value="abre el bloc de notas")):
            self.assertEqual(await providers._recognize_with_fallback(bytes(32000)), "abre el bloc de notas")
        with patch.object(providers, "transcribe_gemini_audio", AsyncMock(return_value="")), \
             patch.object(providers._whisper_local, "available",return_value=True), \
             patch.object(providers,"_local_stt",AsyncMock(return_value="genera dos pulsos")):
            self.assertEqual(await providers._recognize_with_fallback(bytes(32000)), "genera dos pulsos")

    async def test_untrusted_rewrite_preserves_parameters(self):
        text = "No cambies 65 Hz en el espectro."
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json", return_value='{"texto":"Cambia 60 Hz en el espectro."}') as cloud:
            evidence = [{"candidates":[text],"disagreement":True}]
            self.assertEqual(await contextual_revision(text,evidence,"lab",use_cloud=False),text)
            cloud.assert_not_called()
            self.assertEqual(await contextual_revision(text,evidence,"lab",use_cloud=True),text)

    async def test_unauthorized_cloud_never_called(self):
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json") as cloud, \
             patch("app.cognitive.local_reasoning.local_json",return_value='{"actions":[{"tool_name":"archive.search","args":{"query":"espejos"}}]}') as local:
            plan = await plan_with_llm("Encuentra mis apuntes sobre espejos", self.state, providers=SimpleNamespace(),
                                       available_tools=["archive.search"],local_only=True)
            self.assertEqual(plan.actions[0]["tool_name"],"archive.search")
            self.assertEqual(local.await_count,1)
            cloud.assert_not_called()

    async def test_plan_fills_effect(self):
        provider = SimpleNamespace(generate_short=AsyncMock(return_value=json.dumps({
            "actions":[{"tool_name":"os.launch_app","args":{"app_name":"notepad"}}]})))
        plan = await plan_with_llm("Abre el bloc de notas junto a tu ventana",self.state,provider,
                                   available_tools=["os.launch_app","os.arrange_side_by_side"])
        self.assertEqual(plan.actions[-1]["tool_name"],"os.arrange_side_by_side")
        self.assertEqual(plan.actions[-1]["depends_on"],[plan.actions[0]["action_id"]])

    async def test_offline_physics(self):
        with patch("app.cognitive.semantic_planner._call_gemini_structured_json",side_effect=StructuredUnavailable("429")):
            title, body, _ = await research_draft("Mach-Zehnder para medir deformación mecánica con cuatro objetivos")
            self.assertIn("deformación", title)
            self.assertIn("4. Delimitar", body)
            self.assertIn("varepsilon",body)

    @unittest.skipUnless(shutil.which("node"), "Node requerido para Three.js")
    def test_actual_three_motion(self):
        from app.cognitive.scientific_scene import compile_scientific_scene
        from app.cognitive.sci3d_tools import _surface_with_motion
        payload = compile_scientific_scene({"title":"Ensayo","representation_type":"parametric_surface",
            "objects":[dict(id="sheet",type="parametric_surface",x_expr="u",y_expr="v",z_expr="u**2 + v**2",
                            u_range=[-1,1],v_range=[-1,1])]})
        scene = _surface_with_motion(payload, "Haz que una partícula recorra esa superficie")
        self.assertEqual(len([g for g in scene["geometries"] if g["kind"]=="particles"]),1)
        script = """
        import {buildOrUpdateDynamicGroup,applyTemporalInterpolation} from './app/static/sci3d_renderer.js';
        import fs from 'node:fs';
        const payload=JSON.parse(fs.readFileSync(0,'utf8'));
        const {group}=buildOrUpdateDynamicGroup(null,payload);
        const body=group.children.find(c=>c.userData.kind==='particles').userData.spheres[0];
        const points=new Set();
        for (const t of [0,.25,.5,.75,1]){
          applyTemporalInterpolation(group,t);
          if (!body.visible || !body.position.toArray().every(Number.isFinite)) throw Error('invalid body');
          points.add(body.position.toArray().join(','));
        }
        if (points.size < 4) throw Error('missing motion');
        """
        output = subprocess.run(["node","--input-type=module","-e",script],cwd=Path(__file__).resolve().parents[1],
                                input=json.dumps(scene).encode(),capture_output=True,timeout=15)
        self.assertEqual(output.returncode,0,output.stderr.decode(errors="replace")[-850:])
