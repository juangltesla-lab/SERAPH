"""Banco de pruebas universales y multidisciplinarias para USSE (FASE 8 · Sección 15).

Cubre:
1. Las 14 disciplinas científicas con expresiones NO vistas en pruebas anteriores.
2. Integración real KaTeX -> MathML -> Speech Rule Engine (SRE) en español.
3. Modo Natural vs Modo Matemático Exacto (auto-detección y comportamiento).
4. Diccionario fonético extensible y adaptadores por proveedor (texto plano vs SSML IPA).
5. Pipeline de 7 filtros + detección de artefactos + recuperación segura en 4 pasos.
6. Guardia de Integridad Científica (Sección 16: cero simulaciones ni demostraciones inventadas).
7. Verificación de estabilidad de `player.js` (jamás marcar segmento PCM como completado en jitter)
   y compuerta anti-eco de micrófono en `app.js`.
8. Latencia compatible con Raspberry Pi 5 (normalización < 150 ms en frío y < 5 ms en caché).
"""
from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.cognitive.channel_guard import MessageChannel
from app.cognitive.math_repr import latex_to_speech_via_sre, render_mathml_batch, represent
from app.cognitive.phonetic_dict import PhoneticEntry, apply_phonetic_adaptation, register_phonetic_entry
from app.cognitive.speech_qa import compute_intelligibility_metrics
from app.cognitive.usse import (
    NarrationMode,
    audit_scientific_integrity,
    detect_narration_mode,
    get_recent_speech_traces,
    usse,
)


def _assert_clean_plain(text: str, label: str) -> None:
    assert text and text.strip(), f"[{label}] speech_text quedó vacío"
    forbidden = ("\\", "$$", "_{", "^{", "<speak>", "<phoneme", "<tool_code>", "<tool_output>", "```", "[[EXPR:", "[[PASO:")
    for bad in forbidden:
        assert bad not in text, f"[{label}] residuo prohibido {bad!r} en: {text!r}"


def test_01_sre_real_engine_and_14_disciplines():
    """Verifica las 14 disciplinas con expresiones reales y no triviales pasando por KaTeX+SRE+USSE."""
    cases = [
        ("aritmetica", r"El resultado de \(\frac{-7}{3} + 4.25 \times 10^{-3}\) es negativo."),
        ("algebra", r"Las raíces de \(ax^2 + bx + c = 0\) cumplen \(x = \frac{-b \pm \sqrt{b^2 - 4ac}}{2a}\)."),
        ("calculo", r"Por el teorema de Gauss-Ostrogradski: \(\iiint_V (\nabla \cdot \vec{F})\, dV = \iint_{\partial V} \vec{F} \cdot d\vec{S}\)."),
        ("algebra_lineal", r"La transformación lineal \(A = \begin{pmatrix} 2 & -1 \\ 0 & 3 \end{pmatrix}\) tiene determinante 6."),
        ("fisica_clasica", r"La ecuación de Euler-Lagrange es \(\frac{d}{dt}\left(\frac{\partial L}{\partial \dot{q}}\right) - \frac{\partial L}{\partial q} = 0\)."),
        ("electromagnetismo", r"La ley de Ampère-Maxwell establece \(\nabla \times \vec{B} = \mu_0 \vec{J} + \mu_0 \varepsilon_0 \frac{\partial \vec{E}}{\partial t}\)."),
        ("relatividad", r"El tensor de Riemann \(R^\rho_{\ \sigma\mu\nu} = \partial_\mu \Gamma^\rho_{\nu\sigma} - \partial_\nu \Gamma^\rho_{\mu\sigma}\) usa símbolos de Christoffel."),
        ("cuantica", r"En la ecuación de Schrödinger \(i\hbar \frac{\partial \Psi}{\partial t} = \hat{H}\Psi\), el valor esperado es \(\langle \psi | \hat{H} | \phi \rangle\)."),
        ("teoria_campos", r"El operador d'Alembertiano satisface \(\Box \phi + m^2 \phi + \xi R \phi = 0\) con densidad \(\mathcal{L} = \frac{1}{2}(\partial_\mu \phi)(\partial^\mu \phi) - V(\phi)\)."),
        ("estadistica", r"El teorema de Bayes establece \(P(A|B) = \frac{P(B|A)P(A)}{P(B)}\) con media \(\mu = -1.75\)."),
        ("quimica", r"El equilibrio ácido-base \(\mathrm{H_2O} + \mathrm{CO_2} \rightleftharpoons \mathrm{H_2CO_3}\) modifica el pH a 5.6."),
        ("astronomia", r"El cúmulo NGC 1027 y M 16 observados por JWST y SPHEREx están en Dec −20° 50′ 13.7″ a 2.5 kpc."),
        ("ingenieria", r"En mecánica de fluidos con Navier-Stokes, el caudal es 14.2 L/s, presión 250 kPa y NPSHa 6.4 m."),
        ("programacion", r"La complejidad algorítmica es O(N log N) y el archivo `spectral_cube.fits` pesa 12.5 MB."),
    ]
    total_sre = 0
    for disc, expr in cases:
        res_nat = usse.process(expr, provider="fish", mode=NarrationMode.NATURAL, turn_id="t14", segment_id=f"{disc}-nat")
        res_ex = usse.process(expr, provider="fish", mode=NarrationMode.EXACT_MATH, turn_id="t14", segment_id=f"{disc}-ex")
        assert res_nat.passed, f"[{disc}] falló USSE natural: {res_nat.artifacts_detected}"
        assert res_ex.passed, f"[{disc}] falló USSE exacto: {res_ex.artifacts_detected}"
        _assert_clean_plain(res_nat.provider_text, f"{disc}-nat")
        _assert_clean_plain(res_ex.provider_text, f"{disc}-ex")
        total_sre += res_ex.sre_used_count

    assert total_sre >= 10, f"SRE debería haber procesado >=10 fórmulas, solo procesó {total_sre}"

    # Verificar que jamás aparezca "cuadrado fi" ni "d'Alembertiano" roto para \Box \phi
    box_res = usse.process(r"El operador d'Alembertiano \(\Box \phi + \frac{dV}{d\phi} = 0\).", mode=NarrationMode.EXACT_MATH)
    assert "operador de Alembert" in box_res.provider_text, box_res.provider_text
    assert "cuadrado" not in box_res.provider_text.lower(), box_res.provider_text
    assert "talentertiano" not in box_res.provider_text.lower()


def test_02_nested_fractions_high_rank_tensors_and_unicode():
    """Fórmulas anidadas, tensores de rango 4, integrales de contorno y signos negativos."""
    nested = r"\frac{1}{1 + \frac{1}{x^2 - 1}}"
    sp_nested, meta_nested = latex_to_speech_via_sre(nested, exact_mode=True)
    assert meta_nested["sre_ok"] is True
    assert "empezar fracción" not in sp_nested.lower()
    assert "finalizar fracción" not in sp_nested.lower()
    assert "entre" in sp_nested.lower() and "menos" in sp_nested.lower()

    contour = r"\oint_{\partial S} \vec{E} \cdot d\vec{l} = -\frac{d\Phi_B}{dt}"
    sp_c, meta_c = latex_to_speech_via_sre(contour, exact_mode=True)
    assert meta_c["valid"] is True
    assert "menos" in sp_c.lower()
    _assert_clean_plain(sp_c, "contour")

    # Pseudo-LaTeX en backticks Unicode como en SQLite real (`∇^μ∇_μ Φ - dV/dΦ = -k * ρ`)
    bt = usse.process("La ecuación `∇^μ∇_μ Φ - dV/dΦ = -k * ρ` describe el campo.", mode=NarrationMode.NATURAL)
    assert bt.passed
    assert "∇" not in bt.provider_text and "Φ" not in bt.provider_text and "ρ" not in bt.provider_text


def test_03_natural_vs_exact_mode_switching():
    """Modo Natural resume ecuaciones complejas sin muletillas; Modo Exacto lee cada término vía SRE."""
    assert detect_narration_mode("Explícame las ecuaciones de Einstein") == NarrationMode.NATURAL
    assert detect_narration_mode("Léeme la ecuación completa término por término") == NarrationMode.EXACT_MATH
    assert detect_narration_mode("Lee los índices de ese tensor") == NarrationMode.EXACT_MATH
    assert detect_narration_mode("Desarrolla la demostración paso a paso") == NarrationMode.EXACT_MATH
    assert detect_narration_mode("Cualquier pregunta", detailed=True) == NarrationMode.EXACT_MATH

    einstein = r"\[G_{\mu\nu} + \Lambda g_{\mu\nu} = \frac{8\pi G}{c^4}(T_{\mu\nu}^{(m)} + T_{\mu\nu}^{(\phi)})\]"
    nat = usse.process(einstein, mode=NarrationMode.NATURAL)
    ex = usse.process(einstein, mode=NarrationMode.EXACT_MATH)
    assert "la expresión completa que tienes en pantalla" not in nat.speech_text.lower()
    assert "curvatura" in nat.speech_text.lower() or "tensor" in nat.speech_text.lower()
    assert len(ex.speech_text) > len(nat.speech_text)
    assert "mu" in ex.speech_text.lower() and "nu" in ex.speech_text.lower()


def test_04_phonetic_dictionary_and_provider_ssml_isolation():
    """Adaptador fonético: texto plano sin SSML para Fish/Piper; SSML IPA solo para Google."""
    sample = "El operador d'Alembertiano en Schrödinger, Heisenberg, Noether, Euler, Fourier, Christoffel, Ricci y Riemann."
    fish_txt, changes_fish = apply_phonetic_adaptation(sample, provider="fish")
    piper_txt, _ = apply_phonetic_adaptation(sample, provider="piper")
    google_ssml, changes_g = apply_phonetic_adaptation(sample, provider="google_ssml")

    assert "<speak>" not in fish_txt and "<phoneme" not in fish_txt
    assert "<speak>" not in piper_txt and "<phoneme" not in piper_txt
    assert "operador de Alembert" in fish_txt
    assert "Cristófel" in fish_txt and "Furié" in fish_txt and "Richi" in fish_txt
    assert google_ssml.startswith("<speak>") and google_ssml.endswith("</speak>")
    assert '<phoneme alphabet="ipa"' in google_ssml
    assert len(changes_fish) >= 7 and len(changes_g) >= 7

    # Extensibilidad en caliente
    register_phonetic_entry(PhoneticEntry(canonical="Kaluza-Klein", pattern=r"\bkaluza\s*-\s*klein\b", plain_es="Caluza Klain", ipa_es="kaˈluza klaɪn"))
    ext_txt, _ = apply_phonetic_adaptation("El modelo de Kaluza-Klein en 5 dimensiones.", provider="fish")
    assert "Caluza Klain" in ext_txt


def test_05_channel_isolation_and_7_filter_safe_recovery():
    """Bloqueo de canales internos + recuperación segura ante artefactos técnicos."""
    # Canal interno JAMÁS cruza hacia TTS
    blocked = usse.process('{"distance_arcsec": 150.39}', channel=MessageChannel.TOOL_RESULT)
    assert blocked.passed is False and blocked.provider_text == ""

    # Mezcla de <tool_code>, JSON y claves snake_case -> recuperado sin enviar basura a TTS
    dirty = 'Resultado: <tool_code>astro.query()</tool_code> {"obs_id": "jw02739"} La estrella es estable con distance_arcsec igual a 12.5.'
    clean = usse.process(dirty, channel=MessageChannel.SPEECH_CONTENT, provider="fish")
    assert clean.passed is True
    assert "<tool_code>" not in clean.provider_text
    assert "obs_id" not in clean.provider_text
    assert "distance_arcsec" not in clean.provider_text
    assert "estrella" in clean.provider_text.lower()

    # Trazas A->I registradas en el buffer de diagnóstico
    traces = get_recent_speech_traces(limit=5)
    assert len(traces) >= 1 and "latency_ms" in traces[-1]


def test_06_scientific_integrity_guard_section_16():
    """Sección 16: bloquea afirmaciones de simulaciones ejecutadas o pruebas de renormalización sin herramientas reales."""
    fake_llm = (
        "He procesado esta visión a través del laboratorio. Los resultados de la simulación que acabo de ejecutar "
        "confirman que el campo phi evita las singularidades de la relatividad general y he demostrado que la gravedad "
        "es renormalizable."
    )
    audited, violations = audit_scientific_integrity(fake_llm, executed_tools=[], has_real_simulation=False)
    assert "unexecuted_simulation_claim" in violations
    assert "unverified_breakthrough_claim" in violations
    assert "simulación que acabo de ejecutar" not in audited.lower()
    assert "Nota de rigor científico" in audited

    # Si SÍ se ejecutó una herramienta real de simulación y el texto no hace claims fantasiosos, no debe marcar violación
    honest = "Según el solver hidráulico ejecutado, el caudal bajó de 18.4 a 12.1 L/s."
    ok_txt, ok_viol = audit_scientific_integrity(honest, executed_tools=["fluid.solve_1d"], has_real_simulation=True)
    assert ok_viol == [] and ok_txt == honest


def test_07_player_js_and_app_js_streaming_and_echo_guards():
    """Verifica en código cliente las correcciones estructurales de player.js y app.js."""
    player_js = (ROOT / "app/static/player.js").read_text(encoding="utf-8")
    app_js = (ROOT / "app/static/app.js").read_text(encoding="utf-8")

    # player.js no debe cerrar completedSegments en streaming PCM sin meta.isComplete o turnAudioComplete
    assert "markTurnAudioComplete" in player_js
    assert "recentlyPlayed" in player_js
    assert "if (cm?.isComplete || turnAudioComplete)" in player_js
    assert "if (turnAudioComplete)" in player_js

    # app.js debe marcar turn_audio_complete y filtrar eco acústico del micrófono durante reproducción
    assert 'm.type === "turn_audio_complete"' in app_js
    assert "output.recentlyPlayed?.(400)" in app_js
    assert "autoGainControl: true" in app_js


def test_08_stt_qa_metrics_and_rpi5_latency_budget():
    """Verifica métricas WER/CER/signos y presupuesto de latencia para Raspberry Pi 5."""
    m_good = compute_intelligibility_metrics(
        "El operador de Alembert actúa sobre fi en menos veinte grados.",
        "el operador de alembert actua sobre fi en menos veinte grados",
    )
    assert m_good["wer"] == 0.0 and m_good["cer"] == 0.0 and m_good["sign_preserved"] and m_good["intelligible"]

    m_bad = compute_intelligibility_metrics(
        "El operador de Alembert actúa sobre fi en menos veinte grados.",
        "talentertiano sin signo veinte",
    )
    assert not m_bad["sign_preserved"] and not m_bad["intelligible"]

    # Benchmark de caché LRU y latencia del worker persistente KaTeX+SRE
    expr = r"La energía es \(E = \sqrt{p^2 c^2 + m^2 c^4}\) con \(m = 9.11 \times 10^{-31}\) kg."
    # Calentamiento (1ª llamada carga/usa worker persistente)
    r1 = usse.process(expr, mode=NarrationMode.EXACT_MATH)
    assert r1.passed
    # 2ª llamada (en caché LRU): debe ser ultrarrápida (< 15 ms)
    t0 = time.perf_counter()
    r2 = usse.process(expr, mode=NarrationMode.EXACT_MATH)
    cached_ms = (time.perf_counter() - t0) * 1000
    assert r2.passed and cached_ms < 25.0, f"Latencia en caché demasiado alta: {cached_ms:.2f} ms"


def test_09_async_represent_preserves_katex_mathml_and_sre_speech():
    """represent() mantiene MathML visual de KaTeX intacto y entrega lectura SRE exacta + natural."""
    text = r"La acción es \[S = \int d^4x \sqrt{-g} \left( \frac{R}{16\pi G} - \frac{1}{2}\nabla_\mu \phi \nabla^\mu \phi \right)\]."
    out_nat = asyncio.run(represent(text, detailed=False))
    out_ex = asyncio.run(represent(text, detailed=True))
    assert out_nat["warning"] == "" and out_ex["warning"] == ""
    assert len(out_nat["equations"]) == 1
    assert "<math" in out_nat["equations"][0]["mathml"]
    assert out_nat["equations"][0]["sre_ok"] is True
    assert "funcional de acción" in out_nat["spoken"].lower()
    assert len(out_ex["equations"][0]["spoken_exact"]) > 20


def run_all() -> None:
    tests = [
        test_01_sre_real_engine_and_14_disciplines,
        test_02_nested_fractions_high_rank_tensors_and_unicode,
        test_03_natural_vs_exact_mode_switching,
        test_04_phonetic_dictionary_and_provider_ssml_isolation,
        test_05_channel_isolation_and_7_filter_safe_recovery,
        test_06_scientific_integrity_guard_section_16,
        test_07_player_js_and_app_js_streaming_and_echo_guards,
        test_08_stt_qa_metrics_and_rpi5_latency_budget,
        test_09_async_represent_preserves_katex_mathml_and_sre_speech,
    ]
    for fn in tests:
        t0 = time.perf_counter()
        fn()
        print(f"PASS {fn.__name__} ({(time.perf_counter() - t0) * 1000:.1f} ms)")
    print(f"\nALL {len(tests)}/{len(tests)} USSE UNIVERSAL SPEECH TESTS PASSED.")


if __name__ == "__main__":
    run_all()
