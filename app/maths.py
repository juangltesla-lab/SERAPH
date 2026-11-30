"""Fachada compatible de representación matemática y verbal natural."""
from .cognitive.math_repr import DERIVATIVE_LINE, RAW_TEX, TOKENS, render_mathml_batch, represent
from .cognitive.verbal import has_forbidden_speech_artifacts, latex_to_natural_spanish, validate_speech_text


def translate(formulas: list[dict]) -> list[dict]:
    rendered = render_mathml_batch(formulas)
    output = []
    for item, res in zip(formulas, rendered, strict=True):
        speech = ""
        if res.get("valid"):
            speech, bad = validate_speech_text(latex_to_natural_spanish(item["latex"]))
            if bad:
                speech = ""
        output.append({"mathml": res.get("mathml", ""), "speech": speech})
    return output


async def present(source: str, *, spoken_override: str | None = None) -> dict:
    return await represent(source, spoken_override=spoken_override)
