"""Reconoce solicitudes explícitas y ejecuta el CAS en un proceso cancelable."""
import asyncio
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Forma intencionalmente cerrada: una mención de una fórmula dentro de otra
# pregunta nunca debe adquirir la verificación de un problema diferente.
EXPRESSION = r"[a-z0-9.+*/^()\s\-]+"
VARIABLE = r"[xyzt]"
LIMIT_POINT = r"[+-]?(?:\d+(?:\.\d+)?|inf|pi)"
UNIT = r"[a-zA-Z0-9*·/^²³]+"
SLOTS = asyncio.Semaphore(2)
SMALL_NUMBERS = ("cero uno dos tres cuatro cinco seis siete ocho nueve diez once doce trece catorce quince "
                 "dieciseis diecisiete dieciocho diecinueve veinte veintiuno veintidos veintitres veinticuatro "
                 "veinticinco veintiseis veintisiete veintiocho veintinueve").split()
CARDINALS = {word: value for value, word in enumerate(SMALL_NUMBERS)}
for tens, word in enumerate("treinta cuarenta cincuenta sesenta setenta ochenta noventa".split(), start=3):
    CARDINALS[word] = tens * 10
    CARDINALS.update({word+" y "+SMALL_NUMBERS[i]: tens*10+i for i in range(1,10)})
CARDINALS["cien"] = 100
CARDINAL_WORD = re.compile(r"\b(?:"+"|".join(sorted(CARDINALS, key=len, reverse=True))+r")\b")
OPERATORS = {"dividido entre": "/", "dividido por": "/", "multiplicado por": "*",
             "por": "*", "entre": "/", "mas": "+", "menos": "-"}
OP_WORD = re.compile(r"\b(?:"+"|".join(OPERATORS)+r")\b")
FORMAT_SUFFIX = re.compile(r"(?:\s*[?,.;!]\s*|\s+)(?:(?:responde|contesta)\s+(?:solo\s+)?con\s+(?:el|un)\s+numero|solo el numero)(?:\s+por favor)?$")


def dictated_number(query):
    question = FORMAT_SUFFIX.sub("", query)
    match = re.fullmatch(r"(?:cuanto (?:es|son|da)|calcula|evalua)\s+(.+)", question)
    if not match:
        return None
    body = match[1]
    if question == query and not (CARDINAL_WORD.search(body) or OP_WORD.search(body)):
        return None
    # Solo aritmética completa. «y» se consume únicamente dentro de un cardinal.
    expression = CARDINAL_WORD.sub(lambda item: str(CARDINALS[item[0]]), body)
    expression = OP_WORD.sub(lambda item: OPERATORS[item[0]], expression)
    if re.fullmatch(r"[0-9+\-*/().^\s]+", expression):
        return ("short_number", expression)
    return None


def normalize(text):
    text = text.replace("²", "^2").replace("³", "^3").replace("π", "pi").replace("−", "-").strip()
    text = "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))
    return text.strip(" ¿?¡!.").strip()


def request_for(question):
    if len(question) > 350:
        return None
    query = normalize(question)
    conversion = re.fullmatch(rf"(?i:converti|convierte|convertir|convierte de|pasa)\s+([+-]?\d{{1,10}}(?:[.,]\d{{1,9}})?)\s*({UNIT})\s+(?i:a|en)\s+({UNIT})", query)
    if conversion:
        return ("units", *conversion.groups())
    query = query.lower().replace("×", "*").replace("÷", "/")
    dictated = dictated_number(query)
    if dictated:
        return dictated
    query = re.sub(r"^(?:cual es|halla|hallar|calcula(?:r)?|resuelve|resolvé)\s+(?=(?:la |el )?(?:integral|derivada|limite))", "", query)
    query = re.sub(r"^(?:la|el)\s+", "", query)
    query = query.replace("raiz cuadrada de la tangente de equis", "sqrt(tan(x))").replace("tangente de equis", "tan(x)")
    query = re.sub(r"\braiz\s*\(", "sqrt(", query)
    differential = re.fullmatch(rf"(?:integral (?:de )?|integra(?:r)? )({EXPRESSION}?)(?:\s*d({VARIABLE}))?", query)
    if differential:
        expression, variable = differential.groups()
        return ("integral", expression.strip(), variable or "")
    derivative = re.fullmatch(rf"(?:derivada(?: parcial)? (?:de )?|deriva )({EXPRESSION}?)(?:\s+(?:respecto (?:a|de)|con respecto (?:a|de))\s+({VARIABLE}))?", query)
    if derivative:
        expression, variable = derivative.groups()
        return ("derivative", expression.strip(), variable or "")
    limit = re.fullmatch(rf"limite (?:de )?({EXPRESSION})\s+cuando\s+({VARIABLE})\s+(?:tiende a|se acerca a)\s+({LIMIT_POINT})", query)
    if limit:
        return ("limit", *limit.groups())
    numeric = re.fullmatch(rf"(?:calcula|calcular|evalua|cuanto es|aproxima)\s+({EXPRESSION})", query)
    if numeric:
        return ("number", numeric[1])
    return None


def unconfirmed(reason):
    return {"status": "unconfirmed", "steps": [
        {"role": "comprobacion", "text": reason, "brief": reason}
    ]}


async def check_question(question):
    if request_for(question) is None:
        return None
    async with SLOTS:
        worker_env = {"PATH": os.environ.get("PATH", ""), "SystemRoot": os.environ.get("SystemRoot", ""),
                      "PYTHONUTF8": "1", "TEMP": os.environ.get("TEMP", ""), "TMP": os.environ.get("TMP", "")}
        python = sys.executable
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            # Un venv Windows normalmente lanza un redirector y luego el intérprete.
            # Arrancar el intérprete mismo permite terminar el cálculo al cancelar.
            worker_env["__PYVENV_LAUNCHER__"] = sys.executable
            python = sys._base_executable
        proc = subprocess.Popen(
            [python, "-B", "-m", "app.science_worker"], cwd=ROOT,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            env=worker_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        communication = asyncio.create_task(asyncio.to_thread(proc.communicate, question.encode("utf-8")))
        try:
            out, _ = await asyncio.wait_for(asyncio.shield(communication), 12)
            if proc.returncode:
                return unconfirmed("El motor simbólico no pudo completar esta comprobación.")
            return json.loads(out)
        except TimeoutError:
            return unconfirmed("El cálculo superó el límite de 12 segundos. Probá una expresión más corta.")
        finally:
            if proc.poll() is None:
                proc.kill()
            await communication

