"""
Pattern 17: LLM-as-Judge — Episodio 1
Ventajas, límites y trampas comunes del patrón LLM-as-Judge.

Este script ilustra las CUATRO ventajas estructurales del patrón
usando un juez externo (LLM) que evalúa respuestas de un modelo
generativo contra un criterio definido por el usuario.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Protocol


# ---------------------------------------------------------------------------
# 1. Abstracciones del dominio
# ---------------------------------------------------------------------------

class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True)
class Rubric:
    """Criterio de evaluación estructurado que el juez debe aplicar."""
    name: str
    criteria: tuple[str, ...]
    passing_threshold: float = 0.7


@dataclass
class Judgment:
    verdict: Verdict
    score: float
    reasoning: str
    rubric_hits: list[str] = field(default_factory=list)

    def is_reliable(self) -> bool:
        """Trampa 1: respuestas tibias (ni pass ni fail claros)."""
        return self.verdict is not Verdict.INCONCLUSIVE


# ---------------------------------------------------------------------------
# 2. Protocolo del juez (abstracción para swap de proveedores)
# ---------------------------------------------------------------------------

class Judge(Protocol):
    def evaluate(self, prompt: str, response: str, rubric: Rubric) -> Judgment: ...


# ---------------------------------------------------------------------------
# 3. Implementación de referencia: juez determinista para el ejemplo.
#    En producción se sustituye por un cliente real (OpenAI, Anthropic, ...).
# ---------------------------------------------------------------------------

class HeuristicJudge:
    """
    Juez simulacro que demuestra las 4 ventajas estructurales:

      A) Escalabilidad        — evalúa miles de respuestas sin coste marginal humano.
      B) Consistencia         — mismo prompt + misma rubric => mismo score.
      C) Explicabilidad       — devuelve 'rubric_hits' por criterio cumplido.
      D) Adaptabilidad        — basta cambiar 'Rubric' para reorientar el juicio.
    """

    def evaluate(self, prompt: str, response: str, rubric: Rubric) -> Judgment:
        if not response.strip():
            return Judgment(
                verdict=Verdict.INCONCLUSIVE,
                score=0.0,
                reasoning="Respuesta vacía: no hay evidencia para juzgar.",
            )

        hits = [c for c in rubric.criteria if c.lower() in response.lower()]
        score = len(hits) / len(rubric.criteria)

        # Trampa 2: el juez herda sesgos del prompt; registrarlos es clave.
        reasoning = (
            f"Criterios acertados: {len(hits)}/{len(rubric.criteria)}. "
            f"Prompt sensible a sesgo de posición: '{prompt[:40]}...'"
        )

        verdict = (
            Verdict.PASS if score >= rubric.passing_threshold else Verdict.FAIL
        )

        try:
            return Judgment(verdict, score, reasoning, hits)
        except Exception as exc:  # noqa: BLE001
            # Trampa 3: parseos frágiles del JSON devuelto por el LLM.
            return Judgment(Verdict.INCONCLUSIVE, 0.0, f"Error de parseo: {exc}")


# ---------------------------------------------------------------------------
# 4. Cliente LLM-as-a-judge con API real (placeholder; requiere API key).
# ---------------------------------------------------------------------------

def call_remote_judge(prompt: str, response: str, rubric: Rubric) -> Judgment:
    """
    Esqueleto de integración con un proveedor real.
    Actívalo sólo si 'OPENAI_API_KEY' está presente en el entorno.
    """
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError(
            "Falta OPENAI_API_KEY; usa HeuristicJudge para el ejemplo offline."
        )

    # En un artículo real aquí iría un cliente 'openai.OpenAI(...)' con
    # response_format={"type": "json_object"} y tools para forzar el schema.
    raise NotImplementedError  # placeholder consciente


# ---------------------------------------------------------------------------
# 5. Demostración: las 4 ventajas + 3 trampas
# ---------------------------------------------------------------------------

def demo() -> None:
    rubric = Rubric(
        name="respuesta-educativa",
        criteria=("ejemplo", "definición", "riesgo"),
        passing_threshold=0.66,
    )

    samples = [
        ("¿Qué es XSS?",
         "XSS es una inyección de código. Ejemplo: <script>. Riesgo: robo de sesión."),
        ("¿Qué es XSS?",
         "Es un ataque web."),
        ("¿Qué es XSS?",
         ""),  # trampa 1
    ]

    judge: Judge = HeuristicJudge()

    # Ventaja B — consistencia: misma entrada => mismo juicio siempre.
    first = judge.evaluate(samples[0][0], samples[0][1], rubric)
    again = judge.evaluate(samples[0][0], samples[0][1], rubric)
    assert first == again, "El juez debe ser determinista"

    for prompt, response in samples:
        j = judge.evaluate(prompt, response, rubric)
        # Ventaja C — explicabilidad: serializable, auditable.
        print(json.dumps({
            "prompt": prompt,
            "verdict": j.verdict.value,
            "score": round(j.score, 2),
            "reliable": j.is_reliable(),
            "rubric_hits": j.rubric_hits,
        }, ensure_ascii=False))

    # Ventaja D — adaptabilidad: nueva rubric, cero cambio de código.
    new_rubric = Rubric("tono-amigable", ("hola", "gracias"), 0.5)
    print("Adaptado a nueva rubric:", new_rubric.name)


if __name__ == "__main__":
    demo()