"""
Episodio 2 — Pattern 1: Logits Masking
La intuición: logits, probabilidades y logprobs (analogía de la carrera).

Este script es un ejemplo didáctico, autocontenido y ejecutable.
No usa dependencias externas: solo la biblioteca estándar de Python.

Ejecutar:
    python episode_02_logits_probs_logprobs.py
"""

from __future__ import annotations

import math
from typing import Sequence


# ---------------------------------------------------------------------------
# Funciones núcleo (estables numéricamente)
# ---------------------------------------------------------------------------
def softmax(logits: Sequence[float]) -> list[float]:
    """Convierte logits en probabilidades que suman 1."""
    if not logits:
        raise ValueError("La lista de logits no puede estar vacía.")

    # Truco de estabilidad: restamos el máximo antes de exp().
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    z = sum(exps)
    return [e / z for e in exps]


def log_softmax(logits: Sequence[float]) -> list[float]:
    """Devuelve el logaritmo natural de softmax(logits), estable."""
    if not logits:
        raise ValueError("La lista de logits no puede estar vacía.")

    m = max(logits)
    # log-sum-exp estable
    lse = m + math.log(sum(math.exp(x - m) for x in logits))
    return [x - lse for x in logits]


# ---------------------------------------------------------------------------
# La analogía: una carrera con "tiempos raros"
# ---------------------------------------------------------------------------
def carrera_ejemplo() -> None:
    # Tres corredores. Sus "tiempos" no son segundos normales:
    # son logits. Un valor más alto = el modelo cree que ese token
    # es más probable. Los números pueden ser negativos, enormes o raros.
    corredores = ["Ana", "Bea", "Cris"]
    logits = [2.0, -1.0, 0.5]  # "tiempos raros" (logits crudos)

    # Paso 1: softmax() -> probabilidades de ganar la carrera (suman 1).
    probs = softmax(logits)

    # Paso 2: log_softmax() -> las mismas probabilidades, pero en escala log.
    log_probs = log_softmax(logits)

    # Comprobación de cordura: exp(logprob) debe coincidir con prob.
    recosntruccion = [math.exp(lp) for lp in log_probs]

    # Impresión bonita estilo "tabla de carrera"
    print(f"{'Corredor':<8} {'logit':>8} {'prob':>10} {'logprob':>10}")
    print("-" * 38)
    for nombre, z, p, lp in zip(corredores, logits, probs, log_probs):
        print(f"{nombre:<8} {z:>8.3f} {p:>10.4f} {lp:>10.4f}")
    print("-" * 38)
    print(f"Suma de probs = {sum(probs):.4f}  (debe ser ~1.0)")
    print(f"Suma de logprobs = {sum(log_probs):.4f}  (no suma 1, ¡es log!)")
    print()
    print("Comprobación: exp(logprob) ≈ prob")
    for nombre, p, lp, r in zip(corredores, probs, log_probs, recosntruccion):
        ok = math.isclose(p, r, rel_tol=1e-9)
        print(f"  {nombre}: prob={p:.6f}  exp(logprob)={r:.6f}  ✔" if ok else
              f"  {nombre}: prob={p:.6f}  exp(logprob)={r:.6f}  ✘")

    # Mini intuición final
    print()
    print("Intuición:")
    print("  • logit     -> la 'opinión cruda' del modelo (puede ser negativa).")
    print("  • prob      -> la opinión pasada a 'cuánto toca de 1' (softmax).")
    print("  • logprob   -> esa misma probabilidad, pero comprimida con log.")
    print("                Por eso logprobs son siempre <= 0 y suman NEGATIVO.")


if __name__ == "__main__":
    carrera_ejemplo()