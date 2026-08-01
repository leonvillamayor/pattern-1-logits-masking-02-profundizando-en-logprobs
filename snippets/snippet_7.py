"""
Episodio 2: Logprobs en acción — depuración, auditoría y control de calidad.

Tres casos prácticos sobre la misma respuesta del modelo:
  1. Depuración: ¿por qué el modelo dudó entre dos tokens?
  2. Auditoría:  ¿qué tan seguro estaba al mencionar una entidad?
  3. QC:         ¿la respuesta pasa un umbral de confianza?
"""

from __future__ import annotations

import os
import math
from dataclasses import dataclass
from openai import OpenAI

# --- 1. Configuración del cliente -----------------------------------------
# export OPENAI_API_KEY=sk-...  (no hardcodeamos la clave)
client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])

PROMPT = (
    "¿En qué año se fundó la empresa Anthropic? "
    "Responde con un único número entero, sin texto extra."
)


# --- 2. Llamada con logprobs habilitados --------------------------------
def ask_with_logprobs(prompt: str, model: str = "gpt-4o-mini") -> dict:
    """Pide una respuesta y devuelve content + logprobs por token."""
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        max_tokens=8,            # basta para un número corto
        logprobs=True,           # activa logprobs del token elegido
        top_logprobs=5,          # y del top-5 alternativas
        temperature=0,
    )
    msg = resp.choices[0]
    return {
        "text": msg.message.content,
        "tokens": msg.logprobs.content,  # lista de ChatCompletionTokenLogprob
    }


# --- 3. Helpers para inspeccionar logprobs -------------------------------
def prob(logprob: float) -> float:
    """logprob -> probabilidad (base e)."""
    return math.exp(logprob)


@dataclass
class TokenInfo:
    token: str
    chosen_logprob: float
    chosen_prob: float
    top_alternatives: list[tuple[str, float]]


def to_token_info(token_logprob) -> TokenInfo:
    alts = [(t.token, t.logprob) for t in (token_logprob.top_logprobs or [])]
    return TokenInfo(
        token=token_logprob.token,
        chosen_logprob=token_logprob.logprob,
        chosen_prob=math.exp(token_logprob.logprob),
        top_alternatives=alts,
    )


# --- 4. Los tres casos de uso --------------------------------------------
def case_debug(toks: list[TokenInfo]) -> None:
    """CASO 1 · Depuración: localizar dónde 'dudó' el modelo."""
    print("\n[1] Depuración — ¿dónde dudó el modelo?")
    print("-" * 60)
    for i, t in enumerate(toks):
        # ¿Hay otra alternativa con prob parecida (>30% relativo)?
        rivals = [(s, p) for s, p in t.top_alternatives if p > t.chosen_logprob + math.log(0.3)]
        marker = " ← DUDÓ" if rivals else ""
        print(f"  pos {i}: {t.token!r:>6}  p={t.chosen_prob:.2f}{marker}")
        for alt_tok, alt_lp in rivals:
            print(f"           rival: {alt_tok!r}  p={math.exp(alt_lp):.2f}")


def case_audit(toks: list[TokenInfo]) -> float:
    """CASO 2 · Auditoría: confianza media en la respuesta."""
    print("\n[2] Auditoría — probabilidad media de los tokens emitidos")
    print("-" * 60)
    if not toks:
        return 0.0
    mean_prob = sum(t.chosen_prob for t in toks) / len(toks)
    min_prob = min(t.chosen_prob for t in toks)
    print(f"  tokens emitidos: {len(toks)}")
    print(f"  prob media : {mean_prob:.3f}")
    print(f"  prob mínima: {min_prob:.3f}  (token {min(toks, key=lambda t: t.chosen_prob).token!r})")
    return mean_prob


def case_quality_control(toks: list[TokenInfo], threshold: float = 0.80) -> bool:
    """CASO 3 · QC: alerta si CUALQUIER token cae por debajo del umbral."""
    print("\n[3] Control de calidad — umbral de confianza por token")
    print("-" * 60)
    weak = [t for t in toks if t.chosen_prob < threshold]
    if weak:
        print(f"  ⚠️  {len(weak)} token(s) por debajo de p={threshold}:")
        for t in weak:
            print(f"      {t.token!r}  p={t.chosen_prob:.3f}")
        return False
    print(f"  ✅ Todos los tokens superan p={threshold}")
    return True


# --- 5. Orquestación ------------------------------------------------------
def main() -> None:
    raw = ask_with_logprobs(PROMPT)
    info = [to_token_info(t) for t in raw["tokens"]]

    print("Respuesta cruda del modelo:", raw["text"])
    case_debug(info)
    mean_p = case_audit(info)
    ok = case_quality_control(info, threshold=0.80)

    print("\n[Resumen]")
    print(f"  texto             = {raw['text']!r}")
    print(f"  confianza media   = {mean_p:.3f}")
    print(f"  pasa QC (p≥0.80)  = {ok}")


if __name__ == "__main__":
    main()