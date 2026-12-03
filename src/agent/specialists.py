
"""Especialistas del agente de análisis de sentimientos."""

from __future__ import annotations

from src.agent.config import ConfigAgente, obtener_config

from src.agent.schemas import (
    DecisionRuta,
    ResultadoEspecialista,
)

from src.agent.tools import (
    HerramientasAgente,
    ErrorHerramienta,
)


class EspecialistasAgente:
    """Ejecuta flujos especializados según la ruta."""

    def __init__(
        self,
        config: ConfigAgente | None = None
    ) -> None:

        self.config = config or obtener_config()

        self.herramientas = HerramientasAgente(
            self.config
        )

    def _ejecutar_herramienta(
        self,
        decision: DecisionRuta,
        especialista: str,
        herramienta: str,
        argumentos: dict,
    ) -> ResultadoEspecialista:

        if self.config.max_tool_calls < 1:

            return ResultadoEspecialista(
                ruta=decision.ruta,
                estado="error",
                especialista=especialista,
                mensaje=(
                    "Se alcanzó el límite de "
                    "herramientas permitidas."
                ),
            )

        try:

            datos = self.herramientas.ejecutar(
                nombre=herramienta,
                argumentos=argumentos,
            )

            return ResultadoEspecialista(
                ruta=decision.ruta,
                estado="ok",
                especialista=especialista,
                herramienta=herramienta,
                datos=datos,
                llamadas_herramientas=1,
            )

        except ErrorHerramienta as exc:

            return ResultadoEspecialista(
                ruta=decision.ruta,
                estado="error",
                especialista=especialista,
                herramienta=herramienta,
                mensaje=str(exc),
                llamadas_herramientas=1,
            )

    def analizar_resena(
        self,
        decision: DecisionRuta
    ) -> ResultadoEspecialista:

        return self._ejecutar_herramienta(
            decision=decision,
            especialista="analisis_sentimientos",
            herramienta="clasificar_sentimiento",
            argumentos={
                "texto": decision.texto,
            },
        )

    def explicar_nlp(
        self,
        decision: DecisionRuta
    ) -> ResultadoEspecialista:

        return self._ejecutar_herramienta(
            decision=decision,
            especialista="procesamiento_nlp",
            herramienta="procesar_texto",
            argumentos={
                "texto": decision.texto,
            },
        )

    def explicar_metricas(
        self,
        decision: DecisionRuta
    ) -> ResultadoEspecialista:

        return self._ejecutar_herramienta(
            decision=decision,
            especialista="evaluacion_modelo",
            herramienta="consultar_metricas",
            argumentos={},
        )

    def solicitar_informacion(
        self,
        decision: DecisionRuta
    ) -> ResultadoEspecialista:

        return ResultadoEspecialista(
            ruta=decision.ruta,
            estado="requiere_informacion",
            especialista="control_solicitudes",
            mensaje=(
                "Por favor, proporciona el texto de "
                "la reseña que deseas analizar o procesar."
            ),
        )

    def controlar_alcance(
        self,
        decision: DecisionRuta
    ) -> ResultadoEspecialista:

        return ResultadoEspecialista(
            ruta=decision.ruta,
            estado="fuera_de_alcance",
            especialista="control_alcance",
            mensaje=(
                "Mi especialidad es el análisis de "
                "sentimientos de reseñas de productos "
                "en español, el procesamiento NLP "
                "y las métricas del modelo."
            ),
        )

    def ejecutar(
        self,
        decision: DecisionRuta
    ) -> ResultadoEspecialista:

        especialistas = {
            "analisis": self.analizar_resena,
            "nlp": self.explicar_nlp,
            "metricas": self.explicar_metricas,
            "informacion_incompleta": (
                self.solicitar_informacion
            ),
            "fuera_de_alcance": self.controlar_alcance,
        }

        especialista = especialistas[decision.ruta]

        return especialista(decision)
