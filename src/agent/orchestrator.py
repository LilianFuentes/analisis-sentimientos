
"""Orquestador del agente inteligente de sentimientos."""

from __future__ import annotations
import math

from datetime import datetime, timezone
from time import perf_counter
from uuid import uuid4
import json
from typing import Any

from openai import OpenAIError

from src.agent.config import (
    ConfigAgente,
    obtener_config,
)

from src.agent.llm_client import (
    ClienteLLM,
    ErrorLLM,
)

from src.agent.router import (
    RouterAgente,
    ErrorRouter,
)

from src.agent.specialists import EspecialistasAgente

from src.agent.schemas import (
    RespuestaAgente,
    ResultadoEspecialista,
)

from src.agent.prompts import (
    PROMPT_RESPUESTA_GENERAL,
    PROMPT_ESPECIALISTA_ANALISIS,
    PROMPT_ESPECIALISTA_NLP,
    PROMPT_ESPECIALISTA_METRICAS,
)

from src.agent.execution_logger import (
    RegistroEjecuciones,
    ErrorRegistro,
)


PROMPTS_ESPECIALISTAS = {
    "analisis": PROMPT_ESPECIALISTA_ANALISIS,
    "nlp": PROMPT_ESPECIALISTA_NLP,
    "metricas": PROMPT_ESPECIALISTA_METRICAS,
}


# Límite del contexto interno enviado al LLM.
# Es independiente de la longitud de la solicitud.
MAX_CONTEXT_CHARS = 60000


class OrquestadorAgente:
    """Coordina el flujo completo del agente."""

    def __init__(
        self,
        config: ConfigAgente | None = None,
        registro: RegistroEjecuciones | None = None,
    ) -> None:

        self.config = config or obtener_config()

        self.registro = (
            registro
            if registro is not None
            else RegistroEjecuciones(self.config)
        )

    
    def ejecutar(
        self,
        solicitud: str,
    ) -> RespuestaAgente:
        """Ejecuta el agente y registra sus resultados."""

        # Identificador único de esta ejecución.
        execution_id = str(uuid4())

        # Fecha y hora de inicio.
        fecha_inicio = datetime.now(
            timezone.utc
        ).isoformat()

        # Inicio del contador de tiempo.
        inicio = perf_counter()

        # Ejecutamos toda la lógica de la etapa 5.
        resultado = self._ejecutar(solicitud)

        # Calculamos el tiempo transcurrido.
        duracion_ms = round(
            (perf_counter() - inicio) * 1000,
            2,
        )

        # Incorporamos los datos de seguimiento.
        resultado.execution_id = execution_id
        resultado.fecha_inicio_utc = fecha_inicio
        resultado.duracion_ms = duracion_ms

        # Guardamos el resultado en el archivo JSONL.
        try:

            self.registro.guardar(
                solicitud=solicitud,
                respuesta=resultado,
            )

            resultado.registro_guardado = True

        except ErrorRegistro:

            resultado.registro_guardado = False

            mensaje = (
                "La ejecución finalizó, pero no fue "
                "posible guardar su registro."
            )

            if resultado.advertencia:

                resultado.advertencia += (
                    "\n" + mensaje
                )

            else:

                resultado.advertencia = mensaje

        return resultado

    def _validar_solicitud(
        self,
        solicitud: str,
    ) -> str:

        if not isinstance(solicitud, str):

            raise ValueError(
                "La solicitud debe ser un texto."
            )

        solicitud = solicitud.strip()

        if not solicitud:

            raise ValueError(
                "La solicitud no puede estar vacía."
            )

        if len(solicitud) > self.config.max_input_chars:

            raise ValueError(
                "La solicitud supera la longitud permitida."
            )

        return solicitud

    def _construir_resumen(
        self,
        resultado: ResultadoEspecialista,
    ) -> str:
        """Construye un resumen utilizando datos reales."""

        datos = resultado.datos

        if datos is None:

            raise ValueError(
                "El especialista no devolvió datos."
            )

        if resultado.ruta == "analisis":

            sentimiento = datos["sentimiento"]

            probabilidades = datos["probabilidades"]

            clases = {
                "negativo",
                "neutral",
                "positivo",
            }

            if not isinstance(probabilidades, dict):

                raise ValueError(
                    "Las probabilidades no son válidas."
                )

            if set(probabilidades) != clases:

                raise ValueError(
                    "Las clases de la predicción "
                    "son incorrectas."
                )

            for probabilidad in probabilidades.values():

                if (
                    not isinstance(probabilidad, (int, float))
                    or isinstance(probabilidad, bool)
                    or not math.isfinite(probabilidad)
                    or not 0 <= probabilidad <= 1
                ):

                    raise ValueError(
                        "Se recibió una probabilidad inválida."
                    )

            if not math.isclose(
                sum(probabilidades.values()),
                1.0,
                rel_tol=0.0,
                abs_tol=0.00003,
            ):

                raise ValueError(
                    "La suma de probabilidades es incorrecta."
                )

            if sentimiento not in clases:

                raise ValueError(
                    "El sentimiento recibido no es válido."
                )

            if probabilidades[sentimiento] != max(
                probabilidades.values()
            ):

                raise ValueError(
                    "El sentimiento no coincide con "
                    "la probabilidad máxima."
                )
        

            return (
                f"Sentimiento: {sentimiento.upper()}\n\n"
                f"Negativo: "
                f"{probabilidades['negativo']:.3%}\n"
                f"Neutral: "
                f"{probabilidades['neutral']:.3%}\n"
                f"Positivo: "
                f"{probabilidades['positivo']:.3%}"
            )

        if resultado.ruta == "nlp":

            metodo = datos["metodo"]

            nombre_metodo = (
                "Lematización"
                if metodo == "lemma"
                else "Stemming"
            )

            return (
                f"Método NLP: {nombre_metodo}\n\n"
                f"Texto original: "
                f"{datos['texto_original']}\n\n"
                f"Texto procesado: "
                f"{datos['texto_procesado']}"
            )

        if resultado.ruta == "metricas":

            prueba = datos["prueba"]

            return (
                "Resultados del conjunto de prueba:\n\n"
                f"F1 macro: "
                f"{prueba['f1_macro']:.5f}\n"
                f"Accuracy: "
                f"{prueba['accuracy']:.2%}"
            )

        raise ValueError(
            "No existe un resumen para esta ruta."
        )

    def _preparar_contexto(
        self,
        solicitud: str,
        resultado: ResultadoEspecialista,
    ) -> str:
        """Prepara los datos para generar una explicación."""

        contexto = {
            "solicitud": solicitud,
            "ruta": resultado.ruta,
            "datos_herramienta": resultado.datos,
        }

        contenido = json.dumps(
            contexto,
            ensure_ascii=False,
            allow_nan=False,
        )

        if len(contenido) > MAX_CONTEXT_CHARS:

            raise ValueError(
                "El contexto interno supera "
                "la longitud permitida."
            )

        return contenido

    def _generar_explicacion(
        self,
        cliente: ClienteLLM,
        instrucciones: str,
        contexto: str,
    ) -> str:
        """Genera una explicación basada en datos reales."""

        try:

            respuesta = cliente.client.responses.create(
                model=self.config.modelo_llm,
                instructions=instrucciones,
                input=contexto,
                max_output_tokens=(
                    self.config.max_output_tokens
                ),
                store=False,
            )

        except OpenAIError as exc:

            raise ErrorLLM(
                "No se pudo generar la explicación "
                "del agente."
            ) from exc

        if respuesta.status != "completed":

            raise ErrorLLM(
                "El modelo no completó la explicación."
            )

        texto = respuesta.output_text.strip()

        if not texto:

            raise ErrorLLM(
                "El modelo devolvió una explicación vacía."
            )

        return texto

    def _ejecutar(
        self,
        solicitud: str,
    ) -> RespuestaAgente:
        """Ejecuta el flujo completo de una solicitud."""

        cliente = None
        llamadas_llm = 0

        # PASO 1:
        # Validar antes de consultar servicios externos.

        try:

            solicitud = self._validar_solicitud(
                solicitud
            )

        except ValueError as exc:

            return RespuestaAgente(
                estado="error",
                respuesta=str(exc),
                tipo_error="EntradaInvalida",
            )

        try:

            # PASO 2:
            # Inicializar los componentes del agente.

            cliente = ClienteLLM(self.config)

            router = RouterAgente(cliente)

            especialistas = EspecialistasAgente(
                self.config
            )

            # Controlar el presupuesto de llamadas.

            if llamadas_llm >= self.config.max_llm_calls:

                return RespuestaAgente(
                    estado="error",
                    respuesta=(
                        "Se alcanzó el límite de "
                        "llamadas al modelo de lenguaje."
                    ),
                )

            # PASO 3:
            # GPT selecciona la ruta.

            llamadas_llm += 1

            decision = router.decidir(solicitud)

            # PASO 4:
            # Ejecutar el especialista seleccionado.

            resultado = especialistas.ejecutar(
                decision
            )

            informacion_ejecucion = {
                "ruta": resultado.ruta,
                "especialista": resultado.especialista,
                "herramienta": resultado.herramienta,
                "id_llamada_router": decision.call_id,
                "llamadas_herramientas": (
                    resultado.llamadas_herramientas
                ),
            }

            # Las rutas de control y los errores
            # no requieren una segunda llamada al LLM.

            if resultado.estado != "ok":

                return RespuestaAgente(
                    estado=resultado.estado,
                    respuesta=(
                        resultado.mensaje
                        or "No se pudo completar la solicitud."
                    ),
                    tipo_error=(
                        "ErrorHerramienta"
                        if resultado.estado == "error"
                        else None
                    ),
                    llamadas_llm=llamadas_llm,
                    **informacion_ejecucion,
                )

            # PASO 5:
            # Construir el resumen con datos reales.

            try:

                resumen = self._construir_resumen(
                    resultado
                )

            except (KeyError, TypeError, ValueError):

                return RespuestaAgente(
                    estado="error",
                    respuesta=(
                        "El servicio devolvió datos "
                        "incompletos o inválidos."
                    ),
                    tipo_error="RespuestaHerramientaInvalida",
                    llamadas_llm=llamadas_llm,
                    **informacion_ejecucion,
                )

            explicacion = None
            advertencia = None

            # PASO 6:
            # Generar explicación si hay presupuesto.

            if llamadas_llm >= self.config.max_llm_calls:

                advertencia = (
                    "Se alcanzó el límite de llamadas "
                    "al LLM. Se muestran únicamente "
                    "los resultados reales."
                )

            else:

                try:

                    contexto = self._preparar_contexto(
                        solicitud,
                        resultado,
                    )

                    instrucciones = (
                        PROMPT_RESPUESTA_GENERAL
                        + "\n\n"
                        + PROMPTS_ESPECIALISTAS[
                            resultado.ruta
                        ]
                    )

                except (TypeError, ValueError):

                    advertencia = (
                        "No se pudo preparar el contexto "
                        "para generar la explicación."
                    )

                else:

                    llamadas_llm += 1

                    try:

                        explicacion = (
                            self._generar_explicacion(
                                cliente=cliente,
                                instrucciones=instrucciones,
                                contexto=contexto,
                            )
                        )

                    except ErrorLLM:

                        advertencia = (
                            "La herramienta se ejecutó "
                            "correctamente, pero no fue "
                            "posible generar la explicación."
                        )

            # PASO 7:
            # Construir respuesta final estructurada.

            return RespuestaAgente(
                estado="ok",
                respuesta=resumen,
                explicacion=explicacion,
                datos=resultado.datos,
                advertencia=advertencia,
                llamadas_llm=llamadas_llm,
                **informacion_ejecucion,
            )

        except (
            ErrorLLM,
            ErrorRouter,
            ValueError,
        ) as exc:

            return RespuestaAgente(
                estado="error",
                respuesta=(
                    "No se pudo completar la decisión "
                    "del agente. Verifica la configuración "
                    "y la disponibilidad del modelo de lenguaje."
                ),
                tipo_error=type(exc).__name__,
                llamadas_llm=llamadas_llm,
            )

        finally:

            if cliente is not None:

                cliente.cerrar()
