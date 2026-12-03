
"""Demostración inicial de la conexión con el LLM.

Ejecutar desde la raíz del proyecto:

    python -m src.agent.demo
"""

from src.agent.config import obtener_config
from src.agent.llm_client import ClienteLLM, ErrorLLM


def main() -> None:

    cliente = None

    try:
        config = obtener_config()

        print("=" * 60)
        print("AGENTE IA - PRUEBA DE CONEXION")
        print("=" * 60)

        print(f"Modelo LLM: {config.modelo_llm}")
        print(f"API de sentimientos: {config.sentiment_api_url}")
        print(f"Maximo de herramientas: {config.max_tool_calls}")
        print(f"Maximo de llamadas LLM: {config.max_llm_calls}")
        print(f"Timeout: {config.timeout_seconds} segundos")

        cliente = ClienteLLM(config)

        instrucciones = (
            "Eres un asistente especializado en un sistema "
            "de análisis de sentimientos de reseñas de "
            "productos en español. "
            "Responde de forma clara y breve. "
            "No inventes métricas ni resultados del "
            "modelo de Machine Learning."
        )

        mensaje = (
            "Explica brevemente cuál sería tu función "
            "dentro de un sistema de análisis de sentimientos "
            "que ya cuenta con un modelo de Regresión Logística."
        )

        print("\nSolicitud:")
        print(mensaje)

        respuesta = cliente.generar(
            instrucciones=instrucciones,
            mensaje=mensaje,
        )

        print("\nRespuesta del modelo:")
        print(respuesta)

        print("\nESTADO: CONEXION EXITOSA")

    except (ErrorLLM, ValueError) as exc:

        print(f"\nERROR: {exc}")
        raise SystemExit(1) from None

    finally:

        if cliente is not None:
            cliente.cerrar()


if __name__ == "__main__":
    main()
