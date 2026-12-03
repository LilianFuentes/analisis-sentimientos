
"""Demostración del orquestador del agente inteligente.

Ejecutar desde la raíz del proyecto:

    python -m src.agent.demo_orchestrator
"""

from __future__ import annotations

import json

from src.agent.config import obtener_config

from src.agent.orchestrator import OrquestadorAgente


def main() -> None:

    try:

        config = obtener_config()

        agente = OrquestadorAgente(config)

        print("=" * 60)
        print("AGENTE IA - ORQUESTADOR")
        print("=" * 60)

        print(f"Modelo LLM: {config.modelo_llm}")

        print(
            f"Servicio: "
            f"{config.sentiment_api_url}"
        )

        print(
            f"Maximo de llamadas LLM: "
            f"{config.max_llm_calls}"
        )

        print(
            f"Maximo de herramientas: "
            f"{config.max_tool_calls}"
        )

        solicitud = input(
            "\nEscribe tu solicitud: "
        )

        # Ejecutar el agente completo.

        resultado = agente.ejecutar(
            solicitud
        )

        print("\n" + "=" * 60)
        print("RESPUESTA FINAL DEL AGENTE")
        print("=" * 60)

        print(resultado.respuesta)

        if resultado.explicacion:

            print("\n" + "=" * 60)
            print("EXPLICACION GENERADA POR EL LLM")
            print("=" * 60)

            print(resultado.explicacion)

        if resultado.advertencia:

            print("\nADVERTENCIA:")

            print(resultado.advertencia)

        print("\n" + "=" * 60)
        print("INFORMACION DE EJECUCION")
        print(
            f"Identificador: "
            f"{resultado.execution_id}"
        )

        print(
            f"Fecha UTC: "
            f"{resultado.fecha_inicio_utc}"
        )

        print(
            f"Duracion: "
            f"{resultado.duracion_ms:.2f} ms"
        )

        print(
            f"Duracion en segundos: "
            f"{resultado.duracion_ms / 1000:.2f} s"
        )

        print(
            f"Registro guardado: "
            f"{'SI' if resultado.registro_guardado else 'NO'}"
        )

        if resultado.tipo_error:

            print(
                f"Tipo de error: "
                f"{resultado.tipo_error}"
            )
        print("=" * 60)

        print(f"Estado: {resultado.estado}")

        print(
            f"Ruta: "
            f"{resultado.ruta or 'Ninguna'}"
        )

        print(
            f"Especialista: "
            f"{resultado.especialista or 'Ninguno'}"
        )

        print(
            f"Herramienta: "
            f"{resultado.herramienta or 'Ninguna'}"
        )

        print(
            f"Llamadas al LLM: "
            f"{resultado.llamadas_llm}"
        )

        print(
            f"Herramientas ejecutadas: "
            f"{resultado.llamadas_herramientas}"
        )

        print("\n" + "=" * 60)
        print("RESPUESTA JSON COMPLETA")
        print("=" * 60)

        print(
            json.dumps(
                resultado.model_dump(),
                ensure_ascii=False,
                indent=2,
            )
        )

        if resultado.estado == "ok":

            if resultado.advertencia:

                print(
                    "\nESTADO: "
                    "RESULTADO CON ADVERTENCIA"
                )

            else:

                print(
                    "\nESTADO: "
                    "ORQUESTADOR EXITOSO"
                )

        elif resultado.estado == "error":

            print(
                "\nESTADO: ERROR CONTROLADO"
            )

        else:

            print(
                "\nESTADO: "
                "SOLICITUD CONTROLADA CORRECTAMENTE"
            )

    except ValueError:

        print(
            "\nERROR: La configuración "
            "del agente no es válida."
        )

        raise SystemExit(1) from None


if __name__ == "__main__":
    main()
