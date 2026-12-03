
"""Demostración del patrón Router y especialistas.

Ejecutar desde la raíz del proyecto:

    python -m src.agent.demo_router
"""

from __future__ import annotations

import json

from src.agent.config import obtener_config

from src.agent.llm_client import (
    ClienteLLM,
    ErrorLLM,
)

from src.agent.router import (
    RouterAgente,
    ErrorRouter,
)

from src.agent.specialists import EspecialistasAgente


def main() -> None:

    cliente = None

    try:

        config = obtener_config()

        cliente = ClienteLLM(config)

        router = RouterAgente(cliente)

        especialistas = EspecialistasAgente(config)

        print("=" * 60)
        print("AGENTE IA - ROUTER Y ESPECIALISTAS")
        print("=" * 60)

        print(f"Modelo LLM: {config.modelo_llm}")
        print(f"Servicio: {config.sentiment_api_url}")

        solicitud = input(
            "\nEscribe tu solicitud: "
        ).strip()

        # PASO 1:
        # El LLM identifica la intención.

        decision = router.decidir(solicitud)

        print("\n" + "=" * 60)
        print("DECISION DEL ROUTER")
        print("=" * 60)

        print(
            decision.model_dump_json(indent=2)
        )

        # PASO 2:
        # Ejecutamos el especialista correspondiente.

        resultado = especialistas.ejecutar(
            decision
        )

        print("\n" + "=" * 60)
        print("RESULTADO DEL ESPECIALISTA")
        print("=" * 60)

        print(f"Ruta: {resultado.ruta}")

        print(
            f"Especialista: "
            f"{resultado.especialista}"
        )

        print(
            f"Herramienta: "
            f"{resultado.herramienta or 'Ninguna'}"
        )

        print(f"Estado: {resultado.estado}")

        if resultado.datos is not None:

            print("\nDATOS REALES:")

            print(
                json.dumps(
                    resultado.datos,
                    ensure_ascii=False,
                    indent=2,
                )
            )

        if resultado.mensaje:

            print("\nMENSAJE:")
            print(resultado.mensaje)

        print("\n" + "=" * 60)
        print("RESUMEN DE EJECUCION")
        print("=" * 60)

        print("Llamadas al LLM: 1")

        print(
            "Herramientas ejecutadas: "
            f"{resultado.llamadas_herramientas}"
        )

        if resultado.estado == "ok":

            print(
                "\nESTADO: "
                "ROUTER Y ESPECIALISTA EXITOSOS"
            )

        elif resultado.estado == "error":

            print("\nESTADO: ERROR CONTROLADO")

        else:

            print(
                "\nESTADO: "
                "SOLICITUD CONTROLADA CORRECTAMENTE"
            )

    except (
        ErrorLLM,
        ErrorRouter,
        ValueError,
    ) as exc:

        print(f"\nERROR: {exc}")

        raise SystemExit(1) from None

    finally:

        if cliente is not None:
            cliente.cerrar()


if __name__ == "__main__":
    main()
