# Q8_0 AVX2 vs AVX-VNNI — microbenchmark aislado

**Fecha:** 2026-12-03  
**Estado:** protocolo de medición preparado; harness y mediciones pendientes.  
**Base:** `84518d9d677d013f4d551ad5aa9d21859202d0c7` (PR upstream #99).  
**Objetivo:** medir el coste del kernel Q8_0 row-dot de forma aislada, separándolo del runtime de inferencia, atención, sampling, tokenizer y gestión de contexto.

## Pregunta experimental

¿La ruta AVX-VNNI mejora el throughput del producto punto Q8_0 respecto a AVX2 cuando ambas procesan exactamente las mismas filas, activaciones cuantizadas, escalas y geometrías?

La mejora end-to-end observada en Qwen3-8B (+18,4% prefill, +1,6% decode) no permite atribuir causalidad al kernel. Esta prueba debe medir el kernel directamente.

## Diseño del harness

Crear un ejecutable Linux pequeño, ensamblado con NASM y enlazado con las rutinas compartidas actuales:

- Inicializar el dispatch con `matmul_init_cpu_features`; en el binario VNNI exigir detección positiva y abortar si no está disponible.
- Preparar una activación Q8_0 y matrices de pesos Q8_0 sintéticas, alineadas y residentes en RAM.
- Invocar el row-dot/matmul Q8_0 real, no una reimplementación del algoritmo en C/Python.
- Usar las dos representaciones admitidas: Q8 v1 (escala FP32) y Q8 v2 (escala FP16).
- Mantener la salida observable mediante checksum para impedir que el trabajo sea eliminado o quede sin verificar.
- Medir con `clock_gettime(CLOCK_MONOTONIC_RAW)` desde el harness; no incluir inicialización, cuantización de entrada ni generación de datos en la región cronometrada.
- Separar warm-up y mediciones; informar iteraciones, duración total, ns/row-dot, row-dots/s y bytes lógicos procesados/s.
- Ejecutar AVX2-only (`AVX_VNNI=0`) y dispatch VNNI (`AVX_VNNI=1`, guard `REQUIRE_AVX_VNNI=1`) como binarios independientes.

## Matriz inicial

1. K: 256, 288, 320, 352 (dos cuerpos VNNI de 128 y residuos 0/32/64/96).
2. Filas por llamada: 1, 8, 32, 128 y 512, si la interfaz del harness permite amortizar la llamada sin cambiar el kernel medido.
3. Q8 layout: v1 FP32-scale y v2 FP16-scale.
4. Repeticiones: 5 warm-ups descartados + 15 muestras medidas por celda.
5. Orden: pares alternados AVX2/VNNI, con orden aleatorio reproducible y semilla registrada.
6. Estadística: mediana, MAD, p10/p90 y razón VNNI/AVX2 por celda. No agregar celdas con geometrías distintas.

La primera pasada debe limitarse a K=256/288/320/352 y filas=8 para reutilizar la geometría ya validada. Ampliar filas solo tras confirmar que el harness mide la misma primitiva sin cambiar el camino de ejecución.

## Controles y validez

- Fijar afinidad a un conjunto documentado de CPU; no mezclar P-cores y E-cores en una misma comparación.
- Fijar frecuencia/gobernador si el sistema lo permite y registrar temperatura, frecuencia efectiva y throttling; no alterar BIOS ni configuración permanente.
- Ejecutar en máquina ociosa; registrar carga de fondo.
- Verificar CPUID/AVX-VNNI en el host y confirmar que el binario VNNI selecciona realmente esa ruta.
- Confirmar checksum y equivalencia numérica AVX2/VNNI antes de aceptar tiempos.
- Repetir la campaña completa al menos dos veces desde estado térmico comparable.
- No usar QEMU para medir rendimiento del kernel.
- No interpretar bytes lógicos/s como ancho de banda DRAM medido: es solo una tasa derivada del volumen de datos del test.

## Criterios de aceptación

1. Los dos binarios procesan exactamente los mismos datos y número de operaciones.
2. VNNI confirma dispatch real; AVX2 fuerza fallback compilando `AVX_VNNI=0`.
3. Checksum y resultados numéricos coinciden dentro de tolerancia explícita.
4. El harness no incluye generación, cuantización ni asignación dentro de la región medida.
5. Se guardan salida cruda por muestra, stdout/stderr, hashes de binarios, commit, CPU flags, afinidad y condiciones térmicas.
6. Solo entonces se calcula la razón de rendimiento.

## Estado y límites

Este commit registra el protocolo y la matriz. **No contiene todavía un harness ejecutable ni resultados de microbenchmark.** La interfaz exacta de llamada debe confirmarse contra la implementación actual de `matmul_q8_0_range` antes de codificar el runner, para evitar medir wrappers o trabajo auxiliar como si fuera el kernel aislado.

## Relación con PR #99

- Implementación: https://github.com/alesha-pro/llm.asm/pull/99
- CI de compatibilidad: https://github.com/alesha-pro/llm.asm/actions/runs/47002754276
- Evidencia previa end-to-end: informe Qwen3-8B AVX-VNNI archivado en LEONES.

