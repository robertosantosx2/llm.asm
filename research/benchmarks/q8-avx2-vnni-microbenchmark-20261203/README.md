# Q8_0 AVX2 vs AVX-VNNI — microbenchmark aislado

**Fecha:** 2026-12-03  
**Estado:** campaña MSI completada; resultados preliminares documentados. CSV y metadata permanecen en el workspace MSI.  
**Base:** PR upstream #99, kernel AVX-VNNI 256-bit con fallback AVX2.  
**Objetivo:** medir el throughput de la ruta real Q8_0 de `matmul_q8_0_range`, separado del runtime de inferencia, atención, sampling, tokenizer y gestión de contexto.

## Pregunta experimental

¿La ruta AVX-VNNI mejora el throughput del producto punto Q8_0 respecto a AVX2 cuando ambas procesan exactamente las mismas filas, activaciones cuantizadas, escalas y geometrías?

La mejora end-to-end observada en Qwen3-8B (+18,4% prefill, +1,6% decode) no permite atribuir causalidad al kernel. Esta prueba mide el kernel directamente, aunque conserva el overhead del wrapper público y del dispatch por fila.

## Implementación

- `bench_q8.c`: caller C mínimo que invoca directamente las funciones NASM de producción. Genera matrices Q8_0 sintéticas deterministas, con alineación de 64 bytes.
- `scripts/bench_q8_kernel.py`: compila dos binarios independientes, ejecuta pares AVX2/VNNI en orden alternado reproducible, verifica checksums y guarda CSV + metadatos.
- `make bench-q8-kernel-build`: compila ambas variantes sin ejecutar instrucciones VNNI; también se ejecuta en CI.
- La interfaz validada es `matmul_q8_0_range(W, x, out, K, r0, r1)`, argumentos System V en `rdi,rsi,rdx,rcx,r8,r9`.
- En `FAST_Q8=1`, la rutina consume `q8_xq/q8_xs` globales, preparados una sola vez por `quantize_x_q8_0`.
- El binario VNNI llama a `matmul_init_cpu_features` y aborta si no confirma AVX-VNNI. El binario AVX2 se compila con `AVX_VNNI=0`.
- `matmul_set_wq4(0)` y `matmul_set_fp16(0/1)` se ejecutan fuera del cronómetro.
- El cronómetro usa `clock_gettime(CLOCK_MONOTONIC_RAW)`; mide exclusivamente las llamadas repetidas a `matmul_q8_0_range`. No incluye generación de pesos, cuantización de activaciones, selección de formato ni inicialización.
- Se registran ns/row-dot, row-dots/s y checksum ponderado de salida. El checksum se compara entre AVX2 y VNNI para cada K/formato/par.
- El runner conserva CSV por muestra y `metadata.json` con commit, plataforma, CPU flags, afinidad solicitada y SHA-256 de ambos binarios.

## Matriz ejecutada

| Parámetro | Valor |
|---|---:|
| K | 256, 288, 320, 352 |
| Filas por llamada | 8 |
| Warm-ups | 5 |
| Pares medidos por K | 15 |
| Iteraciones por muestra | 2.000 |
| Formatos | Q8 v1 FP32-scale y v2 FP16-scale |
| Orden | AVX2/VNNI alternado, semilla 20261203 |
| Afinidad | CPU lógico 4 (P-core) |
| Gobernador | `powersave` |
| Commit del harness | `ceac53e8bda194746dd81438489aac3bf97538e7` |
| Verificación | 120 celdas checksum PASS |

K cubre dos cuerpos VNNI de 128 elementos y residuos 0/32/64/96. La campaña mantiene filas=8. Los resultados se comparan solo dentro de la misma celda K/formato.

## Resultados MSI

Medianas independientes de ns/fila y MAD:

| K | Formato | AVX2 ns/fila | VNNI ns/fila | Mejora por medianas | MAD AVX2 | MAD VNNI |
|---:|---|---:|---:|---:|---:|---:|
| 256 | Q8 v1 FP32 | 5,80 | 5,24 | +10,68% | 0,00 | 0,25 |
| 256 | Q8 v2 FP16 | 6,06 | 5,37 | +12,81% | 0,00 | 0,09 |
| 288 | Q8 v1 FP32 | 6,44 | 6,35 | +1,48% | 0,01 | 0,47 |
| 288 | Q8 v2 FP16 | 6,90 | 6,47 | +6,68% | 0,01 | 0,21 |
| 320 | Q8 v1 FP32 | 7,17 | 6,79 | +5,64% | 0,01 | 0,30 |
| 320 | Q8 v2 FP16 | 7,68 | 7,44 | +3,24% | 0,00 | 0,19 |
| 352 | Q8 v1 FP32 | 7,91 | 7,29 | +8,43% | 0,00 | 0,12 |
| 352 | Q8 v2 FP16 | 8,62 | 7,92 | +8,82% | 0,05 | 0,00 |

Mejora de cada pareja emparejada (15 pares por celda):

| K | Formato | Mejora mediana emparejada | P10 | P90 | Parejas VNNI ganadoras |
|---:|---|---:|---:|---:|---:|
| 256 | Q8 v1 FP32 | +12,36% | +3,56% | +16,29% | 14/15 |
| 256 | Q8 v2 FP16 | +12,81% | +8,20% | +15,90% | 14/15 |
| 288 | Q8 v1 FP32 | +1,56% | −8,09% | +14,29% | 9/15 |
| 288 | Q8 v2 FP16 | +10,22% | +0,70% | +15,26% | 13/15 |
| 320 | Q8 v1 FP32 | +8,16% | −0,47% | +13,89% | 13/15 |
| 320 | Q8 v2 FP16 | +7,82% | −2,53% | +8,80% | 12/15 |
| 352 | Q8 v1 FP32 | +6,13% | −1,37% | +12,87% | 12/15 |
| 352 | Q8 v2 FP16 | +8,79% | +3,64% | +16,79% | 15/15 |

**Resumen:** VNNI ganó 102/120 parejas (85%). La mediana de las ocho mejoras medianas emparejadas por celda es +8,48%. Esta última cifra resume las celdas por igual; no es una mediana global de las 120 observaciones individuales.

### Interpretación y límites

- La ventaja del kernel aparece aislada del runtime de inferencia en las ocho celdas por comparación de medianas.
- K=256 presenta la señal más consistente: 14/15 parejas favorables en ambos formatos y P10 positivo.
- K=288 Q8 v1 es el caso débil: 9/15 parejas favorables, P10 −8,09%; no permite afirmar una mejora robusta para esa geometría.
- K=320 Q8 v2 y K=352 Q8 v1 tienen P10 ligeramente negativo pese a medianas favorables; hay variabilidad entre parejas.
- Q8 v2 muestra una señal particularmente consistente en K=288 y K=352.
- La campaña se ejecutó con CPU lógica 4 (P-core) y gobernador `powersave`; estos resultados caracterizan esa máquina y configuración, no todas las CPUs ni todos los gobernadores.
- La mediana de las mejoras emparejadas no coincide necesariamente con la razón de medianas independientes: son estadísticas diferentes.
- La medición es throughput del wrapper público + row-dot real, no latencia aislada de VPDPBUSD.
- La matriz sintética caracteriza el kernel y no sustituye los benchmarks end-to-end con Qwen3-8B. No se debe atribuir automáticamente al kernel todo el +18,4% de prefill medido end-to-end.
- El harness no guarda automáticamente stdout/stderr del sistema ni telemetría térmica; el CSV y metadatos no deben presentarse como logs brutos completos.
- Los archivos `artifacts/q8-microbench-full/samples.csv` y `metadata.json` se encuentran en el workspace MSI; no se han incorporado al repositorio en este commit.

## Ejecución MSI

Compilación:
```bash
make bench-q8-kernel-build
```

Campaña:
```bash
python3 scripts/bench_q8_kernel.py --cpus 4 --out artifacts/q8-microbench-full
```

No mezclar P-cores y E-cores en la misma comparación. Registrar temperatura, frecuencia efectiva y throttling en futuras campañas.

## Controles y criterios

1. CI compila ambas variantes.
2. En MSI, el binario VNNI confirma dispatch real; AVX2 fuerza fallback por compilación.
3. Checksums coinciden en cada celda dentro de tolerancia 1e-5.
4. La región cronometrada no incluye generación, cuantización ni asignación.
5. Se conservan CSV, metadatos, hashes, commit y condiciones de ejecución.
6. Las estadísticas incluyen medianas, MAD, percentiles y comparación emparejada.

La smoke test verificó 4 celdas; la campaña completa verificó 120 celdas. La validación numérica independiente sigue siendo `make test-avx-vnni`.

## Relación con PR #99

- Implementación AVX-VNNI: https://github.com/alesha-pro/llm.asm/pull/99
- CI de compatibilidad de PR #99: https://github.com/alesha-pro/llm.asm/actions/runs/47002754276
- Evidencia end-to-end previa: informe Qwen3-8B AVX-VNNI archivado en LEONES.
