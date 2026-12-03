# Confirmación preregistrada del generador v3.2 en GMN 2019–2022

Este protocolo se escribió el 2026-11-21, **antes de ver ningún resultado de v3.2** en ningún catálogo y antes de abrir GMN 2019–2022.

**Huellas.** Las SHA256 del código (`src/sporadic_bg/*.py`, `scripts/confirm.py`, `scripts/common.py`) y de este fichero están en `v32/MANIFIESTO.txt`. El fichero de datos es `GMN_traj_summary_all.txt` (generado 2025-04-23); su SHA256 se calcula y se guarda al construir los catálogos.

**Uso previo de los datos.** Los años 2019–2022 de ese fichero solo se han usado para contar trayectorias gemelas, en la tabla del issue #168 de WMPL. Nunca se ha ajustado ni evaluado nada con ellos.

## Datos

- **Catálogos.** Se construyen con `scripts/confirm.py build`, que usa `clean_gmn` de v3.2:
  - cortes: IAU = −1, Qc ≥ 15°, e < 1, ≥2 estaciones, σ_vg > 0;
  - gemelas: 4 condiciones sobre todas las trayectorias;
  - los grupos con alguna trayectoria de lluvia quedan fuera.

  No se cambian cortes ni depuración después de construirlos.
- **Diseño según el tamaño N del catálogo**, fijado de antemano:
  - **N ≥ 116 060 (= 4 × 29 015): diseño GMN.** 20 particiones independientes, en un solo sentido. Cada una divide el catálogo en dos mitades al azar; de la mitad de entrenamiento salen 29 015 órbitas para ajustar y otras 29 015 disjuntas como suelo; de la otra mitad, 29 015 de prueba.
  - **N < 116 060: diseño CAMS.** 20 particiones en mitades (entrenamiento / prueba), con la mitad de entrenamiento como suelo.
- **Años:**
  - **primarios:** 2021 y 2022;
  - **secundario:** 2020;
  - **2019:** solo descriptivo (tamaño y gemelas); no se evalúa.
- **Semillas:** claves de texto "confirm9 g<año>" (`validation.seed`). Cada partición se ejecuta una sola vez; si un proceso se cae, se relanza con las mismas claves y sin cambios.

## Evaluación (la misma batería que el artículo, `validation.evaluate`)

Para cada partición se mide:
- KS de las 7 marginales frente a la nula: 200 parejas en el diseño GMN, 400 particiones en mitades en el diseño CAMS;
- χ² ω–q y KS 2D de los 10 pares frente al suelo;
- memorización, con la mediana y la fracción "close";
- nodos;
- D*(4000) y D*(N de banda) en las tres bandas de inclinación, con D_SH.

**Controles:**
- **Positivo** (solo en el diseño GMN): las 29 015 órbitas reales del suelo, evaluadas como si fueran sintéticas. Dan lo que obtendría un generador perfecto.
- **Negativo:** el generador por semillas (`baselines.SeedBased`) en las particiones 0–4 de cada año primario.

## Criterios primarios, por año primario

| | criterio |
|---|---|
| P1 umbrales | En cada una de las 6 celdas (3 bandas × {N = 4000, N = banda}), la media sobre las 20 evaluaciones del sesgo de D* (sintético/observado − 1) está dentro de ±7 %, y su IC 95 % (media ± 1,96·sd/√20) dentro de ±10 % |
| P2 memorización | media ≥ 0,90; fracción "close" media ≤ 8,5 %; ninguna evaluación por debajo de 0,85 |
| P3 conjuntas | χ² ≤ 1,3 y peor par 2D ≤ 1,5 en al menos el 80 % de las evaluaciones |

**Resultado por año:**
- "confirmado" si se cumplen P1, P2 y P3;
- si no, "no confirmado en <año>", con el criterio que falla y sus cifras. Así se informa en el resumen y en el texto.

## Criterios secundarios (no deciden la confirmación)

- **Construcción** (el raking y la geometría): cada marginal pasa la regla C1a′ en al menos el 80 % de las evaluaciones, y el 100 % de las órbitas tiene un nodo a menos de 0,05 au. Un fallo aquí apunta a un error de código.
- **Escala** (2022, partición 0): entrenamiento con toda la mitad de entrenamiento, con los ajustes de catálogo grande si pasa de 60 000 órbitas. Se exige memorización ≥ 0,90 y D* dentro de ±10 % en cada banda.
- **Doble** (2022, partición 0): entrenamiento con 29 015 órbitas y referencia de 58 030 de la otra mitad (disjunta). D* dentro de ±10 % en cada banda.
- **2020:** P1–P3 se informan como resultado secundario.
- **Descriptivos:**
  - modelos de catálogo completo de 2021 y 2022 con su ley D*(N);
  - umbrales con las 5 funciones en las particiones 0–4 de 2022.

## Validez del protocolo

Si el control negativo **no** falla P2 en un año primario (memorización media < 0,5), la batería no discrimina y el protocolo se declara inválido en ese año.

## Después de abrir los datos

- No se cambia el código, los criterios, la depuración ni la lista de años, y no se añaden semillas ni particiones.
- Los diagnósticos posteriores se permiten, pero se etiquetan como exploratorios.
- **Si aparece un error de código** (un fallo o un cálculo mal programado): se corrige, se repite la confirmación entera y se publican las dos versiones, con el error en `v32/DESVIACIONES.md`.
- Toda desviación de este protocolo se registra y se publica.

## Expectativa declarada de antemano

Con los resultados depurados de v3 (GMN 2023–2025), la auditoría estimó por bootstrap que la probabilidad de aprobar P1–P3 en cada año es de ≈0,98–1. Un fallo sería, por tanto, informativo.
