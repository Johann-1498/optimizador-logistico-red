# Changelog

## v0.9-beta

- Núcleo numérico completo: mínimos cuadrados (QR de Householder, ecuaciones normales con
  Cholesky, validación cruzada), métodos iterativos dispersos (Jacobi, Gauss-Seidel, SOR, gradiente
  conjugado, ρ de Jacobi y ω* de Young), cuadratura (trapecio, Simpson 1/3 y 3/8, Romberg,
  Gauss-Legendre con nodos por Newton).
- Pipeline MC → iterativos → integración con arranque en caliente.
- Escenarios: segundo depósito, cierre de arcos, factor de demanda, desplazamiento de turno.
- Lectura validada de CSV (separador `;` y coma decimal, errores con número de línea).
- GUI de cuatro pestañas (datos, ajuste, red, integración y escenarios).
- 114 pruebas automatizadas; cobertura de 87 % en los módulos no gráficos.
