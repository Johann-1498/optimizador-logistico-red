# Optimizador Logístico de Red

**Mínimos cuadrados + Sistemas iterativos + Integración numérica**

Trabajo final de Métodos Numéricos · Escuela Profesional de Ingeniería de Sistemas · UNSA · 2026
Autores: Valerio Piero Fernández Lastarria y Johan Cáceres Ruiz

Versión: **v0.9-beta** (release beta para control de calidad)

## Qué hace

Calcula cómo repartir, hora por hora, el flujo de mercadería de un centro de distribución (CD)
entre las vías de una red urbana para que el costo de congestión sea mínimo, y cuánto cuesta
la operación de un día completo. Encadena tres métodos numéricos programados desde cero:

1. **Mínimos cuadrados** (QR de Householder o ecuaciones normales con Cholesky): ajusta el perfil
   horario de demanda de cada zona, d_k(t), y el índice de congestión por tipo de vía, g(t),
   a partir de registros históricos incompletos.
2. **Sistemas iterativos** (Jacobi, Gauss-Seidel, SOR con ω óptimo y gradiente conjugado): en cada
   instante resuelve A(t) p = d(t), las condiciones de optimalidad del flujo de costo cuadrático
   mínimo. A es la laplaciana reducida de la red (simétrica definida positiva).
3. **Integración numérica** (trapecio, Simpson 1/3 y 3/8, Romberg, Gauss-Legendre): obtiene el
   costo diario J = ∫ Φ*(t) dt, el volumen transportado y el tonelaje por arco.

Sobre ese pipeline se evalúan decisiones: ubicación de un segundo CD, cierre de vías,
crecimiento de la demanda y desplazamiento del horario de despacho.

## Instalación

Requiere Python 3.10 o superior con Tkinter (incluido en el instalador oficial de Windows).

```bash
pip install -r requirements.txt
```

En Ubuntu, si falta Tkinter: `sudo apt install python3-tk`.

## Ejecución

```bash
python main.py                         # interfaz gráfica
python main.py --cli                   # resumen en consola con el caso de ejemplo
python main.py --cli --solver cg --cuadratura simpson --n 28
python main.py --generar-datos data/arequipa --semilla 2026
python -m pytest                       # pruebas unitarias y de integración
```

## Datos de entrada (CSV, UTF-8, separador `,` o `;`)

| Archivo | Columnas |
|---|---|
| `nodos.csv` | id, nombre, x_km, y_km, tipo (deposito/zona), peso_demanda |
| `arcos.csv` | id, origen, destino, longitud_km, capacidad_tph, tipo_via (urbana/periferica) |
| `demanda_historica.csv` | dia, hora, zona, tasa_tph (vacío = dato faltante) |
| `congestion_historica.csv` | dia, hora, tipo_via, indice_congestion (vacío = faltante) |
| `parametros.json` | kappa, t_inicio, t_fin (opcional) |

El caso de `data/arequipa` es **sintético**: geometría aproximada de 16 distritos de Arequipa
Metropolitana, perfiles "verdaderos" conocidos (en `verdad.json`) y registros con ruido y vacíos.
Así se puede medir el error del pipeline completo contra la verdad.

## Estructura

```
optimizador-logistico-red/
├── data/            caso de Arequipa y datasets de prueba
├── docs/            reportes de QA, capturas y figuras
├── experiments/     scripts que generan las figuras y tablas del informe
├── src/
│   ├── numerics/    algoritmos puros (MC, iterativos, integración, directos auxiliares)
│   ├── models/      red, perfiles horarios y optimizador (pipeline)
│   ├── dataio/      lectura validada de CSV, caso sintético y exportación
│   └── ui/          interfaz gráfica Tkinter + Matplotlib
├── tests/           pruebas automatizadas (pytest)
├── tools/           pruebas automatizadas de la GUI
├── main.py
└── requirements.txt
```

## Publicar el repositorio con sus versiones

```bash
git init
git add .
git commit -m "Release beta v0.9"
git tag -a v0.9-beta -m "Release beta para QA"
git remote add origin https://github.com/<usuario>/optimizador-logistico-red.git
git push -u origin main --tags
```
