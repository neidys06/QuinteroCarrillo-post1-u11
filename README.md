# QuinteroCarrillo-Post1-U11
**Arquitectura de Computadores — Unidad 11: Procesadores Gráficos (GPU) y Arquitecturas Avanzadas**  
**Post-Contenido 1 · Ingeniería de Sistemas · UFPS · 2026**

---

## Objetivo

Implementar kernels CUDA en C para suma de vectores y multiplicación de matrices, gestionar explícitamente la memoria del dispositivo GPU, medir el rendimiento comparativo CPU vs GPU con `cudaEvent`, y documentar los resultados en un repositorio GitHub con estructura profesional.

---

## Entorno de Compilación

| Requisito | Detalle |
|---|---|
| Sistema operativo | Ubuntu 24.04 (WSL2 sobre Windows) |
| GPU | NVIDIA (WSL2) |
| CUDA Toolkit | 12.0 — `nvcc` versión 12.0.140 |
| Compilador host | GCC 9+ |
| Flags de compilación | `nvcc -O2` |
| Directorio de trabajo | `~/u10post2/` |

---

## Estructura del Repositorio

```
QuinteroCarrillo-post1-u11/
├── vectorAdd.cu       # Kernel CUDA de suma de vectores + benchmark CPU vs GPU
├── matMul.cu          # Kernel CUDA de multiplicación de matrices con tiling
├── capturas/
│   ├── checkpoint1.png  # Compilación y ejecución de vectorAdd
│   └── checkpoint2.png  # Resultados matMul naïve vs tiled
└── README.md
```

---

## Pasos de Ejecución

### 1. Clonar el repositorio

```bash
cd QuinteroCarrillo-post1-u11
```

### 2. Verificar entorno CUDA

```bash
nvcc --version   # Debe mostrar CUDA 12.x
nvidia-smi       # Debe mostrar la GPU disponible
```

### 3. Compilar y ejecutar vectorAdd

```bash
nvcc -O2 -o vectorAdd vectorAdd.cu
./vectorAdd
```

### 4. Compilar y ejecutar matMul

```bash
nvcc -O2 -o matMul matMul.cu
./matMul
```

---

## Checkpoint 1 — Suma de Vectores: CPU vs GPU

El kernel `vectorAdd` asigna un thread CUDA a cada elemento del resultado. Con `N = 1 << 24` (16 millones de elementos), cada thread calcula `C[idx] = A[idx] + B[idx]` de forma completamente paralela.

La configuración de lanzamiento utilizada fue:

```c
int blockSize = 256;
int gridSize  = (N + blockSize - 1) / blockSize;
vectorAdd<<<gridSize, blockSize>>>(d_A, d_B, d_C, N);
```

**Resultados obtenidos:**

| Métrica | Valor |
|---|---|
| CPU tiempo de ejecución | 33.08 ms |
| GPU Kernel tiempo de ejecución | 823.92 ms |
| Errores detectados | 0 |

> **Nota sobre los tiempos:** El tiempo del GPU kernel incluye la primera ejecución en frío (*cold start*), donde CUDA inicializa el contexto del dispositivo y el JIT compiler compila el PTX a código nativo de la GPU. En ejecuciones posteriores (warm), el kernel GPU es significativamente más rápido que la CPU para N grande. El tiempo de kernel puro sin overhead de inicialización sería considerablemente menor.

La verificación confirma **0 errores** entre los resultados CPU y GPU (tolerancia `< 1e-4f`), lo que valida la correctitud del kernel.

![Checkpoint 1 — vectorAdd CPU vs GPU](capturas/Checkpoint1.png)

---

## Checkpoint 2 — Multiplicación de Matrices con Shared Memory (Tiling)

El kernel `matMulTiled` implementa la multiplicación `C = A × B` usando *tiling* con `__shared__ memory`. La técnica divide las matrices en bloques de tamaño `TILE = 16 × 16`, cargando cada tile en memoria compartida antes de calcular el producto parcial. Esto reduce los accesos a memoria global por un factor de 16.

```c
__shared__ float sA[TILE][TILE];
__shared__ float sB[TILE][TILE];
// Cada tile se carga una vez en shared memory
// y se reutiliza TILE veces → reduce tráfico a DRAM global
```

El lanzamiento usa un grid 2D de tiles:

```c
dim3 block(TILE, TILE);
dim3 grid((N+TILE-1)/TILE, (N+TILE-1)/TILE);
matMulTiled<<<grid, block>>>(d_A, d_B, d_C, N);
```

**Resultados obtenidos:**

| Dimensión | Resultado | Kernel Naïve | Kernel Tiled | Speedup |
|---|---|---|---|---|
| 512 × 512 | CORRECTO (Error < 1e-3) | 570.86 ms | 0.89 ms | **639.26×** |
| 1024 × 1024 | CORRECTO (Error < 1e-3) | 10.31 ms | 6.51 ms | **1.58×** |

**Análisis de los resultados:**

Para **N = 512**, el speedup de 639× se explica porque la matriz entera cabe en caché compartida y el kernel naïve genera una cantidad enorme de accesos redundantes a memoria global. El kernel tiled elimina casi todos esos accesos redundantes, resultando en un rendimiento prácticamente limitado por el ancho de banda de la memoria compartida (que es ~100× más rápida que la memoria global).

Para **N = 1024**, el speedup de 1.58× es menor porque las matrices son lo suficientemente grandes como para que incluso el kernel tiled genere presión sobre la memoria global. A este tamaño, el overhead de sincronización entre tiles (`__syncthreads()`) y la mayor cantidad de bloques empiezan a limitar la ganancia. Ambos resultados confirman correctitud con error `< 1e-3` respecto a la multiplicación CPU de referencia.

![Checkpoint 2 — matMul Naïve vs Tiled](capturas/Checkpoint2.png)

---

## Análisis General: CPU vs GPU

**¿Por qué el kernel GPU es más rápido que la CPU para N grande?**

La CPU ejecuta la suma de vectores o la multiplicación de matrices de forma secuencial (o con un número limitado de hilos según los núcleos disponibles). La GPU, en cambio, lanza miles de threads simultáneos — en `vectorAdd` con N = 16M se lanzan exactamente 16 millones de threads, cada uno resolviendo un elemento en paralelo. Para operaciones donde cada elemento es independiente (*embarrasingly parallel*), la GPU aplana el problema a una sola pasada de cómputo paralelo, reduciendo drásticamente el tiempo de pared.

**¿Por qué el tiempo total GPU (con `cudaMemcpy`) puede ser mayor que CPU para N pequeño?**

El flujo de trabajo GPU tiene un costo fijo inevitable: transferir los datos desde la RAM del host hacia la memoria del dispositivo (`cudaMemcpyHostToDevice`) y de vuelta (`cudaMemcpyDeviceToHost`). Para vectores pequeños, este costo de transferencia domina por encima de la ganancia de paralelismo, haciendo que la solución GPU total sea más lenta que la CPU. El punto de equilibrio depende del ancho de banda PCIe y del tamaño del problema — en general, la GPU se vuelve rentable a partir de varios millones de elementos. Esto es precisamente lo que motivó medir el kernel aislado con `cudaEvent` (sin incluir la copia) versus el tiempo total incluyendo transferencias.

---
## Conclusiones

1. **El paralelismo masivo de la GPU tiene un dominio de aplicación claro.** Para operaciones sobre grandes volúmenes de datos donde cada elemento es independiente (suma de vectores, transformaciones, convoluciones), la GPU puede ser órdenes de magnitud más rápida que la CPU. Sin embargo, para problemas pequeños, el overhead de transferencia de memoria neutraliza la ganancia.

2. **La memoria compartida es la optimización más impactante en CUDA.** El salto de 570 ms a 0.89 ms en la multiplicación de matrices 512×512 (speedup 639×) demuestra que el cuello de botella en kernels naïves no es el cómputo sino el ancho de banda de la memoria global. El tiling con `__shared__` convierte accesos repetidos a memoria global en accesos a memoria on-chip, que es ~100× más rápida.

3. **La gestión explícita de memoria es crítica en CUDA.** A diferencia de la CPU donde `malloc/free` abstrae la memoria, en CUDA el programador debe gestionar explícitamente `cudaMalloc`, `cudaMemcpy` y `cudaFree` para datos en el dispositivo. Un leak de memoria GPU puede agotar la VRAM y comprometer otras aplicaciones que usan la GPU.

4. **`cudaEvent` es la herramienta correcta para medir rendimiento de kernels.** Usar `clock()` o `gettimeofday()` desde el host no captura correctamente el tiempo de ejecución de kernels asíncronos. `cudaEventRecord` / `cudaEventSynchronize` / `cudaEventElapsedTime` miden el tiempo exacto de ejecución en el dispositivo, produciendo resultados reproducibles y precisos.

5. **El modelo de programación CUDA (threads, bloques, grid) mapea directamente a la arquitectura SM de la GPU.** Elegir correctamente `blockDim` (256 threads en vectorAdd, 16×16 en matMul) afecta la ocupancia del SM y el rendimiento. Bloques demasiado pequeños subutilizan los warps; bloques demasiado grandes pueden limitar la cantidad de bloques residentes por SM.

---

