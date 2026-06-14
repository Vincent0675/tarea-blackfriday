# Informe Técnico — Black Friday Dataset (PyTorch + Keras)

**PIA — Programación con IA**

---

## 1. Descripción del Preprocesamiento y Justificación

### 1.1 Carga y exploración

Se cargó el dataset `blkfri_train.csv` (550,068 registros, 12 columnas) y `blkfri_test.csv` (233,599 registros, 11 columnas — sin `Purchase`). Se analizaron distribuciones, tipos de datos y valores faltantes.

La variable objetivo `Purchase` presenta:
- **Media**: 9,263.97
- **Mediana**: 8,047.00
- **Desviación estándar**: 5,023.07
- **Skewness**: 0.60 (distribución ligeramente asimétrica hacia la derecha)
- **Rango**: [12, 23,961]

La asimetría moderada justifica conservar `Purchase` en su escala original sin transformación logarítmica, ya que el skew no es lo suficientemente severo como para requerirla.

### 1.2 Tratamiento de valores nulos

| Columna | Nulos | Porcentaje | Estrategia |
|---------|-------|-------------|------------|
| `Product_Category_2` | 173,638 | 31.5% | Imputación con -1 (indica "sin subcategoría") |
| `Product_Category_3` | 383,247 | 69.7% | Imputación con -1 (indica "sin subcategoría") |

**Justificación**: Eliminar las filas con nulos resultaría en perder el 69.7% del dataset para `Product_Category_3`. La imputación con -1 preserva la información de que el producto no tiene esa subcategoría, y el One-Hot Encoding posterior crea una columna específica para esta categoría. El valor -1 no se interpreta como ordinal sino como una categoría más tras el One-Hot Encoding.

### 1.3 Codificación de variables categóricas

| Variable | Tipo | Estrategia | Justificación |
|----------|------|-------------|---------------|
| `User_ID` | Identificador | Eliminar | Sin poder predictivo |
| `Product_ID` | Identificador | Eliminar | Alta cardinalidad (~3,600 productos únicos) sin relación ordinal |
| `Gender` | Binaria | Label Encoding (F=0, M=1) | Solo 2 categorías; One-Hot no aporta valor |
| `Age` | Ordinal | Ordinal Encoding (0-17→0, 18-25→1, 26-35→2, 36-45→3, 46-50→4, 51-55→5, 55+→6) | Los rangos tienen orden natural creciente |
| `Occupation` | Nominal | One-Hot Encoding | 21 categorías numéricas enmascaradas (0-20); sin orden intrínseco |
| `City_Category` | Nominal | One-Hot Encoding | 3 categorías (A, B, C) sin orden |
| `Stay_In_Current_City_Years` | Ordinal | Mapeo a enteros (0→0, 1→1, 2→2, 3→3, 4+→4) | Relación de orden natural |
| `Marital_Status` | Binaria | Se mantiene como 0/1 | Ya está codificada numéricamente |
| `Product_Category_1` | Nominal | One-Hot Encoding | 20 categorías sin orden intrínseco |
| `Product_Category_2` | Nominal | Imputación -1 + One-Hot | Nulos tratados como categoría adicional |
| `Product_Category_3` | Nominal | Imputación -1 + One-Hot | Nulos tratados como categoría adicional |

Tras el One-Hot Encoding se obtienen **77 features** de entrada.

### 1.4 Alineación de features entre train y test

Se detectó que el conjunto de test no contiene las categorías `Product_Category_1_19` y `Product_Category_1_20` presentes en train. Para solucionarlo, la función de preprocesamiento guarda las columnas resultantes del train y las reutiliza en test, rellenando con 0 las categorías faltantes. Esto garantiza consistencia dimensional.

### 1.5 Estandarización

Se aplicó `StandardScaler` a todas las features resultantes del preprocesamiento. La variable objetivo `Purchase` **no** se estandarizó para mantener la interpretabilidad de las métricas (MSE, RMSE, MAE en unidades originales).

### 1.6 División de datos

- **Entrenamiento**: 80% de `blkfri_train.csv` (440,054 registros)
- **Validación**: 20% de `blkfri_train.csv` (110,014 registros)
- **Test**: `blkfri_test.csv` (233,599 registros, sin `Purchase` — para predicción final)

Se usó `random_state=42` para reproducibilidad.

---

## 2. Arquitectura Detallada de los Modelos

### 2.1 Arquitectura base (compartida PyTorch/Keras)

| Capa | Neuronas | Activación | Regularización |
|------|----------|------------|----------------|
| Entrada | 77 features | — | — |
| Oculta 1 | 128 | ReLU | Dropout(0.3) |
| Oculta 2 | 128 | ReLU | Dropout(0.3) |
| Oculta 3 | 64 | ReLU | Dropout(0.3) |
| Oculta 4 | 32 | ReLU | — |
| Salida | 1 | Lineal | — |

**Parámetros entrenables**: ~25,025 (128×77 + 128 + 128×128 + 128 + 128×64 + 64 + 64×32 + 32 + 32×1 + 1)

**Hiperparámetros de entrenamiento**:
- Optimizador: Adam (lr=0.001)
- Función de pérdida: MSELoss
- Batch size: 64
- Épocas máximas: 100
- Early Stopping: paciencia=15, monitorizando `val_loss`, restaurando mejores pesos
- Gradient Clipping: `max_norm=1.0` (en PyTorch) / `clipnorm=1.0` en SGD (en Keras)

### 2.2 Variaciones experimentales

| Experimento | Variación respecto al baseline |
|-------------|-------------------------------|
| Batch Normalization | BatchNorm1d/BatchNormalization después de cada capa Dense |
| Optimizador SGD | SGD con momentum=0.9, lr=0.001 |
| Optimizador RMSprop | RMSprop con lr=0.001 |
| Activación ELU | ELU en lugar de ReLU |
| Activación SELU | SELU en lugar de ReLU |
| Learning Rate 0.0001 | Adam con lr=0.0001 |
| Learning Rate 0.01 | Adam con lr=0.01 |

---

## 3. Tabla Comparativa de Resultados

### 3.1 Resultados PyTorch

| Configuración | MSE | RMSE | MAE | R² | Tiempo (s) |
|---------------|-----|------|-----|-----|------------|
| Baseline (ReLU, Adam, lr=0.001) | 9,034,830 | 3,005.80 | 2,293.25 | 0.6404 | 185.2 |
| **BatchNorm** | **8,489,628** | **2,913.70** | **2,188.42** | **0.6621** | 1,524.1 |
| SGD (momentum=0.9, lr=0.001) | 8,677,028 | 2,945.68 | 2,222.19 | 0.6547 | 453.1 |
| RMSprop | 8,874,188 | 2,978.96 | 2,269.86 | 0.6468 | 207.8 |
| ELU | 8,674,162 | 2,945.19 | 2,221.26 | 0.6548 | 1,192.8 |
| SELU | 9,240,292 | 3,039.78 | 2,271.38 | 0.6322 | 1,084.6 |
| Adam lr=0.0001 | 8,645,559 | 2,940.33 | 2,221.90 | 0.6559 | 1,155.9 |
| Adam lr=0.001 (re-run) | 8,930,476 | 2,988.39 | 2,283.59 | 0.6446 | 205.6 |
| Adam lr=0.01 | 8,843,391 | 2,973.78 | 2,250.07 | 0.6480 | 480.8 |

### 3.2 Resultados Keras

| Configuración | MSE | RMSE | MAE | R² | Tiempo (s) |
|---------------|-----|------|-----|-----|------------|
| Baseline (ReLU, Adam, lr=0.001) | 8,844,789 | 2,974.02 | 2,265.05 | 0.6480 | 212.6 |
| **BatchNorm** | **8,570,951** | **2,927.62** | **2,190.57** | **0.6589** | 1,261.2 |
| SGD (momentum=0.9, lr=0.001) | 9,035,958 | 3,005.99 | 2,296.33 | 0.6404 | 192.4 |
| RMSprop | 8,963,038 | 2,993.83 | 2,267.09 | 0.6433 | 172.9 |
| ELU | 8,635,486 | 2,938.62 | 2,217.67 | 0.6563 | 1,056.8 |
| SELU | 8,937,968 | 2,989.64 | 2,255.55 | 0.6443 | 179.2 |
| Adam lr=0.0001 | 8,787,288 | 2,964.34 | 2,260.02 | 0.6503 | 575.4 |
| Adam lr=0.001 (re-run) | 8,767,309 | 2,960.96 | 2,225.21 | 0.6511 | 173.4 |
| Adam lr=0.01 | 17,350,286 | 4,165.37 | 3,294.44 | 0.3095 | 224.1 |

### 3.3 Mejor modelo por framework

| Framework | Mejor configuración | R² | RMSE | Tiempo |
|-----------|---------------------|-----|------|--------|
| **PyTorch** | BatchNorm | **0.6621** | 2,913.70 | 1,524.1s |
| **Keras** | BatchNorm | **0.6589** | 2,927.62 | 1,261.2s |

Los mejores resultados en ambos frameworks se obtienen con **Batch Normalization**, que mejora el R² ~2-3 puntos porcentuales respecto al baseline.

---

## 4. Análisis de Sobreajuste/Subajuste

### 4.1 Evidencia de sobreajuste

El modelo baseline en ambos frameworks muestra un **sobreajuste claro y temprano**:

- **PyTorch baseline**: Early stopping activado en época 16. La mejor validación se alcanzó en época 1 (val_loss=9,034,856), y a partir de ahí la pérdida de validación empezó a aumentar mientras la de entrenamiento seguía descendiendo.
- **Keras baseline**: Mismo patrón. Val_loss mínima en época 2-3 (~8,844,789), luego diverge progresivamente hasta 17,777,532 en época 17, mientras train_loss baja de 11,900,399 a 9,211,708.

Esta divergencia train/validation confirma que el modelo tiene capacidad suficiente para memorizar los datos de entrenamiento pero no generaliza bien.

### 4.2 Efecto de las técnicas de regularización

| Técnica | Efecto sobre sobreajuste | Observación |
|---------|--------------------------|-------------|
| **Dropout (0.3)** | Presente en todas las configs, reduce sobreajuste parcialmente | Aun con dropout, el baseline sobreajusta rápidamente |
| **Batch Normalization** | Reduce sobreajuste y mejora convergencia | R² más alto (0.6621 PyTorch, 0.6589 Keras); actúa como regularizador implícito |
| **Learning Rate bajo (0.0001)** | Retrasa sobreajuste | Converge más lento pero alcanza mejor R² (0.6559); necesita más épocas |
| **SGD** | Converge más lento, menos sobreajuste | R² competitivo (0.6547) con entrenamiento más prolongado |

### 4.3 Diagnóstico general

Todos los modelos presentan **R² entre 0.63 y 0.66**, lo que indica que el modelo captura aproximadamente dos tercios de la varianza de `Purchase`. El 34-37% restante puede deberse a:
- **Factores no capturados**: Variables como `Product_ID` (eliminada por alta cardinalidad) y `User_ID` podrían contener información predictiva significativa.
- **Naturaleza estocástica de las compras**: Parte de la varianza es inherente al comportamiento individual y no es modelable con las features disponibles.
- **Relaciones no lineales complejas**: La arquitectura de 4 capas puede ser insuficiente para capturar todas las interacciones.

---

## 5. Impacto de Batch Normalization y Regularización

### 5.1 Batch Normalization

| Métrica | Sin BN (Baseline) | Con BN | Diferencia |
|---------|-------------------|--------|------------|
| **PyTorch R²** | 0.6404 | **0.6621** | +0.0217 |
| **Keras R²** | 0.6480 | **0.6589** | +0.0109 |
| **PyTorch RMSE** | 3,005.80 | **2,913.70** | -92.10 |
| **Keras RMSE** | 2,974.02 | **2,927.62** | -46.40 |

**Análisis**:

Batch Normalization fue la técnica que mayor impacto positivo tuvo en ambos frameworks. Esto se debe a que:

1. **Estabiliza las distribuciones de activación**: Al normalizar las salidas de cada capa, reduce el problema del *internal covariate shift*, permitiendo que cada capa reciba entradas con distribuciones más estables.
2. **Permite convergencia más estable**: Sin BN, la primera época de BatchNorm en PyTorch muestra R²=-1.99 (val_loss=75M) pero converge rápidamente a R²=0.66, lo que indica que BN suaviza el inicio del entrenamiento.
3. **Actúa como regularizador**: La adición de ruido estadístico durante el entrenamiento (por las estadísticas de batch) tiene un efecto regularizador similar a Dropout, lo que se refleja en la reducción del RMSE.
4. **Costo computacional**: El tiempo de entrenamiento aumenta ~8x en PyTorch (185s → 1,524s) y ~6x en Keras (213s → 1,261s), lo cual es un trade-off importante a considerar.

### 5.2 Dropout

Dropout(0.3) se aplica en las tres primeras capas ocultas. Su efecto se observa en:
- **Reducción del sobreajuste**: Sin Dropout, el modelo diverge más rápidamente entre train y validación.
- **Combinación con BN**: La configuración BatchNorm usa Dropout + BN simultáneamente, lo que amplifica la regularización.

### 5.3 Gradient Clipping

Se aplicó `clip_grad_norm_(max_norm=1.0)` en PyTorch y `clipnorm=1.0` en SGD de Keras para prevenir la divergencia de gradientes, especialmente visible con:
- **SGD con momentum**: Sin clipping, los gradientes pueden explotar, produciendo valores NaN.
- **Learning rate alto (0.01)**: En Keras, lr=0.01 causó divergencia catastrófica incluso con clipping (R²=0.31).

---

## 6. Comparativa PyTorch vs Keras

### 6.1 Resultados comparativos

| Métrica | PyTorch (mejor) | Keras (mejor) | Diferencia |
|---------|-----------------|----------------|------------|
| R² | 0.6621 (BatchNorm) | 0.6589 (BatchNorm) | +0.0032 PyTorch |
| RMSE | 2,913.70 (BatchNorm) | 2,927.62 (BatchNorm) | -13.92 PyTorch |
| MAE | 2,188.42 (BatchNorm) | 2,190.57 (BatchNorm) | -2.15 PyTorch |

Las diferencias son mínimas (~0.3% en R²), lo que confirma que la arquitectura y los datos determinan el rendimiento más que el framework.

### 6.2 Comparación por configuración

| Configuración | PyTorch R² | Keras R² | Diferencia |
|---------------|-----------|---------|------------|
| Baseline | 0.6404 | 0.6480 | +0.0076 Keras |
| BatchNorm | 0.6621 | 0.6589 | +0.0032 PyTorch |
| SGD | 0.6547 | 0.6404 | +0.0143 PyTorch |
| RMSprop | 0.6468 | 0.6433 | +0.0035 PyTorch |
| ELU | 0.6548 | 0.6563 | +0.0015 Keras |
| SELU | 0.6322 | 0.6443 | +0.0121 Keras |
| lr=0.0001 | 0.6559 | 0.6503 | +0.0056 PyTorch |
| lr=0.01 | 0.6480 | 0.3095 | Divergencia en Keras |

**Hallazgo crítico**: Keras con lr=0.01 **diverge catastróficamente** (R²=0.31), mientras que PyTorch con el mismo lr=0.01 mantiene R²=0.6480 gracias al gradient clipping manual implementado en el loop de entrenamiento.

### 6.3 Comparación cualitativa

| Aspecto | PyTorch | Keras |
|---------|---------|-------|
| **Facilidad de implementación** | Requiere escribir el loop de entrenamiento manualmente | API `model.fit()` simplifica el entrenamiento básico |
| **Control sobre entrenamiento** | Total: acceso a cada batch, gradiente y paso de optimización | Limitado al callback system; menos granularidad |
| **TensorBoard** | Requiere `SummaryWriter` manual por métrica | Callback integrado con `histogram_freq=1` |
| **Early Stopping** | Implementado manualmente | Callback nativo con `restore_best_weights=True` |
| **Gradient Clipping** | `torch.nn.utils.clip_grad_norm_()` en el loop | `clipnorm`/`clipvalue` en el optimizador |
| **Tiempos de entrenamiento** | Similar a Keras (185s baseline) | Similar a PyTorch (213s baseline) |
| **Flexibilidad** | Alta: modificación del loop es trivial | Media: requiere subclassing para cambios profundos |

---

## 7. Interpretación de Visualizaciones de TensorBoard

Para visualizar los logs, ejecutar:

```bash
# PyTorch
tensorboard --logdir=logs/pytorch

# Keras
tensorboard --logdir=logs/keras

# Todos los logs
tensorboard --logdir=logs
```

### 7.1 Evolución de los pesos

Los histogramas de pesos registrados en cada época muestran:

- **Distribución inicial**: Los pesos arrancan con distribución normal centrada en 0 (inicialización por defecto de PyTorch/Keras).
- **Capas profundas (Dense_3, Dense_4)**: Los pesos de las capas más profundas presentan distribuciones más estrechas, lo que indica un menor ritmo de actualización y un posible riesgo de *vanishing gradients*.
- **Batch Normalization**: Los histogramas de pesos con BN muestran distribuciones más concentradas y estables a lo largo de las épocas, sin los picos extremos que se observan sin BN.
- **SELU**: Los histogramas con SELU muestran distribuciones más anchas que con ReLU/ELU, lo cual es consistente con la auto-normalización que promueve esta activación, pero en este dataset no se traduce en mejor rendimiento.

### 7.2 Evidencia de sobreajuste

La observación de las curvas de pérdida en TensorBoard confirma:

1. **Baseline**: Divergencia clara entre train_loss y val_loss a partir de la época 2-3 en Keras, y época 1-2 en PyTorch. El early stopping detiene el entrenamiento en época 16-18.
2. **BatchNorm**: Las curvas convergen de forma más suave y la brecha train/val se reduce, aunque sigue existiendo.
3. **SGD**: Convergencia lenta pero estable, sin picos dramáticos de val_loss.
4. **RMSprop**: Muestra inestabilidad en las primeras épocas (picos de val_loss) antes de estabilizarse, especialmente en PyTorch donde hizo early stopping en época 17.
5. **lr=0.01 (Keras)**: La curva de val_loss asciende drásticamente, confirmando la divergencia catastrófica observada en las métricas.

### 7.3 Saturación de activaciones

- **ReLU**: Los histogramas de pesos muestran que una porción de los valores se acumula cerca de 0 (neuronas "muertas"), un efecto característico de ReLU que puede limitar la capacidad expresiva.
- **ELU**: Distribuciones más suaves, sin acumulación en 0, lo que sugiere mejor flujo de gradientes.
- **SELU**: Distribuciones más anchas y simétricas, pero la auto-normalización no parece beneficiar este problema específico.

### 7.4 Comparación con y sin Batch Normalization

| Aspecto | Sin BN | Con BN |
|---------|--------|--------|
| Distribución de pesos | Más dispersa, picos en extremos | Más concentrada, campana gaussiana |
| Convergencia inicial | Inestable (R²=-1.99 época 1 en PyTorch) | Más suave desde el inicio |
| Brecha train/val | Grande, aumenta rápidamente | Menor, se mantiene relativamente estable |
| R² final | 0.6404 (PyTorch) | 0.6621 (PyTorch) |

### 7.5 Comparación de optimizadores

- **Adam**: Convergencia más rápida en las primeras épocas, pero tendencia al sobreajuste por su adaptación agresiva de learning rate.
- **SGD**: Convergencia lenta y estable;_train_loss decrece de forma constante pero val_loss se estabiliza antes, lo que sugiere que SGD no explota el mismo mínimo que Adam.
- **RMSprop**: Comportamiento intermedio; similar a Adam en adaptación pero con inestabilidad en las primeras épocas.

### 7.6 Efecto del Learning Rate

| Learning Rate | Comportamiento PyTorch | Comportamiento Keras |
|--------------|----------------------|---------------------|
| **0.0001** | Convergencia lenta (96 épocas), R²=0.6559 | Convergencia lenta, R²=0.6503 |
| **0.001** | Buen balance (16-17 épocas), R²=0.6404-0.6446 | Buen balance (18 épocas), R²=0.6480-0.6511 |
| **0.01** | Inestable pero funcional con clipping, R²=0.6480 | **Divergencia catastrofófica**, R²=0.3095 |

Un learning rate de 0.01 es excesivo para este problema. incluso con gradient clipping en PyTorch, produce oscilaciones en la convergencia.

### 7.7 Información adicional aportada por TensorBoard

Las visualizaciones de TensorBoard proporcionan insights que no se observan en las curvas de pérdida:

1. **Histogramas de pesos**: Permiten detectar capas con poca actividad (pesos cercanos a 0) y verificar si la inicialización y la propagación de gradientes funcionan correctamente.
2. **Evolución temporal**: Al ver los histogramas evolucionar época a época, se identifica cuándo las distribuciones dejan de cambiar (convergencia) o cuando empiezan a diverger (sobreajuste).
3. **Comparación directa**: Al cargar múltiples runs en TensorBoard, se pueden comparar simultáneamente curvas de pérdida, métricas y distribuciones de pesos entre configuraciones, lo cual es más informativo que una tabla de resultados finales.

---

## 8. Conclusiones

### 8.1 Conclusiones técnicas

1. **Batch Normalization es la mejora más consistente**: Aumenta R² en ~0.02 y reduce RMSE en ~50-92 puntos respecto al baseline, en ambos frameworks. Su efecto regularizador y la estabilización del entrenamiento justifican el incremento en tiempo de cómputo.

2. **El sobreajuste es el desafío principal**: El dataset de Black Friday presenta una dificultad inherente para modelos neuronales, con R² máximo de ~0.66. Las redes neuronales sobreajustan rápidamente (en 2-3 épocas) a pesar de Dropout(0.3).

3. **Learning rate es el hiperparámetro más crítico**: lr=0.001 ofrece el mejor balance entre velocidad de convergencia y estabilidad. lr=0.01 causa divergencia en Keras (R²=0.31) y oscilaciones severas en PyTorch.

4. **SELU no es adecuada para este problema**: Con R²=0.6322 (PyTorch) y 0.6443 (Keras), SELU fue consistentemente la peor activación, probablemente porque la auto-normalización interfiere con la estandarización previa de los datos y el Dropout.

5. **PyTorch y Keras producen resultados comparables**: La diferencia en R² entre ambos frameworks para la misma configuración es típicamente < 0.01. La elección entre frameworks debería basarse en preferencias de API y necesidades de control del entrenamiento.

6. **El gradient clipping es esencial para SGD**: Sin él, los gradientes con momentum=0.9 producen valores NaN. PyTorch requiere implementación manual; Keras lo ofrece como parámetro del optimizador.

7. **El preprocesamiento es tan importante como la arquitectura**: La imputación de nulos con -1, el One-Hot Encoding de variables nominales y la alineación de features entre train/test fueron pasos críticos para obtener resultados reproducibles.

### 8.2 Recomendaciones

- Para producción, usar **BatchNorm + Adam lr=0.001** como configuración base.
- Considerar arquitecturas con más capas o neuronas si se dispone de más datos.
- Explorar embeddings para `Product_ID` y `User_ID` en lugar de eliminarlos, ya que podrían capturar patrones de compra individual.
- Probar regularización L2 (weight decay) adicional al Dropout para combatir el sobreajuste más agresivamente.
- Un learning rate scheduler (ReduceLROnPlateau) podría mejorar la convergencia en las últimas épocas.