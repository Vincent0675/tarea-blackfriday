# Black Friday — Regresión con PyTorch y Keras

**PIA — Programación con IA**

## Requisitos

- Python 3.11+
- UV (gestor de paquetes)
- Jupyter

## Configuración del entorno

```bash
# Crear entorno virtual
uv venv .venv
source .venv/bin/activate

# Instalar dependencias
uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
uv pip install tensorflow tensorboard
uv pip install keras pandas numpy matplotlib scikit-learn jupyter ipykernel

# Registrar kernel de Jupyter
python -m ipykernel install --user --name black-friday --display-name "Python (Black Friday)"
```

## Ejecución

1. Activar el entorno virtual:
   ```bash
   source .venv/bin/activate
   ```

2. Iniciar Jupyter:
   ```bash
   jupyter notebook
   ```

3. Abrir cada notebook y seleccionar el kernel **Python (Black Friday)**.

4. Ejecutar las celdas en orden.

## Estructura del proyecto

```
tarea-blackfriday/
├── black_friday_pytorch.ipynb   # Notebook PyTorch
├── black_friday_keras.ipynb     # Notebook Keras
├── informe.md                    # Informe técnico
├── README.md                     # Este archivo
├── logs/                         # Logs de TensorBoard
├── datasets/
│   ├── blkfri_train.csv         # Dataset de entrenamiento
│   └── blkfri_test.csv          # Dataset de test
├── .venv/                        # Entorno virtual
└── .gitignore
```

## TensorBoard

Para visualizar los logs de TensorBoard:

```bash
# PyTorch
tensorboard --logdir=logs/pytorch

# Keras
tensorboard --logdir=logs/keras

# Todos los logs
tensorboard --logdir=logs
```

## Variables de entorno

Se recomienda configurar `TF_CPP_MIN_LOG_LEVEL=2` para reducir los warnings de TensorFlow. Los notebooks ya incluyen esta configuración.