# Dashboard en Gooble Colab

Elaboró: Carlos Alejandro Jarero Gonzalez <al255813@alumnos.uacj.mx>

Matrícula: 255813


# Guía básica de instalación y ejecución de `uv` en Windows y Linux

`uv` es una herramienta moderna para administrar entornos virtuales, dependencias y versiones de Python, escrita en Rust y mucho más rápida que `pip` + `venv`.


## ¿Qué instala `uv`?

Con `uv` puedes:

- Instalar versiones de Python
- Crear entornos virtuales
- Instalar dependencias
- Ejecutar scripts
- Manejar proyectos tipo `pyproject.toml`



## Windows

### Instalación rápida (PowerShell)

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
````

## Verificar instalación

```powershell
uv --version
```

### Si no reconoce el comando

Cerrar y abrir terminal nuevamente.

También puedes agregar manualmente al PATH:

```text
%USERPROFILE%\.local\bin
```

## Linux

### Instalación rápida

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

o con wget:

```bash
wget -qO- https://astral.sh/uv/install.sh | sh
```

### Verificar instalación

```bash
uv --version
```

### Si no reconoce el comando

Agregar al PATH:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

Y ponerlo permanente en:

```bash
~/.bashrc
```

o

```bash
~/.zshrc
```

## Uso básico en Windows y Linux

### Ejecutar un proyecto existente hecho con `uv`

Si ya tienes un proyecto que contiene archivos como:

- `pyproject.toml`
- `uv.lock`
- código `.py`

Entonces **no necesitas crearlo de nuevo con `uv init`**. Solo debes instalar dependencias y ejecutarlo.


#### 1. Entrar al directorio del proyecto

```bash
cd mi_proyecto
```

#### 2. Instalar Python requerido (si hace falta)

`uv` puede descargar automáticamente la versión necesaria.

```bash
uv python install
```

O una versión específica:

```bash
uv python install 3.11
```

#### 3. Sincronizar dependencias del proyecto

Esto crea `.venv` e instala exactamente lo definido en:

- `pyproject.toml`
- `uv.lock`

```bash
uv sync
```

#### 4. Ejecutar el proyecto


```bash
uv run python main.py
```

#### 5. Activar entorno virtual (opcional)

No siempre es necesario.

##### Windows CMD

```cmd
.venv\Scripts\activate
```

##### Windows PowerShell

```powershell
.venv\Scripts\Activate.ps1
```

##### Linux / Bash

```bash
source .venv/bin/activate
```

Después puedes usar:

```bash
python main.py
```

#### Resumen de como usar uv en proyectos obtenidos de un repo

```bash
git clone repositorio
cd proyecto
uv sync
uv run python main.py
```

