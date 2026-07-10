# Cómo subir CineMatch AI a GitHub

## 1. Crear el repositorio en GitHub

1. Inicia sesión en GitHub.
2. Presiona **New repository**.
3. Nombre recomendado: `cinematch-ai`.
4. Selecciona **Public** o **Private**.
5. No marques README, `.gitignore` ni licencia, porque ya vienen incluidos.
6. Presiona **Create repository**.

## 2. Abrir la carpeta en Git Bash o PowerShell

Descomprime el proyecto y entra a la carpeta:

```bash
cd "RUTA\CineMatch_AI_GitHub"
```

## 3. Inicializar Git

```bash
git init
git add .
git commit -m "Entrega inicial de CineMatch AI"
git branch -M main
```

## 4. Conectar el repositorio remoto

Copia la URL HTTPS que GitHub muestra y ejecuta:

```bash
git remote add origin https://github.com/TU_USUARIO/cinematch-ai.git
git push -u origin main
```

Reemplaza `TU_USUARIO` por tu nombre de usuario de GitHub.

## 5. Actualizaciones posteriores

```bash
git add .
git commit -m "Descripción del cambio"
git push
```

## Comprobación

Antes de subir, puedes ejecutar:

```bash
pip install -r requirements.txt
python scripts/validate_project.py
streamlit run app.py
```
