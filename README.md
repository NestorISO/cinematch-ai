# CineMatch AI

Sistema académico de recomendación de películas construido con datos sintéticos. La aplicación compara y combina tres enfoques:

- popularidad ajustada;
- recomendación basada en contenido;
- filtrado colaborativo mediante SVD.

El modelo híbrido documentado utiliza **35 % popularidad, 60 % contenido y 5 % SVD**.

> **Advertencia metodológica:** todos los nombres de películas, usuarios y calificaciones de este repositorio son ficticios. Los resultados permiten validar el funcionamiento técnico, pero no describen comportamiento real.

## Resultados del experimento

| Modelo | MAE | RMSE |
|---|---:|---:|
| Modelo híbrido | 0.4955 | 0.6205 |
| Basado en contenido | 0.5135 | 0.6463 |
| Popularidad ajustada | 0.5347 | 0.6690 |
| Filtrado colaborativo SVD | 0.5382 | 0.6770 |

Una métrica menor representa menor error. El modelo híbrido obtuvo el mejor RMSE en el conjunto sintético de prueba.

## Estructura

```text
CineMatch_AI_GitHub/
├── app.py
├── src/
│   └── recommender.py
├── scripts/
│   └── validate_project.py
├── data/
├── assets/
├── reports/
├── models/
├── requirements.txt
├── Dockerfile
└── README.md
```

## Ejecución local

Requiere Python 3.11 o 3.12.

```bash
python -m venv .venv
```

En Windows:

```bash
.venv\Scripts\activate
pip install -r requirements.txt
python scripts/validate_project.py
streamlit run app.py
```

En Linux o macOS:

```bash
source .venv/bin/activate
pip install -r requirements.txt
python scripts/validate_project.py
streamlit run app.py
```

La aplicación quedará disponible normalmente en `http://localhost:8501`.

## Ejecución con Docker

```bash
docker build -t cinematch-ai .
docker run --rm -p 8501:8501 cinematch-ai
```

Después, abre `http://localhost:8501`.

## Datos incluidos

- `movies_ficticias.csv`: 180 películas sintéticas.
- `ratings_ficticias.csv`: 18.907 calificaciones sintéticas de 360 usuarios.
- `ratings_train.csv` y `ratings_test.csv`: particiones utilizadas en el experimento.
- `resultados_modelos.csv`: métricas MAE y RMSE.
- archivos complementarios del análisis exploratorio y limpieza.

## Requisitos académicos cubiertos

- formulación de una problemática;
- mapeo y limpieza de datos;
- análisis exploratorio;
- comparación de varios modelos;
- implementación de un modelo híbrido;
- aplicación web con Streamlit;
- contenedor Docker;
- estructura preparada para repositorio Git y despliegue en la nube.

## Autor

Néstor Aliaga
