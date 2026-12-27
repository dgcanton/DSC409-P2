# Registro de reproducción — Artefacto v3.0

## 1. Verificación técnica automatizada (entorno limpio)

| Campo | Valor |
|---|---|
| Fecha | 19/12/2026, 16:57–17:07 UTC (9.8 min de ejecución del notebook) |
| Ejecutor | Verificación automatizada en un contenedor Linux nuevo (no sustituye la auditoría del integrante, sección 2) |
| Máquina | Linux x86-64, 2 núcleos, sin GPU |
| Entorno | `python3 -m venv` nuevo con Python 3.13.18; sin paquetes previos |
| Dependencias | `pip install -r requirements.txt` (versiones exactas); `pip freeze` completo en `pip_freeze_entorno_limpio.txt` |
| Archivos copiados | notebook, `codigo/`, `config_v3.json`, `registro_congelamiento.txt`, `prueba_evaluada.lock`, `reproduccion/referencia_huellas.json`, `requirements.txt`. **Sin** `resultados/`, `modelos/` ni `figuras/` |
| Semillas | datos 42; modelos 1–5; bootstrap 2026; perturbación 1000–1009 |
| Comando | `jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=1800 Artefacto_v3_aprobacion.ipynb` |
| Resultado | 0 errores; notebook ejecutado guardado como `Artefacto_v3_ejecutado_entorno_limpio.ipynb` |

### Salida obtenida frente a la referencia

| Archivo | Huella | Resultado |
|---|---|---|
| `resultados_validacion.csv` | 9fb8e9c0683ae7f4… | COINCIDE |
| `resultados_prueba.csv` | 0ed1a61cd9f69c39… | COINCIDE |
| `comparaciones_prueba.csv` | b3aec74de8a44513… | COINCIDE |
| `resumen_fallos.json` | 96 / 105 / 16 / 450 | Idéntico |
| `capacidad_tutorias.csv` | comparación byte a byte | Idéntico |
| `limites_resumen.csv` | métricas F1, AUC y épocas | Idénticas |

### Discrepancias

| ID | Discrepancia | Causa | Impacto |
|---|---|---|---|
| X-01 | Tiempos de entrenamiento distintos (p. ej., RBF con presupuesto de P2: 11.2 s frente a 7.2 s) | Dependen de la carga de la máquina; durante la verificación se ejecutaban otros procesos | Ninguno sobre métricas; los tiempos se reportan como orientativos |
| X-02 | `torch` se instaló desde PyPI (rueda genérica) porque el índice de PyTorch para CPU no estaba disponible en la red de verificación | Restricción de red | Ninguno: mismas versiones y resultados idénticos |
| X-03 | `capacidad_tutorias.py` se ejecutó por separado (el notebook se actualizó después para incluirlo) | Script añadido tras la primera versión del notebook | Ninguno: salida idéntica byte a byte |

## 2. Auditoría del integrante distinto del autor principal (a completar)

| Campo | Valor |
|---|---|
| Auditor (nombre y rol) | Eduardo Mendez Villuendas (Validación) |
| Autor principal del código | Agustín Armando Galindo Ozuna (Ingeniería) |
| Fecha y hora | |
| Sistema operativo / CPU / RAM | |
| Versión de Python | |
| Pasos seguidos (copiar comandos) | |
| ¿`pip install -r requirements.txt` sin errores? | |
| Tiempo de ejecución del notebook | |
| Huellas (`python codigo/huella.py`) | validación: ___ · prueba: ___ · comparaciones: ___ |
| Discrepancias observadas | |
| Firma / conformidad | |

Si alguna huella dice DIFIERE, anotar la versión de `torch`/`numpy` y la diferencia en `resultados_prueba.csv` (las diferencias de 1e-4 por sistema operativo o CPU son posibles y deben explicarse, no ocultarse).
