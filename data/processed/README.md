# data/processed

This folder holds `studychat_prompts.csv.gz`, the model-ready table. It is **not stored in Git**: it reproduces StudyChat prompts and pseudonymous student identifiers, and StudyChat is distributed through gated access on Hugging Face. Regenerate it with the full pipeline (path A in the main README); `python -m src.checks` verifies it against the SHA-256 recorded in `../DATA_MANIFEST.json`.

Esta carpeta contiene `studychat_prompts.csv.gz`, la tabla lista para el modelo. **No se guarda en Git**: reproduce preguntas de StudyChat e identificadores seudonimizados de estudiantes, y StudyChat se distribuye con acceso condicionado en Hugging Face. Se regenera con el pipeline completo (ruta A del README principal); `python -m src.checks` la verifica contra el SHA-256 registrado en `../DATA_MANIFEST.json`.
