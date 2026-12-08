# AndinaBot — asistente de posventa para ElectroAndina

Proyecto integrador del curso **Modelos Generativos de IA (ISIA-119)**, Universidad Privada Antenor Orrego (UPAO), periodo 2026-II, grupo 10.

**Autor:** Ramiro Alfonso Alfaro Honores — ralfaroh1@upao.edu.pe

> ⚠️ Prototipo académico. **ElectroAndina es una tienda ficticia** y todos los datos de la tienda (teléfono, correo, horarios, medios de pago) son inventados.

---

## 1. Caso de negocio

ElectroAndina es una tienda peruana ficticia de electrodomésticos en línea. Su equipo de posventa recibe consultas repetitivas (estado del pedido, cancelaciones, devoluciones, cambio de dirección, facturas, medios de pago) y los clientes escriben de forma coloquial y con errores de tipeo.

**AndinaBot** es un asistente virtual en español que atiende estas consultas, protege los datos personales del cliente y deriva a un asesor humano los casos delicados (reclamos, cobros indebidos, sospecha de estafa).

## 2. Enfoque técnico

| Elemento | Decisión |
|---|---|
| Familia de modelo | LLM de texto generativo (solo decodificador) |
| Modelo base | **Qwen3-1.7B** (Apache-2.0, pesos abiertos, modo "thinking" desactivado) |
| Candidato descartado | Llama 3.2 3B Instruct (licencia comunitaria, acceso restringido) |
| Ajuste fino | **QLoRA** (NF4 4-bit, cómputo fp16) en Colab con GPU T4 |
| LoRA | r=16, alpha=32, dropout 0.05, módulos q,k,v,o,gate,up,down |
| Entrenamiento | 2 épocas, lr 2e-4, cosine, batch efectivo 16, semilla 42 |
| Datos | Bitext Customer Support (EN) → traducido al español con MarianMT, 1531 ejemplos (1224 train / 153 val / 154 test) |

La comparación entre los dos candidatos se hizo con una matriz de criterios A–E (en el notebook 02).

## 3. Resultados (conjunto de prueba, n = 154)

| Modelo | ROUGE-L | BERTScore-F1 | Respuestas con datos no verificados |
|---|---|---|---|
| Base (sin ajuste) | 0.157 | 0.688 | 9 / 154 |
| QLoRA, datos sin filtrar | 0.282 | 0.753 | 14 / 154 |
| QLoRA, datos filtrados | **0.285** | **0.754** | 13 / 154 |

Las métricas de equidad (brecha formal vs. coloquial y sin typo vs. con typo, antes y después de mitigar) y la matriz de riesgos **EICE** están en el informe IEEE.

**Hallazgo principal:** tanto el modelo base como el ajustado afirman datos que nadie les dio (el base inventa URLs; el ajustado menciona "aplicación móvil" o PayPal). Filtrar los datos de entrenamiento casi no ayuda, porque parte de ese comportamiento viene del modelo preentrenado. Por eso la mitigación principal es **externa al modelo**.

## 4. Salvaguardas de la demo

- **Ocultamiento de datos personales** (DNI, tarjeta, teléfono, correo) antes de enviar el texto al modelo.
- **Derivación a humano** por reglas (palabras de riesgo como estafa o cobro indebido) y botón "Hablar con un asesor humano".
- **Ficha verificada de la tienda**: los datos de contacto y los medios de pago se responden desde la ficha, no desde el modelo.
- **Sanitizador de salida**: elimina frases con URLs o medios de pago no verificados y avisa al cliente.
- **Explicabilidad**: panel con los casos de entrenamiento más parecidos y las acciones del guardarraíl.
- **Registro de supervisión humana** de cada intervención.
- Aviso permanente de que el cliente conversa con una IA.

Marco ético de referencia: Ley N.° 29733 (Perú), Recomendación de la UNESCO (2021) e IEEE Ethically Aligned Design.

## 5. Estructura del repositorio

```
notebooks/
  01_preparacion_dataset.ipynb       # carga, muestreo, traducción, limpieza y división
  01b_parche_marcadores.ipynb        # normaliza marcadores {{...}} al español
  02_matriz_y_baseline.ipynb         # matriz A–E y línea base
  03_qlora_entrenamiento_y_evaluacion.ipynb
  04_demo_andinabot.ipynb            # demo con Gradio y guardarraíles
data/                                # train.jsonl, val.jsonl, test.jsonl
resultados/                          # métricas JSON, predicciones, comparación CSV, curva de pérdida
revision_manual.csv                  # revisión manual de la traducción
informe/                             # informe en formato IEEE
README.md
```

## 6. Cómo reproducirlo

Todo se ejecuta en **Google Colab (GPU T4)** con Google Drive montado. Los archivos se guardan en la carpeta `isia119/` de tu Drive.

1. Ejecuta `01_preparacion_dataset` y luego `01b_parche_marcadores` (genera `data/`).
2. Ejecuta `02_matriz_y_baseline` (genera la línea base en `resultados/`).
3. Ejecuta `03_qlora_entrenamiento_y_evaluacion`. Con `FILTRAR = True` entrena la variante filtrada; con `False`, la variante sin filtrar. Guarda el adaptador en `isia119/adapter_<RUN>`.
4. Ejecuta `04_demo_andinabot`. Carga Qwen3-1.7B en 4 bits más el adaptador y lanza la interfaz Gradio con un enlace público temporal.

Dependencias principales: `transformers`, `peft`, `bitsandbytes`, `trl`/`accelerate`, `gradio>=5,<6`, `bert-score`.

**Adaptadores entrenados (LoRA):** https://drive.google.com/drive/folders/1i2P4Qn0zlSXwQkN3zCtW43YJnRv5AUGx?usp=sharing

**Video de respaldo de la demo:** https://drive.google.com/file/d/1qmZuTBUapxTAUtKfSv9jYSn7KNdRtSXW/view?usp=sharing

## 7. Limitaciones

- Conjunto de prueba pequeño (154 ejemplos) y una sola corrida de entrenamiento; no hay intervalos de confianza para ROUGE-L.
- Los datos son sintéticos y traducidos automáticamente: alrededor del 13 % de las traducciones revisadas eran deficientes y hay residuos de tipeos del inglés.
- No se hicieron pruebas adversariales sistemáticas (intentos de burlar los guardarraíles).
- El modelo ajustado dejó de ofrecer por sí solo la derivación a un humano; por eso la derivación se hace con reglas y botón.
- La medida de "datos no verificados" es una heurística por expresiones regulares, no una verificación factual completa.
- Los datos de la tienda son ficticios; un despliegue real requeriría integrarse con sistemas reales de pedidos y revisión legal.

## 8. Licencias y atribución

- Modelo base: Qwen3-1.7B, licencia Apache-2.0.
- Datos de origen: [Bitext Customer Support LLM Chatbot Training Dataset](https://huggingface.co/datasets/bitext/Bitext-customer-support-llm-chatbot-training-dataset), licencia **CDLA-Sharing-1.0**. Los archivos de `data/` son una versión derivada (muestra, traducida y limpiada) y se comparten bajo los mismos términos.
- Traducción: modelo MarianMT `Helsinki-NLP/opus-mt-en-es`.
- Código de este repositorio: uso académico.
