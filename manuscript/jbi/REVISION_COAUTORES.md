# Guía de revisión para coautores

**Artículo:** *Compounded Evaluation Inflation in Link Prediction on Biomedical Interaction Graphs*
**Destino:** Journal of Biomedical Informatics (Elsevier)
**Rama:** `feat/lp-audit`
**Fecha de esta versión:** 2026-12-19

---

## 1. Qué hay que leer

| Archivo | Qué es |
|---|---|
| `manuscript/jbi/main.pdf` | El artículo, 33 páginas |
| `manuscript/jbi/supplementary.pdf` | Material suplementario, 7 páginas, tres tablas |

Para regenerarlos: `./compile.sh` y `./compile_supplementary.sh` desde `manuscript/jbi/`.
No usen `latexmk`: no está instalado y el `.bst` de Elsevier necesita el ciclo completo de
`pdflatex` + `bibtex` que hacen esos dos scripts.

Esta versión está etiquetada como **`jbi-review-2026-12-19`**. Si quieren reconstruir exactamente el
PDF que están leyendo, aunque la rama ya se haya movido:

```
git checkout jbi-review-2026-12-19
cd manuscript/jbi && ./compile.sh && ./compile_supplementary.sh
```

El PDF lleva números de línea en el margen. **Citen el número de línea en cada comentario**; es la
forma más rápida de que una observación aterrice donde va.

---

## 2. Qué afirma el artículo, en una frase

Que en grafos biomédicos de interacción el AUROC reportado lo fija más el protocolo de evaluación que
el modelo o los datos, que las dos convenciones responsables se componen de forma super-aditiva, y que
tres verificaciones bastan para detectarlo.

Si al terminar de leer esa frase no les parece lo que el artículo demuestra, ese es el comentario más
valioso que pueden hacer, y por favor háganlo primero.

---

## 3. Dónde queremos los ojos de cada quién

Esto sigue el CRediT que ya está declarado en el artículo. No es una restricción: lean todo lo que
quieran. Es dónde su firma los compromete más.

### Validation — Asareel, Abraham, Renato

El punto más expuesto del artículo son las cifras. Cada número del cuerpo debe poder rastrearse a un
artefacto bajo `results/`.

- Tomen **cinco números al azar** del cuerpo y persíganlos hasta su artefacto. Si uno no cuadra,
  repórtenlo con el número de línea.
- Revisen que las afirmaciones de las tablas y del texto **no se contradigan**. Las tablas 3 y 5 son
  las que más números cruzados tienen.
- Las afirmaciones que más pesan, por si quieren concentrarse: el 0.26–0.38 de inflación (§4.1), el
  1.6 de margen promedio (§4.2), el "trece de catorce" (§4.3), el 0.859→0.982 de las columnas vacías
  (§4.5) y el "seis de siete" de `protocheck` (§4.7).

### Methodology y Software — Alejandro

- ¿Se puede **reproducir** desde el repositorio público con lo que dice la sección *Data availability*?
  Si falta un paso, falta.
- ¿El protocolo corregido está descrito con suficiente detalle en §3.2 para que alguien ajeno lo
  reimplemente sin leer nuestro código?
- `protocheck` es un repositorio aparte, público y con licencia MIT. ¿La descripción del artículo
  corresponde a lo que la herramienta realmente hace? En particular, lo que el artículo dice que
  **no** puede ver.

### Writing, review & editing — Nancy, Miriam, y todos

- Claridad por sección. Si una subsección hay que releerla dos veces, dígannos cuál.
- Las **limitaciones de §5.2** son diez incisos. ¿Cada uno se entiende por sí solo? Tres de ellos se
  reescribieron apenas hoy justamente porque no se entendían.
- La **analogía del examen** en la Discusión es nueva. ¿Ayuda o estorba?

---

## 4. Los seis aspectos a revisar

### 4.1 Sobreafirmación

El riesgo principal de este artículo no es equivocarse en un número, es afirmar de más. Por cada
afirmación que les parezca más fuerte que su evidencia, díganlo. Preguntas útiles:

- ¿La afirmación es sobre **nuestro grafo**, sobre los **cinco externos** o sobre **la literatura**?
  El artículo distingue los tres alcances a propósito. Si en algún punto se confunden, es un error.
- ¿Estamos diciendo que los papers auditados **están inflados**, o que **el protocolo infla un modelo
  entrenado en sus grafos**? Son cosas distintas y la limitación (iv) lo reconoce. Si el texto cruza
  esa línea en alguna parte, hay que corregirlo.

### 4.2 Trato a los papers auditados

Este es el aspecto más delicado del artículo y donde más necesitamos su criterio.

Nombramos 21 papers, rerreamos 14 y decimos que 13 de ellos traen un defecto que su texto no describe.
Eso tiene consecuencias para colegas reales.

- ¿El tono es **factual** o en algún lugar suena acusatorio? Buscamos lo primero.
- ¿Hay alguna afirmación sobre un paper que no esté respaldada por su propio código o su propio texto?
- El caso de SaeGraphDTI se cita con su frase textual. ¿Les parece justo el uso de esa cita?
- La limitación (vi) reconoce un escenario que **contradice nuestra lectura** (kmerPMTF). ¿Está
  suficientemente visible, o parece escondida entre las demás?

### 4.3 Estructura y orden

- ¿El orden de los experimentos E1–E8 se sigue sin perderse? La Tabla 2 es el mapa.
- ¿Sobra alguna sección? ¿Falta alguna?
- Las secciones se recortaron mucho esta semana. Si notan un hueco lógico, un "esto antes se
  explicaba y ya no", repórtenlo. Es el error más probable de un recorte agresivo.

### 4.4 Figuras y tablas

Son **ocho**, que es el máximo que permite la revista. No se puede añadir ninguna sin quitar otra.

- ¿Cada una se entiende **solo con su pie**, sin el cuerpo?
- La Figura 2 es una fusión de dos figuras y una tabla. ¿Funciona como una sola, o se lee como un
  collage?
- Si creen que una tabla sobra, dígannos cuál y qué pondrían en su lugar.

### 4.5 Idioma

El artículo va en inglés. Dos convenciones ya decididas, por favor respétenlas al sugerir texto:

- **Sin em dashes (`---`)**: usamos dos puntos, comas o dos oraciones.
- La palabra *survey* solo se usa en *surveyed papers*, los 21 codificados. Los cinco grafos
  recuperados se llaman *external graphs*, nunca *surveyed graphs*.

### 4.6 Cumplimiento de formato

Ya está verificado contra la guía de autores, pero si ven algo fuera de norma, dígannos:

| Requisito | Límite | Estado |
|---|---|---|
| Cuerpo (Introduction→Conclusion) | ≤ 6,000 palabras | 4,988 |
| Figuras y tablas | ≤ 8 | 8 |
| Abstract estructurado | ≤ 300 palabras | 298 |
| Statement of Significance | ≤ 150 palabras | 149 |

El abstract está a dos palabras del tope y el Statement of Significance a una: cualquier cosa que
quieran añadir en cualquiera de los dos exige quitar algo. El conteo del Statement no incluye los
cuatro encabezados de la revista, que son suyos.

---

## 5. Decisiones ya tomadas (no las reabran sin un argumento nuevo)

Para no gastar la revisión en terreno ya recorrido:

1. **Ninguna enfermedad en el título.** La etiqueta de enfermedad es procedencia de datos, no una
   afirmación del artículo.
2. **El cuerpo se queda bajo 6,000 palabras.** Ya costó bajar de 6,143 a 4,988.
3. **Ocho flotantes.** Tres tablas se movieron al suplemento por este límite.
4. **Los apéndices quedaron en uno solo**, el del muestreador y el ruido de etiqueta.

---

## 6. Lo que sigue abierto, y donde más agradecemos presión

Estos son los puntos débiles conocidos. Si tienen una explicación o una referencia, es la aportación
más útil posible:

- **La anomalía de la limitación (ix):** en los cinco grafos externos el margen sobre el piso se
  *abre* al corregir el protocolo, y en el nuestro se *cierra*, 3.6 puntos contra 5.3. No tenemos
  explicación. Se probó la hipótesis de sobreajuste y quedó refutada.
- **Los modelos sin entrenar:** nuestras arquitecturas sin entrenar se quedan en el azar, pero una
  auditoría independiente encontró que un GCN sin entrenar con decodificador de producto punto sobre
  una matriz bipartita sí ordena por grado. No sabemos por qué difieren. Por eso ese resultado está
  acotado a §4.6 y no se promueve al abstract.
- **El ruido de etiqueta:** sabemos que al menos un sexto del efecto atribuido al muestreo de
  negativos es ruido de etiqueta, y que es cota inferior. Un método mejor para acotarlo por arriba
  sería valioso.

---

## 7. Pendientes antes de enviar (no son de redacción)

No hace falta que los revisen, pero conviene que sepan que faltan:

- **DOIs de Zenodo** para los dos repositorios, y etiqueta de release que corresponda al manuscrito
  enviado. Hoy la sección *Data availability* trae un marcador `[STAGE]` con las URLs de GitHub.
- **Octavo autor**: autoría, afiliación, highlights y CRediT, si se confirma.
- Registrar la verificación de la cita `hu2020hgt` en `references_review.csv`.

El **Funding** ya quedó: SECIHTI, a través de la beca del SNII, sin número de premio.

---

## 8. Cómo mandar los comentarios

Lo que les resulte más cómodo, en este orden de preferencia:

1. **Comentarios en el PDF** (Acrobat, Okular, Preview). Es lo más directo y conserva la posición.
2. **Una lista en texto**, con el número de línea al inicio de cada punto.
3. Si tocan el `.tex`, háganlo en una rama propia a partir de `feat/lp-audit` y manden la referencia.
   No editen `main.tex` directamente en la rama compartida.

Para cada comentario, si pueden, marquen qué tan fuerte es:

- **Bloqueante**: no se puede enviar así.
- **Importante**: hay que atenderlo antes de enviar.
- **Sugerencia**: mejora, se evalúa.

Las tablas de `tables/` se regeneran con `analysis/make_manuscript_tables.py`, salvo cuatro que se
mantienen a mano y están marcadas en `HAND_MAINTAINED` dentro de ese script. Si corrigen un número en
una tabla, revisen primero de cuál de los dos tipos es.
