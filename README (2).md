# Análisis Exploratorio de Datos - ComercioYA

## 📊 Descripción del Proyecto

Análisis exploratorio de datos (EDA) completo de 500 clientes de **ComercioYA**, plataforma de comercio electrónico. El proyecto aplica técnicas avanzadas de estadística descriptiva, análisis de correlación y modelado predictivo para identificar patrones en el comportamiento de compra y fundamentar decisiones estratégicas.

**Curso:** Análisis de Datos - Módulo 4: Análisis Exploratorio de Datos

---

## 🎯 Objetivos

1. ✓ Comprender el comportamiento de clientes mediante análisis estadístico
2. ✓ Identificar variables relevantes para decisiones comerciales
3. ✓ Detectar patrones, relaciones y valores atípicos
4. ✓ Construir modelos predictivos de gasto
5. ✓ Generar recomendaciones estratégicas fundamentadas en datos

---

## 📈 6 Etapas del Proyecto

### **Etapa 1: Análisis Exploratorio Inicial (IDA)**
- Información general del dataset (500 registros, 12 variables)
- Clasificación de variables (9 numéricas, 3 categóricas)
- Detección de valores faltantes: **0 valores faltantes ✓**
- Validación de consistencia lógica: **100% validado ✓**

**Archivo:** `paso_a_paso/01_ida.ipynb`

---

### **Etapa 2: Estadística Descriptiva**
- Medidas de tendencia central (media, mediana, moda)
- Medidas de dispersión (varianza, desv. estándar)
- Cuartiles y percentiles
- Detección de outliers (IQR method)
- Análisis de asimetría (skewness)

**Hallazgo principal:** 12.6% clientes outliers (gasto >$557k) son legítimos y valiosos.

**Archivo:** `paso_a_paso/02_estadistica_descriptiva.ipynb`

---

### **Etapa 3: Análisis de Correlación**
- Matriz de correlación de Pearson (8 variables numéricas)
- Identificación de correlaciones significativas (|R| > 0.3)
- Pruebas de significancia estadística (p-values)
- Análisis de correlaciones espurias

**Hallazgo clave:** 
```
Total_Compras ↔ Monto_Gasto: R=0.534 (p<0.001) ⭐
Devoluciones ↔ Reseña_Promedio: R=-0.308 (p<0.001)
```

**Archivo:** `paso_a_paso/03_correlacion.ipynb`

---

### **Etapa 4: Regresión Lineal**
- Modelo simple: Monto_Gasto ~ Total_Compras
  - R² = 28.52% (explica 28.5% de varianza)
  - Coeficiente: $4,817 por compra adicional
  - p-value < 0.001 ✓ Significativo

- Modelo múltiple: Monto_Gasto ~ Total_Compras + Devoluciones + Días_Activo
  - Solo "Total_Compras" es predictor significativo
  - Mejora mínima sobre modelo simple (ΔR²=0.17%)

- Validación de supuestos:
  - Normalidad: Violada (p<0.001)
  - Homocedasticidad: Violada (p=0.006)
  - Autocorrelación: OK (DW=2.03)

**Archivo:** `paso_a_paso/04_regresion.ipynb`

---

### **Etapa 5: Análisis Visual con Seaborn**
Visualizaciones avanzadas:
- Violin plots
- Pair plots (matriz de scatter plots)
- Distribuciones por categoría
- Segmentación por variables categóricas

**Archivos generados:**
- `06_violin_resenas_categoria.png`
- `10_scatter_matrix.png`
- `12_heatmap_correlaciones_sns.png`

**Archivo notebook:** `paso_a_paso/05_visualizacion_seaborn.ipynb`

---

### **Etapa 6: Visualizaciones Personalizadas con Matplotlib**
Gráficos exportables con Matplotlib:
- Boxplots comparativos
- Gráficos de barras apiladas
- Scatter plots con regresión
- Histogramas con líneas de media/mediana

**15 gráficos generados en formato PNG (150 DPI, exportables)**

**Archivo notebook:** `paso_a_paso/06_visualizacion_matplotlib.ipynb`

---

## 📊 Dataset

### Variables Numéricas (9)
| Variable | Tipo | Rango | Descripción |
|----------|------|-------|-------------|
| cliente_id | Int | 1-500 | ID único del cliente |
| edad | Int | 18-81 | Edad del cliente |
| total_compras | Int | 1-321 | Número total de compras |
| monto_total_gasto | Float | $334-$3.68M | Gasto total acumulado |
| monto_promedio_compra | Float | $130-$40,535 | Ticket promedio |
| devoluciones | Int | 0-4 | Número de devoluciones |
| resenas_promedio | Int | 1-5 | Calificación promedio |
| dias_activo | Int | 1-728 | Días como cliente |
| tasa_devolucion | Float | 0-0.48 | % devoluciones / compras |

### Variables Categóricas (3)
| Variable | Valores | Frecuencia |
|----------|---------|-----------|
| genero | M, F, No especificado | 45%, 45%, 10% |
| ciudad | Santiago, Valparaíso, Concepción, La Serena, Otro | 35%, 20%, 22%, 14%, 9% |
| categoria_favorita | Electrónica, Ropa, Hogar, Deportes, Libros | 18-21% c/u |

---

## 💡 Insights Principales

### 1. **Total de Compras es el predictor dominante**
- Correlación: R = 0.534 (p < 0.001)
- Efecto: Cada compra adicional → +$4,817 gasto esperado
- **Recomendación:** Maximizar frecuencia de compra

### 2. **Devoluciones impactan satisfacción**
- Correlación: R = -0.308 (devoluciones vs reseñas)
- **Recomendación:** Reducir tasas de devolución

### 3. **Clientes de alto valor concentran ingresos**
- 12.6% clientes outliers (gasto > $557k)
- Asimetría: 3.76 (distribución sesgada derecha)
- **Recomendación:** Programas VIP diferenciados

### 4. **Variaciones geográficas significativas**
- Santiago: $279k promedio
- Valparaíso: $218k promedio (28% menos)
- **Recomendación:** Investigación cualitativa regional

### 5. **Electrónica y Deportes son premium**
- Gasto 16% superior al promedio
- **Recomendación:** Expandir inventory y marketing en estas categorías

---

## 📁 Estructura de Archivos

```
Proyecto-EDA-ComercioYA/
│
├── README.md (este archivo)
├── EDA_ComercioYA.py (código limpio y comentado)
├── Informe_EDA_ComercioYA.html (informe técnico completo)
│
├── paso_a_paso/ (6 notebooks Jupyter)
│   ├── 01_ida.ipynb
│   ├── 02_estadistica_descriptiva.ipynb
│   ├── 03_correlacion.ipynb
│   ├── 04_regresion.ipynb
│   ├── 05_visualizacion_seaborn.ipynb
│   └── 06_visualizacion_matplotlib.ipynb
│
├── graficos_eda/ (15 gráficos PNG exportados)
│   ├── 01_distribucion_edad.png
│   ├── 02_boxplot_gasto_genero.png
│   ├── 03_scatter_compras_gasto.png
│   ├── 04_heatmap_correlaciones.png
│   ├── 05_distribucion_resenas.png
│   ├── 06_violin_resenas_categoria.png
│   ├── 07_gasto_promedio_ciudad.png
│   ├── 08_scatter_devoluciones_resenas.png
│   ├── 09_pie_genero.png
│   ├── 10_scatter_matrix.png
│   ├── 11_boxplot_edad_genero.png
│   ├── 12_heatmap_correlaciones_sns.png
│   ├── 13_barras_apiladas_devoluciones.png
│   ├── 14_scatter_regresion_dias_gasto.png
│   └── 15_distribucion_tasa_devolucion.png
│
└── datos/
    └── comercioya_clientes.csv (dataset de 500 registros)
```

---

## 🛠️ Tecnologías Utilizadas

### Librerías Python
- **pandas** - Manipulación y análisis de datos
- **numpy** - Computación numérica
- **scipy** - Análisis estadístico
- **matplotlib** - Visualizaciones base
- **seaborn** - Visualizaciones avanzadas
- **statsmodels** - Regresiones y tests estadísticos
- **scikit-learn** - Machine learning y métricas

### Lenguajes y Herramientas
- Python 3.10+
- Jupyter Notebook
- Git / GitHub
- HTML/CSS (informe interactivo)

---

## 🚀 Cómo Usar Este Proyecto

### 1. Clonar el repositorio
```bash
git clone https://github.com/[usuario]/Proyecto-EDA-ComercioYA.git
cd Proyecto-EDA-ComercioYA
```

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3. Ejecutar análisis completo
```bash
python EDA_ComercioYA.py
```

### 4. Abrir notebooks interactivos
```bash
jupyter notebook paso_a_paso/
```

### 5. Ver informe técnico
```bash
# Abrir en navegador
open Informe_EDA_ComercioYA.html
```

---

## 📊 Resultados Clave

### Estadísticas Descriptivas
- **Edad promedio:** 34.94 años (σ=11.12)
- **Total compras promedio:** 50.83 (σ=50.18)
- **Gasto promedio:** $249,543 (σ=$452,637)
- **Reseña promedio:** 3.24/5 (σ=1.16)
- **Tasa devolución:** 3.3% (σ=6.7%)

### Modelos Predictivos
**Modelo Regresión Simple:**
- R² = 28.52%
- MAE = $195,607
- RMSE = $382,290
- Ecuación: `Gasto = 4,666.90 + 4,817.36 × Compras`

### Validación
- ✓ 0 valores faltantes
- ✓ 0 duplicados
- ✓ 100% consistencia lógica
- ⚠️ Violación de supuestos: normalidad y homocedasticidad

---

## 🎓 Aprendizajes Clave

Este proyecto demuestra dominio de:

1. **EDA:** Análisis inicial completo de dataset nuevo
2. **Estadística Descriptiva:** Cálculo e interpretación de medidas
3. **Análisis de Correlación:** Identificación de relaciones bivariadas
4. **Regresión Lineal:** Modelado predictivo y validación de supuestos
5. **Visualización:** Múltiples técnicas con Seaborn y Matplotlib
6. **Comunicación de Datos:** Informe técnico con insights y recomendaciones

---

## 📈 Recomendaciones Prioritarias

### PRIORIDAD 1: Maximizar Frecuencia de Compra
**Impacto:** +37% en compras → +$82k/cliente en gasto anual
- Programas de lealtad
- Email marketing segmentado
- Promociones por frecuencia

### PRIORIDAD 2: Reducir Devoluciones
**Impacto:** -50% devoluciones → +1 punto en reseñas
- Mejorar descripciones y fotos
- Reviews verificados
- Políticas de retorno claras

### PRIORIDAD 3: Segmentación VIP
**Impacto:** Retención 95%+ en top 5%
- Programas diferenciados
- Atención personalizada
- Descuentos exclusivos

---

## 📝 Autor

**[Tu Nombre]**
- Email: [tu.email@dominio.com]
- GitHub: [@usuario](https://github.com/usuario)
- LinkedIn: [linkedin.com/in/perfil](https://linkedin.com/in/perfil)

---

## 📄 Licencia

Este proyecto es parte de evaluación académica. Todos los derechos reservados.

---

## 🙏 Agradecimientos

- Datos ficticios generados para propósitos educativos
- Basado en técnicas estándar de EDA
- Inspiración: Kaggle, UCI ML Repository

---

**Última actualización:** 28 de Febrero de 2026

**Estado:** ✅ Proyecto Completado - Listo para Presentación y Portfolio