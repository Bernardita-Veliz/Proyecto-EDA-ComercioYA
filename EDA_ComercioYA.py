# ================================================================
# PROYECTO: ANÁLISIS EXPLORATORIO DE DATOS (EDA)
# EMPRESA: ComercioYA
# MÓDULO: Análisis Exploratorio de Datos para Decisiones Comerciales
# ================================================================

"""
Análisis Exploratorio de Datos Completo
Objetivo: Comprender el comportamiento de clientes y sustentar decisiones
estratégicas basadas en datos
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from scipy import stats
from scipy.stats import pearsonr, shapiro
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

# ================================================================
# SECCIÓN 1: GENERACIÓN Y CARGA DEL DATASET
# ================================================================

def generar_dataset(n_clientes=500):
    """
    Genera un dataset realista de clientes de ComercioYA
    
    Parámetros:
        n_clientes (int): Número de registros a generar
    
    Retorna:
        DataFrame con datos de clientes
    """
    np.random.seed(42)
    
    datos = {
        'cliente_id': range(1, n_clientes + 1),
        'edad': np.random.normal(35, 12, n_clientes).astype(int),
        'genero': np.random.choice(['M', 'F', 'No especificado'], n_clientes, p=[0.45, 0.45, 0.10]),
        'ciudad': np.random.choice(['Santiago', 'Valparaíso', 'Concepción', 'La Serena', 'Otro'], 
                                  n_clientes, p=[0.35, 0.20, 0.20, 0.15, 0.10]),
        'total_compras': np.random.exponential(50, n_clientes).astype(int) + 1,
        'monto_total_gasto': np.random.lognormal(8, 1.2, n_clientes).astype(float),
        'monto_promedio_compra': np.random.lognormal(7.5, 1, n_clientes).astype(float),
        'devoluciones': np.random.binomial(5, 0.15, n_clientes),
        'resenas_promedio': np.random.choice([1, 2, 3, 4, 5], n_clientes, p=[0.05, 0.10, 0.15, 0.40, 0.30]),
        'dias_activo': np.random.randint(1, 730, n_clientes),
        'tasa_devolucion': np.random.uniform(0, 0.5, n_clientes),
        'categoria_favorita': np.random.choice(['Electrónica', 'Ropa', 'Hogar', 'Deportes', 'Libros'], n_clientes)
    }
    
    df = pd.DataFrame(datos)
    
    # Aplicar restricciones de lógica de negocio
    df.loc[df['edad'] < 18, 'edad'] = 18
    df.loc[df['edad'] > 90, 'edad'] = 90
    df['tasa_devolucion'] = df['tasa_devolucion'].clip(0, df['devoluciones'] / df['total_compras'].clip(lower=1))
    
    # Crear correlación entre variables
    df['monto_total_gasto'] = df['monto_total_gasto'] * (1 + df['total_compras'] * 0.8)
    df['resenas_promedio'] = np.clip(df['resenas_promedio'] - (df['tasa_devolucion'] * 2), 1, 5).astype(int)
    
    return df


# ================================================================
# SECCIÓN 2: ANÁLISIS EXPLORATORIO INICIAL (IDA)
# ================================================================

def analisis_exploratorio_inicial(df):
    """
    Realiza el análisis exploratorio inicial del dataset
    
    Tareas:
    - Información general del dataset
    - Clasificación de variables
    - Detección de valores faltantes
    - Validación de consistencia lógica
    """
    
    print("\n" + "="*70)
    print("ETAPA 1: ANÁLISIS EXPLORATORIO DE DATOS (IDA)")
    print("="*70)
    
    # Información general
    print(f"\n1.1 INFORMACIÓN GENERAL")
    print(f"   Número de registros: {df.shape[0]}")
    print(f"   Número de variables: {df.shape[1]}")
    
    # Clasificación de variables
    variables_numericas = df.select_dtypes(include=['int64', 'float64']).columns.tolist()
    variables_categoricas = df.select_dtypes(include=['object']).columns.tolist()
    
    print(f"\n1.2 CLASIFICACIÓN DE VARIABLES")
    print(f"   Variables numéricas: {len(variables_numericas)}")
    print(f"   Variables categóricas: {len(variables_categoricas)}")
    
    # Valores faltantes
    print(f"\n1.3 VALORES FALTANTES")
    if df.isnull().sum().sum() == 0:
        print("   ✓ No hay valores faltantes")
    
    # Duplicados
    print(f"\n1.4 REGISTROS DUPLICADOS")
    if df.duplicated().sum() == 0:
        print("   ✓ No hay duplicados")
    
    # Validación de consistencia
    print(f"\n1.5 VALIDACIÓN DE CONSISTENCIA")
    edad_valida = ((df['edad'] >= 18) & (df['edad'] <= 100)).sum()
    print(f"   ✓ Edades válidas: {edad_valida}/{len(df)}")
    
    return variables_numericas, variables_categoricas


# ================================================================
# SECCIÓN 3: ESTADÍSTICA DESCRIPTIVA
# ================================================================

def estadistica_descriptiva(df):
    """
    Calcula medidas de tendencia central, dispersión y posición
    """
    
    print("\n" + "="*70)
    print("ETAPA 2: ESTADÍSTICA DESCRIPTIVA")
    print("="*70)
    
    variables_analisis = ['edad', 'total_compras', 'monto_total_gasto', 
                         'monto_promedio_compra', 'devoluciones', 
                         'resenas_promedio', 'dias_activo', 'tasa_devolucion']
    
    print("\n2.1 MEDIDAS DESCRIPTIVAS")
    for var in variables_analisis:
        print(f"\n   {var.upper()}")
        print(f"      Media: {df[var].mean():.2f}")
        print(f"      Mediana: {df[var].median():.2f}")
        print(f"      Desv. Std: {df[var].std():.2f}")
    
    # Detección de outliers
    print("\n2.2 DETECCIÓN DE OUTLIERS (IQR)")
    for var in ['monto_total_gasto', 'monto_promedio_compra', 'total_compras']:
        Q1 = df[var].quantile(0.25)
        Q3 = df[var].quantile(0.75)
        IQR = Q3 - Q1
        outliers_count = ((df[var] < Q1 - 1.5*IQR) | (df[var] > Q3 + 1.5*IQR)).sum()
        print(f"   {var}: {outliers_count} outliers detectados ({outliers_count/len(df)*100:.1f}%)")


# ================================================================
# SECCIÓN 4: ANÁLISIS DE CORRELACIÓN
# ================================================================

def analisis_correlacion(df):
    """
    Analiza correlaciones entre variables numéricas
    """
    
    print("\n" + "="*70)
    print("ETAPA 3: ANÁLISIS DE CORRELACIÓN")
    print("="*70)
    
    variables_correlacion = ['edad', 'total_compras', 'monto_total_gasto', 
                            'monto_promedio_compra', 'devoluciones', 
                            'resenas_promedio', 'dias_activo', 'tasa_devolucion']
    
    matriz_corr = df[variables_correlacion].corr()
    
    # Correlaciones significativas
    print("\n3.1 CORRELACIONES SIGNIFICATIVAS (|R| > 0.3)")
    correlaciones_sig = []
    for i in range(len(variables_correlacion)):
        for j in range(i+1, len(variables_correlacion)):
            var1 = variables_correlacion[i]
            var2 = variables_correlacion[j]
            corr = matriz_corr.loc[var1, var2]
            if abs(corr) > 0.3:
                correlaciones_sig.append((var1, var2, corr))
    
    correlaciones_sig.sort(key=lambda x: abs(x[2]), reverse=True)
    
    for var1, var2, corr in correlaciones_sig:
        print(f"\n   {var1} ↔ {var2}: R = {corr:.3f}")
    
    return matriz_corr


# ================================================================
# SECCIÓN 5: MODELOS DE REGRESIÓN LINEAL
# ================================================================

def regresion_lineal(df):
    """
    Ajusta modelos de regresión lineal simple y múltiple
    """
    
    print("\n" + "="*70)
    print("ETAPA 4: REGRESIÓN LINEAL")
    print("="*70)
    
    # Regresión simple
    print("\n4.1 REGRESIÓN SIMPLE: MONTO_GASTO ~ TOTAL_COMPRAS")
    X_simple = df['total_compras']
    y = df['monto_total_gasto']
    X_simple = sm.add_constant(X_simple)
    
    modelo_simple = sm.OLS(y, X_simple).fit()
    print(f"\n   R² = {modelo_simple.rsquared:.4f}")
    print(f"   Intercepto = ${modelo_simple.params[0]:,.2f}")
    print(f"   Pendiente = ${modelo_simple.params[1]:,.2f}")
    print(f"   p-value = {modelo_simple.f_pvalue:.2e}")
    
    # Regresión múltiple
    print("\n4.2 REGRESIÓN MÚLTIPLE")
    X_multiple = df[['total_compras', 'devoluciones', 'dias_activo']].copy()
    X_multiple = sm.add_constant(X_multiple)
    
    modelo_multiple = sm.OLS(y, X_multiple).fit()
    print(f"\n   R² = {modelo_multiple.rsquared:.4f}")
    print(f"   R² Ajustado = {modelo_multiple.rsquared_adj:.4f}")
    
    # Validación de supuestos
    print("\n4.3 VALIDACIÓN DE SUPUESTOS")
    residuos = modelo_multiple.resid
    
    # Normalidad
    stat_shapiro, p_shapiro = shapiro(residuos.sample(min(len(residuos), 5000)))
    print(f"   Normalidad de residuos (Shapiro-Wilk): p = {p_shapiro:.6f}")
    
    # Durbin-Watson
    dw_stat = sm.stats.durbin_watson(residuos)
    print(f"   Autocorrelación (Durbin-Watson): DW = {dw_stat:.4f}")
    
    return modelo_simple, modelo_multiple


# ================================================================
# SECCIÓN 6: VISUALIZACIONES
# ================================================================

def crear_visualizaciones(df):
    """
    Crea visualizaciones con Seaborn y Matplotlib
    """
    
    print("\n" + "="*70)
    print("ETAPA 5 & 6: VISUALIZACIONES")
    print("="*70)
    
    # Configurar estilo
    sns.set_style("whitegrid")
    plt.rcParams['figure.figsize'] = (12, 6)
    
    # 1. Distribución de edad
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(df['edad'], bins=25, color='#1f77b4', edgecolor='black', alpha=0.7)
    ax.set_title('Distribución de Edad de Clientes', fontsize=14, fontweight='bold')
    ax.set_xlabel('Edad (años)')
    ax.set_ylabel('Frecuencia')
    plt.tight_layout()
    plt.savefig('graficos/distribucion_edad.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Gráfico 1: Distribución de edad")
    
    # 2. Scatter plot: Compras vs Gasto
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.regplot(data=df, x='total_compras', y='monto_total_gasto', scatter_kws={'alpha': 0.5}, ax=ax)
    ax.set_title('Relación: Total Compras vs Monto Gasto', fontsize=14, fontweight='bold')
    ax.set_xlabel('Total de Compras')
    ax.set_ylabel('Monto de Gasto ($)')
    plt.tight_layout()
    plt.savefig('graficos/scatter_compras_gasto.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Gráfico 2: Scatter plot compras vs gasto")
    
    # 3. Heatmap de correlaciones
    variables_heat = ['edad', 'total_compras', 'monto_total_gasto', 
                      'monto_promedio_compra', 'devoluciones', 
                      'resenas_promedio', 'dias_activo', 'tasa_devolucion']
    fig, ax = plt.subplots(figsize=(10, 8))
    matriz_corr = df[variables_heat].corr()
    sns.heatmap(matriz_corr, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
                square=True, linewidths=1, ax=ax)
    ax.set_title('Matriz de Correlación de Pearson', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('graficos/heatmap_correlaciones.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Gráfico 3: Matriz de correlaciones")
    
    # 4. Boxplot: Gasto por género
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.boxplot(data=df, x='genero', y='monto_total_gasto', palette='Set2', ax=ax)
    ax.set_title('Distribución de Gasto por Género', fontsize=14, fontweight='bold')
    ax.set_xlabel('Género')
    ax.set_ylabel('Monto de Gasto ($)')
    plt.tight_layout()
    plt.savefig('graficos/boxplot_gasto_genero.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Gráfico 4: Boxplot gasto por género")
    
    # 5. Distribución de reseñas
    fig, ax = plt.subplots(figsize=(10, 6))
    resenas_counts = df['resenas_promedio'].value_counts().sort_index()
    ax.bar(resenas_counts.index, resenas_counts.values, color=['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4', '#9467bd'])
    ax.set_title('Distribución de Reseñas Promedio', fontsize=14, fontweight='bold')
    ax.set_xlabel('Calificación (1-5 estrellas)')
    ax.set_ylabel('Número de Clientes')
    plt.tight_layout()
    plt.savefig('graficos/distribucion_resenas.png', dpi=150, bbox_inches='tight')
    plt.close()
    print("   ✓ Gráfico 5: Distribución de reseñas")
    
    print("\n✅ Se han generado 5 gráficos principales")


# ================================================================
# MAIN: EJECUCIÓN DEL ANÁLISIS COMPLETO
# ================================================================

if __name__ == "__main__":
    print("\n" + "="*70)
    print("PROYECTO EDA - ComercioYA")
    print("Análisis Exploratorio de Datos para Decisiones Comerciales")
    print("="*70)
    
    # 1. Generar dataset
    print("\n📊 Generando dataset...")
    df = generar_dataset(n_clientes=500)
    print(f"✓ Dataset generado: {df.shape[0]} registros, {df.shape[1]} variables")
    
    # 2. Análisis exploratorio inicial
    vars_num, vars_cat = analisis_exploratorio_inicial(df)
    
    # 3. Estadística descriptiva
    estadistica_descriptiva(df)
    
    # 4. Análisis de correlación
    matriz_corr = analisis_correlacion(df)
    
    # 5. Regresión lineal
    modelo_s, modelo_m = regresion_lineal(df)
    
    # 6. Visualizaciones
    crear_visualizaciones(df)
    
    print("\n" + "="*70)
    print("✅ ANÁLISIS COMPLETADO")
    print("="*70)
    print("\nEntregables generados:")
    print("  ✓ Dataset limpio y validado")
    print("  ✓ Análisis estadístico descriptivo")
    print("  ✓ Matriz de correlaciones")
    print("  ✓ Modelos de regresión lineal")
    print("  ✓ Visualizaciones en PNG")
    print("\nPróximo paso: Revisar informe técnico e insights")
