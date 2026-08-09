import pandas as pd
import numpy as np
from scipy import stats
from sklearn.feature_selection import SelectKBest, f_regression, mutual_info_regression

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

print("="*70)
print("PASO 1: Carga del dataset preprocesado")
print("="*70)
df = pd.read_csv("/home/claude/work/repositorio/ventas_sucursal_clean.csv")
print(f"Dimensiones: {df.shape[0]} filas x {df.shape[1]} columnas")
print(df.dtypes)

print("\n" + "="*70)
print("PASO 2: Definición de variable objetivo y variables candidatas")
print("="*70)
target = "utilidad"
num_features = ["dias_alquiler", "monto_alquiler", "monto_gasto"]
cat_features = ["sucursal", "tipo_vehiculo", "tipo_cliente", "id_empleado"]
print(f"Variable objetivo (target): {target}")
print(f"Variables numéricas candidatas: {num_features}")
print(f"Variables categóricas candidatas: {cat_features}")

print("\n" + "="*70)
print("PASO 3: Correlación de Pearson (variables numéricas vs. utilidad)")
print("="*70)
corr = df[num_features + [target]].corr(method="pearson")[target].drop(target)
corr_df = corr.abs().sort_values(ascending=False).rename("correlacion_abs")
print(corr_df.to_frame())

print("\n" + "="*70)
print("PASO 4: Prueba estadística F (ANOVA) - SelectKBest sobre variables numéricas")
print("="*70)
X_num = df[num_features].values
y = df[target].values
skb = SelectKBest(score_func=f_regression, k="all")
skb.fit(X_num, y)
f_scores = pd.DataFrame({"variable": num_features, "estadistico_F": skb.scores_, "p_valor": skb.pvalues_})
f_scores = f_scores.sort_values("estadistico_F", ascending=False)
print(f_scores.to_string(index=False))

print("\n" + "="*70)
print("PASO 5: Información mutua (mutual information) - variables numéricas")
print("="*70)
mi_scores = mutual_info_regression(X_num, y, random_state=42)
mi_df = pd.DataFrame({"variable": num_features, "informacion_mutua": mi_scores}).sort_values(
    "informacion_mutua", ascending=False)
print(mi_df.to_string(index=False))

print("\n" + "="*70)
print("PASO 6: ANOVA de un factor (one-way) - variables categóricas vs. utilidad")
print("="*70)
anova_results = []
for col in cat_features:
    grupos = [g[target].values for _, g in df.groupby(col)]
    grupos = [g for g in grupos if len(g) > 1]
    if len(grupos) > 1:
        f_stat, p_val = stats.f_oneway(*grupos)
    else:
        f_stat, p_val = np.nan, np.nan
    anova_results.append([col, df[col].nunique(), f_stat, p_val])
anova_df = pd.DataFrame(anova_results, columns=["variable", "n_categorias", "estadistico_F", "p_valor"])
anova_df = anova_df.sort_values("estadistico_F", ascending=False)
print(anova_df.to_string(index=False))

print("\n" + "="*70)
print("PASO 7: Consolidación del ranking y selección final de características")
print("="*70)
ranking = pd.concat([
    f_scores.assign(tipo="numérica", relevancia=f_scores["estadistico_F"])[["variable", "tipo", "relevancia", "p_valor"]],
    anova_df.assign(tipo="categórica", relevancia=anova_df["estadistico_F"])[["variable", "tipo", "relevancia", "p_valor"]],
], ignore_index=True)
ranking = ranking.sort_values("relevancia", ascending=False).reset_index(drop=True)
ranking["significativa (p<0.05)"] = ranking["p_valor"] < 0.05
print(ranking.to_string(index=False))

UMBRAL_P = 0.05
seleccionadas = ranking.loc[ranking["p_valor"] < UMBRAL_P, "variable"].tolist()
print(f"\nCaracterísticas seleccionadas (p < {UMBRAL_P}): {seleccionadas}")

cols_finales = seleccionadas + [target]
df_seleccion = df[cols_finales].copy()
df_seleccion.to_csv("/home/claude/work/repositorio/ventas_sucursal_features_seleccionadas.csv", index=False)
ranking.to_csv("/home/claude/work/repositorio/ranking_caracteristicas.csv", index=False)
print(f"\nDataset con características seleccionadas guardado: {df_seleccion.shape[0]} filas x {df_seleccion.shape[1]} columnas")
print("Archivos generados: ventas_sucursal_features_seleccionadas.csv, ranking_caracteristicas.csv")
