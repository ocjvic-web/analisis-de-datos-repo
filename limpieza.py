import pandas as pd
import numpy as np

pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)

print("="*70)
print("PASO 1: Carga del dataset crudo")
print("="*70)
df = pd.read_csv("/home/claude/work/repositorio/ventas_sucursal_raw.csv")
print(f"Dimensiones iniciales: {df.shape[0]} filas x {df.shape[1]} columnas")
print(df.head(5))
print("\nValores nulos por columna:")
print(df.isnull().sum())

print("\n" + "="*70)
print("PASO 2: Eliminación de filas totalmente vacías y duplicados exactos")
print("="*70)
before = len(df)
df = df.dropna(how="all")
df = df.drop_duplicates()
print(f"Filas antes: {before} -> Filas después: {len(df)}  (eliminadas: {before-len(df)})")

print("\n" + "="*70)
print("PASO 3: Estandarización de texto (sucursal, tipo_vehiculo, tipo_cliente, id_empleado)")
print("="*70)
for col in ["sucursal", "tipo_vehiculo", "tipo_cliente", "id_empleado"]:
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].str.replace(r"\s+", " ", regex=True)
    df.loc[df[col].isin(["nan", "None", ""]), col] = np.nan

df["sucursal"] = df["sucursal"].str.title()
df["tipo_vehiculo"] = df["tipo_vehiculo"].str.title()
df["tipo_cliente"] = df["tipo_cliente"].str.title()
df["id_empleado"] = df["id_empleado"].str.upper()

# Catálogo maestro de sucursales: corrige variantes sin acento / con doble espacio
catalogo_sucursales = {
    "Queretaro Centro": "Querétaro Centro",
    "Querétaro Centro": "Querétaro Centro",
    "Cdmx Norte": "CDMX Norte",
    "CDMX Norte": "CDMX Norte",
}
df["sucursal"] = df["sucursal"].replace(catalogo_sucursales)
print("Valores únicos en 'sucursal' tras estandarizar:", sorted(df["sucursal"].dropna().unique()))
print("Valores únicos en 'tipo_vehiculo' tras estandarizar:", sorted(df["tipo_vehiculo"].dropna().unique()))

print("\n" + "="*70)
print("PASO 4: Normalización de formato de fecha")
print("="*70)
def parse_fecha(x):
    for fmt in ("%d/%m/%Y", "%Y-%m-%d", "%m-%d-%Y"):
        try:
            return pd.to_datetime(x, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.NaT

df["fecha"] = df["fecha"].apply(parse_fecha)
print("Ejemplo de fechas normalizadas (formato ISO AAAA-MM-DD):")
print(df[["id_alquiler","fecha"]].head(5))
print("Fechas no interpretables (NaT):", df["fecha"].isna().sum())

print("\n" + "="*70)
print("PASO 5: Tratamiento de valores atípicos (outliers) y valores inválidos")
print("="*70)
print("dias_alquiler negativos o nulos:", ((df["dias_alquiler"] < 0) | (df["dias_alquiler"].isna())).sum())
df = df[(df["dias_alquiler"].isna()) | (df["dias_alquiler"] > 0)]

n_negativos = (df["monto_alquiler"] < 0).sum()
print(f"Registros con monto_alquiler negativo (error de captura): {n_negativos}")
df.loc[df["monto_alquiler"] < 0, "monto_alquiler"] = np.nan

q1, q3 = df["monto_alquiler"].quantile([0.25, 0.75])
iqr = q3 - q1
lim_inf, lim_sup = q1 - 1.5*iqr, q3 + 1.5*iqr
n_outliers = ((df["monto_alquiler"] < lim_inf) | (df["monto_alquiler"] > lim_sup)).sum()
print(f"Límites IQR para monto_alquiler: [{lim_inf:.2f}, {lim_sup:.2f}]  -> outliers detectados: {n_outliers}")
df.loc[df["monto_alquiler"] > lim_sup, "monto_alquiler"] = np.nan  # se tratan como error de captura

print("\n" + "="*70)
print("PASO 6: Imputación de valores nulos")
print("="*70)
mediana_sucursal = df.groupby("sucursal")["monto_alquiler"].transform("median")
df["monto_alquiler"] = df["monto_alquiler"].fillna(mediana_sucursal)
df["monto_alquiler"] = df["monto_alquiler"].fillna(df["monto_alquiler"].median())

df["monto_gasto"] = df["monto_gasto"].fillna(df["monto_alquiler"] * 0.22)
# corrige gastos inconsistentes (mayores al monto del alquiler o negativos)
mask_gasto_invalido = (df["monto_gasto"] > df["monto_alquiler"]) | (df["monto_gasto"] < 0)
print(f"Registros con monto_gasto inconsistente (> monto_alquiler o negativo): {mask_gasto_invalido.sum()}")
df.loc[mask_gasto_invalido, "monto_gasto"] = (df.loc[mask_gasto_invalido, "monto_alquiler"] * 0.22).round(2)
df["dias_alquiler"] = df["dias_alquiler"].fillna(df["dias_alquiler"].median())
df["sucursal"] = df["sucursal"].fillna("No especificada")
df["tipo_vehiculo"] = df["tipo_vehiculo"].fillna("No especificado")
df["tipo_cliente"] = df["tipo_cliente"].fillna("No especificado")
df["id_empleado"] = df["id_empleado"].fillna("Sin asignar")
print("Valores nulos restantes por columna:")
print(df.isnull().sum())

print("\n" + "="*70)
print("PASO 7: Creación de variable derivada 'utilidad' y validación final")
print("="*70)
df["utilidad"] = (df["monto_alquiler"] - df["monto_gasto"]).round(2)
df["dias_alquiler"] = df["dias_alquiler"].astype(int)
df["monto_alquiler"] = df["monto_alquiler"].round(2)
df["monto_gasto"] = df["monto_gasto"].round(2)
df = df.drop_duplicates(subset=["sucursal","tipo_vehiculo","tipo_cliente","fecha","monto_alquiler","id_empleado"])
df["id_alquiler"] = df["id_alquiler"].astype(int)
df = df.reset_index(drop=True)
print(f"Dimensiones finales del dataset limpio: {df.shape[0]} filas x {df.shape[1]} columnas")
print(df.head(5))

df.to_csv("/home/claude/work/repositorio/ventas_sucursal_clean.csv", index=False)
print("\nArchivo limpio guardado en: repositorio/ventas_sucursal_clean.csv")
