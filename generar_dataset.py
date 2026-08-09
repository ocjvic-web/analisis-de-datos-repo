import pandas as pd
import numpy as np
import random

random.seed(42)
np.random.seed(42)

sucursales = ["Querétaro Centro", "queretaro centro", "CDMX Norte", "CDMX  Norte", "Guadalajara", "Monterrey", "Puebla", None]
sucursales_ok = ["Querétaro Centro", "CDMX Norte", "Guadalajara", "Monterrey", "Puebla"]
tipos_vehiculo = ["Coche", "Moto", "Camioneta", "Remolque", "coche", "MOTO", None]
tipos_vehiculo_ok = ["Coche", "Moto", "Camioneta", "Remolque"]
tipos_cliente = ["Individual", "Empresarial", "individual", None]

n = 320
rows = []
for i in range(n):
    id_alquiler = 1000 + i
    sucursal = random.choice(sucursales)
    tipo_veh = random.choice(tipos_vehiculo)
    tipo_cli = random.choice(tipos_cliente)
    dias = random.choice([1,2,3,4,5,7,10,-1, None])
    monto = round(np.random.normal(1800, 700), 2)
    if random.random() < 0.03:
        monto = round(np.random.uniform(50000, 90000), 2)  # outlier
    if random.random() < 0.05:
        monto = None
    gasto = round(monto * np.random.uniform(0.1, 0.4), 2) if monto else None
    fecha_fmt = random.choice(["%d/%m/%Y", "%Y-%m-%d", "%m-%d-%Y"])
    fecha = pd.Timestamp("2025-01-01") + pd.Timedelta(days=random.randint(0, 500))
    fecha_str = fecha.strftime(fecha_fmt)
    empleado = random.choice(["E001","E002","E003","E004","E005", "e001", None])
    rows.append([id_alquiler, sucursal, tipo_veh, tipo_cli, dias, monto, gasto, fecha_str, empleado])

df = pd.DataFrame(rows, columns=["id_alquiler","sucursal","tipo_vehiculo","tipo_cliente",
                                  "dias_alquiler","monto_alquiler","monto_gasto","fecha","id_empleado"])

# inject duplicates
dupes = df.sample(15, random_state=1)
df = pd.concat([df, dupes], ignore_index=True)

# inject a few fully null rows
df.loc[len(df)] = [None]*len(df.columns)
df.loc[len(df)] = [None]*len(df.columns)

df.to_csv("/home/claude/work/repositorio/ventas_sucursal_raw.csv", index=False)
print("Filas generadas:", len(df))
print(df.head(10))
