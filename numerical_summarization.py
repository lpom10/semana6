import math
from collections import defaultdict


def mapper(particion):
    """Emite (clave, (1, valor, valor^2)) por cada registro."""
    for clave, valor in particion:
        x = float(valor)
        yield (clave, (1, x, x ** 2))


def combiner(pares_intermedios):
    """Agrega localmente vectores de estado (n, S1, S2) preservando asociatividad."""
    acumulador = defaultdict(lambda: [0, 0.0, 0.0])
    for clave, (n, s1, s2) in pares_intermedios:
        acumulador[clave][0] += n
        acumulador[clave][1] += s1
        acumulador[clave][2] += s2
    return [(k, tuple(v)) for k, v in acumulador.items()]


def reducer(clave, estados_parciales):
    """Consolida estadísticos globales y deriva media y desviación típica."""
    n_total = sum(s[0] for s in estados_parciales)
    s1_total = sum(s[1] for s in estados_parciales)
    s2_total = sum(s[2] for s in estados_parciales)
    if n_total == 0:
        raise ValueError(f"No hay registros para la clave '{clave}'")
    media = s1_total / n_total
    varianza = max(0.0, (s2_total / n_total) - (media ** 2))
    return clave, {
        "n": n_total,
        "media": media,
        "desv_tipica": math.sqrt(varianza),
    }


def ejecutar_resumen_numerico(particiones):
    """Simula Map + Combiner por partición y Reduce global por clave."""
    shuffle_buffer = defaultdict(list)
    for part in particiones:
        for k, estado in combiner(mapper(part)):
            shuffle_buffer[k].append(estado)

    return dict(reducer(k, v) for k, v in shuffle_buffer.items())


def calcular_verdad_terreno(particiones):
    """Calcula media y desviación típica poblacional de forma centralizada."""
    datos_planos = defaultdict(list)
    for part in particiones:
        for k, val in part:
            datos_planos[k].append(float(val))

    verdad = {}
    for k, vals in datos_planos.items():
        mu_real = sum(vals) / len(vals)
        sigma_real = math.sqrt(sum((x - mu_real) ** 2 for x in vals) / len(vals))
        verdad[k] = {
            "n": len(vals),
            "media": mu_real,
            "desv_tipica": sigma_real,
        }
    return verdad


if __name__ == "__main__":
    # Particiones de tamaños desiguales para estresar la asociatividad del Combiner
    particiones = [
        [("sensor_A", 10.0), ("sensor_B", 100.0)],
        [("sensor_A", 20.0), ("sensor_A", 30.0), ("sensor_A", 40.0)],
        [("sensor_B", 110.0), ("sensor_B", 120.0), ("sensor_A", 50.0)],
    ]

    resultados_mr = ejecutar_resumen_numerico(particiones)
    verdad_terreno = calcular_verdad_terreno(particiones)

    for k, esperado in verdad_terreno.items():
        assert resultados_mr[k]["n"] == esperado["n"], f"Fallo conteo en {k}"
        assert math.isclose(
            resultados_mr[k]["media"], esperado["media"], rel_tol=1e-9
        ), f"Fallo media en {k}"
        assert math.isclose(
            resultados_mr[k]["desv_tipica"], esperado["desv_tipica"], rel_tol=1e-9
        ), f"Fallo desviación típica en {k}"

    print("Todas las aserciones de resumen numérico pasaron correctamente.")
    for clave, metricas in resultados_mr.items():
        print(f"{clave}: {metricas}")