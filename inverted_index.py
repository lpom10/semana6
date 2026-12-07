import re
from collections import Counter, defaultdict

STOPWORDS = {"el", "la", "de", "en", "y", "a", "los", "las", "un", "una"}


def tokenizar(texto: str) -> list[str]:
    """Normaliza a minúsculas, extrae tokens alfanuméricos y filtra stopwords."""
    tokens = re.findall(r"[a-z0-9]+", texto.lower())
    return [t for t in tokens if t not in STOPWORDS]


def mapper_indice(doc_id: str, texto: str):
    """Emite pares (termino, (doc_id, tf)) mediante In-Mapper Combining."""
    frecuencias = Counter(tokenizar(texto))
    for termino, tf in frecuencias.items():
        yield (termino, (doc_id, tf))


def reducer_indice(termino: str, postings) -> tuple[str, dict]:
    """Ordena postings por doc_id y calcula la frecuencia documental (df)."""
    postings_ordenados = sorted(postings, key=lambda item: item[0])
    return termino, {
        "df": len(postings_ordenados),
        "postings": postings_ordenados,
    }


def ejecutar_indice_invertido(corpus: dict[str, str]) -> dict[str, dict]:
    """Simula las fases Map, Shuffle/Sort y Reduce sobre un corpus textual."""
    shuffle_idx = defaultdict(list)

    # Fase Map + In-Mapper Combining
    for d_id, contenido in corpus.items():
        for termino, posting in mapper_indice(d_id, contenido):
            shuffle_idx[termino].append(posting)

    # Fase Reduce
    return dict(reducer_indice(t, p) for t, p in shuffle_idx.items())


if __name__ == "__main__":
    corpus = {
        "doc_01": "MapReduce procesa grandes volumenes de datos en paralelo.",
        "doc_02": "Apache Spark acelera el procesamiento de datos en memoria.",
        "doc_03": "El indice invertido organiza datos y terminos para busqueda.",
    }

    indice_mr = ejecutar_indice_invertido(corpus)

    # Aserciones de integridad contra la verdad terreno del corpus
    assert indice_mr["datos"]["df"] == 3
    assert indice_mr["datos"]["postings"] == [
        ("doc_01", 1),
        ("doc_02", 1),
        ("doc_03", 1),
    ]
    assert indice_mr["spark"] == {"df": 1, "postings": [("doc_02", 1)]}
    assert "el" not in indice_mr and "de" not in indice_mr

    print("Todas las aserciones pasaron correctamente.")
    print("Total de términos indexados:", len(indice_mr))