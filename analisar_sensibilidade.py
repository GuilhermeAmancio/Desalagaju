"""
Análise de sensibilidade dos critérios de cobertura das janelas de 3h.
Compara 70%, 80% e 90% de cobertura mínima por estação.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ / "src"))

import engenharia_atributos as ea


def calcular_cobertura(grupo, cobertura_minima, limite_ns):
    """Calcula quantas janelas são válidas com um dado critério de cobertura."""
    grupo = grupo.sort_values("datahora_utc").copy()
    tempos = pd.DatetimeIndex(grupo["datahora_utc"]).as_unit("ns")
    tempos_ns = tempos.asi8
    valores = grupo["valorMedida"].to_numpy(dtype=float)

    n = len(grupo)
    janela_valida = np.zeros(n, dtype=bool)
    n_medicoes = np.zeros(n, dtype=int)
    maior_intervalo = np.full(n, np.nan, dtype=float)

    janela_ns = ea.JANELA.value

    intervalos_serie_ns = np.diff(tempos_ns)
    intervalos_serie_ns = intervalos_serie_ns[intervalos_serie_ns > 0]
    if len(intervalos_serie_ns):
        intervalo_mediano_ns = int(np.median(intervalos_serie_ns))
    else:
        intervalo_mediano_ns = limite_ns
    medicoes_esperadas = int(np.ceil(janela_ns / intervalo_mediano_ns))
    medicoes_minimas = int(np.ceil(cobertura_minima * medicoes_esperadas))

    for i, tempo_ns in enumerate(tempos_ns):
        inicio_ns = tempo_ns - janela_ns
        inicio = np.searchsorted(tempos_ns, inicio_ns, side="right")
        n_medicoes[i] = i - inicio + 1

        if inicio > i:
            continue
        if inicio == 0:
            continue

        intervalos_ns = np.diff(tempos_ns[inicio - 1 : i + 1])
        if len(intervalos_ns) == 0:
            continue

        maior_intervalo[i] = float(intervalos_ns.max() / 60_000_000_000)

        cobertura_borda = (tempos_ns[inicio] - inicio_ns) <= limite_ns
        sem_lacunas_grandes = bool((intervalos_ns <= limite_ns).all())
        cobertura_minima_ok = n_medicoes[i] >= medicoes_minimas

        if cobertura_borda and sem_lacunas_grandes and cobertura_minima_ok:
            janela_valida[i] = True

    return janela_valida, n_medicoes, maior_intervalo, medicoes_esperadas


def main():
    dados, _ = ea.carregar_arquivos()

    limite_ns = pd.Timedelta(minutes=ea.INTERVALO_MAXIMO_MIN).value

    print("=" * 100)
    print("ANÁLISE DE SENSIBILIDADE — CRITÉRIOS DE COBERTURA DAS JANELAS DE 3H")
    print("=" * 100)
    print()

    for cod_estacao in sorted(dados["codEstacao"].unique()):
        grupo = dados[dados["codEstacao"] == cod_estacao].copy()
        print(f"\n{'='*100}")
        print(f"ESTAÇÃO: {cod_estacao}")
        print(f"{'='*100}")
        print(f"  Total de registros: {len(grupo):,}")
        print(f"  Período: {grupo['datahora_utc'].min()} a {grupo['datahora_utc'].max()}")

        for cobertura in [0.70, 0.80, 0.90]:
            janela_valida, n_medicoes, maior_intervalo, medicoes_esperadas = (
                calcular_cobertura(grupo, cobertura, limite_ns)
            )
            n_validas = int(janela_valida.sum())
            n_invalidas = int((~janela_valida).sum())
            pct_valido = n_validas / len(grupo) * 100

            print(f"\n  Critério de cobertura: {cobertura:.0%}")
            print(f"    Medições esperadas (mediana): {medicoes_esperadas}")
            print(f"    Medições mínimas requeridas: {int(np.ceil(cobertura * medicoes_esperadas))}")
            print(f"    Janelas válidas: {n_validas:,} ({pct_valido:.2f}%)")
            print(f"    Janelas inválidas: {n_invalidas:,} ({100-pct_valido:.2f}%)")

        # Análise dos motivos de rejeição com critério 80%
        janela_valida_80, n_medicoes_80, maior_intervalo_80, medicoes_esperadas_80 = (
            calcular_cobertura(grupo, 0.80, limite_ns)
        )

        invalidas = ~janela_valida_80
        motivos = {
            "Sem medições na janela (inicio > i)": 0,
            "Borda inicial = 0 (primeiro registro da estação)": 0,
            "Borda inicial distante (> 60 min)": 0,
            "Lacuna grande (> 60 min entre observações)": 0,
            "Cobertura mínima < 80%": 0,
        }

        tempos_ns = pd.DatetimeIndex(grupo["datahora_utc"]).as_unit("ns").asi8
        janela_ns = ea.JANELA.value

        medicoes_minimas_80 = int(np.ceil(0.80 * medicoes_esperadas_80))

        for i in range(len(grupo)):
            if not invalidas[i]:
                continue
            tempo_ns = tempos_ns[i]
            inicio_ns = tempo_ns - janela_ns
            inicio = np.searchsorted(tempos_ns, inicio_ns, side="right")

            if inicio > i:
                motivos["Sem medições na janela (inicio > i)"] += 1
                continue
            if inicio == 0:
                motivos["Borda inicial = 0 (primeiro registro da estação)"] += 1
                continue

            intervalos_ns = np.diff(tempos_ns[inicio - 1 : i + 1])
            if len(intervalos_ns) == 0:
                continue

            borda_distante = (tempos_ns[inicio] - inicio_ns) > limite_ns
            lacuna_grande = not bool((intervalos_ns <= limite_ns).all())
            cobertura_insuficiente = n_medicoes_80[i] < medicoes_minimas_80

            if borda_distante:
                motivos["Borda inicial distante (> 60 min)"] += 1
            elif lacuna_grande:
                motivos["Lacuna grande (> 60 min entre observações)"] += 1
            elif cobertura_insuficiente:
                motivos["Cobertura mínima < 80%"] += 1
            else:
                # Se nenhuma das condições acima for verdadeira, a janela ainda é inválida
                # por alguma combinação - contamos como "outros"
                motivos["Cobertura mínima < 80%"] += 1

        print(f"\n  Motivos de rejeição (critério 80%):")
        for motivo, count in sorted(motivos.items(), key=lambda x: -x[1]):
            if count > 0:
                print(f"    - {motivo}: {count:,}")


if __name__ == "__main__":
    main()