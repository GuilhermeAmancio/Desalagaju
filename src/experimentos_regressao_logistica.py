"""
Experimentos complementares — Regressão Logística (Desalagaju)

Reaproveita as funções de regressao_logistica.py e gera tabelas para o relatório:

  1. Baseline (DummyClassifier) vs regressão logística
  2. Divisão temporal vs estratificada (mostra o efeito do vazamento por dia)
  3. Ablação de atributos (quais variáveis realmente contribuem)
  4. Métrica de seleção do GridSearch: f1 vs recall
  5. Varredura de limiar de decisão (apenas análise de sensibilidade)
  6. Sensibilidade a C e class_weight (regularização)

Uso (raiz do repositório):
    python src/experimentos_regressao_logistica.py
    python src/experimentos_regressao_logistica.py --entrada outra_base.csv

Saída: data/processed/experimentos_regressao_logistica.json  e  .csv (resumo)
"""

import argparse
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import regressao_logistica as rl

ARQUIVO_JSON = rl.PASTA_PROCESSADOS / "experimentos_regressao_logistica.json"
ARQUIVO_CSV = rl.PASTA_PROCESSADOS / "experimentos_regressao_logistica.csv"


def args_base(a, **kw):
    d = dict(entrada=a.entrada, divisao="temporal", test_size=a.test_size,
             metrica="f1", cv_folds=a.cv_folds, atributos=list(rl.ATRIBUTOS_PADRAO),
             semente=a.semente)
    d.update(kw)
    return Namespace(**d)


def avaliar(modelo, teste, atributos):
    """Métricas de teste no limiar 0.5 + métricas independentes de limiar."""
    X, y = teste[atributos], teste[rl.ALVO].to_numpy()
    prev = modelo.predict(X)
    m = rl.calcular_metricas(y, prev)
    out = {k: m[k] for k in ("acuracia", "precisao", "recall", "f1_score")}
    out.update({k: m["matriz_confusao"][k] for k in ("tn", "fp", "fn", "tp")})
    if hasattr(modelo, "predict_proba") and len(set(y)) == 2:
        p = modelo.predict_proba(X)[:, list(modelo.classes_).index(1)]
        out["roc_auc"] = float(roc_auc_score(y, p))
        out["pr_auc"] = float(average_precision_score(y, p))  # mais informativo com 2,6% de positivos
    return {k: float(v) if isinstance(v, (float, np.floating)) else v for k, v in out.items()}


def rodar_config(a, nome, atributos=None, **kw):
    """Executa o protocolo completo (carregar → dividir → GridSearch → testar) para uma configuração."""
    atributos = atributos or list(rl.ATRIBUTOS_PADRAO)
    args = args_base(a, atributos=atributos, **kw)
    usar_tempo = args.divisao == "temporal"
    df, col = rl.carregar_base(a.entrada, atributos, usar_tempo)
    treino, teste, cv = rl.dividir(df, atributos, col, args)
    busca = rl.treinar(treino, atributos, cv, args)
    res = {"experimento": nome, "atributos": atributos, "divisao": args.divisao,
           "metrica_selecao": args.metrica, "n_treino": len(treino), "n_teste": len(teste),
           "positivos_teste": int(teste[rl.ALVO].sum()),
           "hiperparametros": busca.best_params_,
           "cv_melhor": float(busca.best_score_)}
    res.update(avaliar(busca.best_estimator_, teste, atributos))
    return res, busca, treino, teste


def baseline(a):
    atributos = list(rl.ATRIBUTOS_PADRAO)
    args = args_base(a)
    df, col = rl.carregar_base(a.entrada, atributos, True)
    treino, teste, _ = rl.dividir(df, atributos, col, args)
    saida = []
    for estrategia in ("most_frequent", "stratified"):
        d = DummyClassifier(strategy=estrategia, random_state=a.semente)
        d.fit(treino[atributos], treino[rl.ALVO])
        r = {"experimento": f"baseline_{estrategia}", "divisao": "temporal"}
        r.update(avaliar(d, teste, atributos))
        saida.append(r)
    return saida


def varredura_limiar(modelo, teste, atributos, limiares):
    X, y = teste[atributos], teste[rl.ALVO].to_numpy()
    p = modelo.predict_proba(X)[:, list(modelo.classes_).index(1)]
    linhas = []
    for t in limiares:
        prev = (p >= t).astype(int)
        linhas.append({
            "limiar": float(t),
            "precisao": float(precision_score(y, prev, zero_division=0)),
            "recall": float(recall_score(y, prev, zero_division=0)),
            "f1": float(f1_score(y, prev, zero_division=0)),
            "positivos_previstos": int(prev.sum()),
        })
    return linhas


def sensibilidade_regularizacao(a):
    """Ajusta no treino com cada (C, class_weight) FIXO e avalia no teste (sem GridSearch)."""
    atributos = list(rl.ATRIBUTOS_PADRAO)
    args = args_base(a)
    df, col = rl.carregar_base(a.entrada, atributos, True)
    treino, teste, _ = rl.dividir(df, atributos, col, args)
    linhas = []
    for cw in (None, "balanced"):
        for C in (0.001, 0.01, 0.1, 1.0, 10.0, 100.0):
            pipe = Pipeline([("padronizacao", StandardScaler()),
                             ("classificador", LogisticRegression(
                                 C=C, class_weight=cw, solver="lbfgs",
                                 max_iter=2000, random_state=a.semente))])
            pipe.fit(treino[atributos], treino[rl.ALVO])
            r = {"C": C, "class_weight": str(cw)}
            r.update(avaliar(pipe, teste, atributos))
            r["norma_coef"] = float(np.linalg.norm(pipe.named_steps["classificador"].coef_))
            linhas.append(r)
    return linhas


def main():
    p = argparse.ArgumentParser(description="Experimentos — Regressão Logística")
    p.add_argument("--entrada", type=Path, default=rl.ARQUIVO_ENTRADA)
    p.add_argument("--test-size", type=float, default=0.2)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--semente", type=int, default=rl.SEMENTE)
    a = p.parse_args()

    resultados = {}
    tabela = []

    print("[1/6] Baselines...")
    resultados["baselines"] = baseline(a)
    tabela += resultados["baselines"]

    print("[2/6] Temporal vs estratificada...")
    res_div = []
    for div in ("temporal", "estratificada"):
        try:
            r, *_ = rodar_config(a, f"divisao_{div}", divisao=div)
        except ValueError as e:
            r = {"experimento": f"divisao_{div}", "erro": str(e)}
        res_div.append(r)
    resultados["divisao"] = res_div
    tabela += res_div

    print("[3/6] Ablação de atributos...")
    subconjuntos = {
        "todos": ["chuva_acumulada_3h_mm", "nivel_mare", "n_medicoes_3h"],
        "sem_n_medicoes": ["chuva_acumulada_3h_mm", "nivel_mare"],
        "so_chuva": ["chuva_acumulada_3h_mm"],
        "so_mare": ["nivel_mare"],
    }
    res_abl = []
    for nome, attrs in subconjuntos.items():
        try:
            r, *_ = rodar_config(a, f"ablacao_{nome}", atributos=attrs)
        except ValueError as e:
            r = {"experimento": f"ablacao_{nome}", "erro": str(e)}
        res_abl.append(r)
    resultados["ablacao"] = res_abl
    tabela += res_abl

    print("[4/6] Métrica de seleção (f1 vs recall)...")
    res_met = []
    for met in ("f1", "recall"):
        r, *_ = rodar_config(a, f"selecao_{met}", metrica=met)
        res_met.append(r)
    resultados["metrica_selecao"] = res_met
    tabela += res_met

    print("[5/6] Varredura de limiar...")
    _, busca, _, teste = rodar_config(a, "limiar")
    resultados["limiar"] = varredura_limiar(
        busca.best_estimator_, teste, list(rl.ATRIBUTOS_PADRAO),
        limiares=[0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

    print("[6/6] Sensibilidade a C / class_weight...")
    resultados["regularizacao"] = sensibilidade_regularizacao(a)

    rl.PASTA_PROCESSADOS.mkdir(parents=True, exist_ok=True)
    with open(ARQUIVO_JSON, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    pd.DataFrame(tabela).drop(columns=["atributos", "hiperparametros"], errors="ignore") \
        .to_csv(ARQUIVO_CSV, index=False, encoding="utf-8-sig")

    cols = ["experimento", "precisao", "recall", "f1_score", "pr_auc"]
    resumo = pd.DataFrame(tabela)
    print("\n" + "=" * 70)
    print(resumo[[c for c in cols if c in resumo.columns]].round(3).to_string(index=False))
    print("\nLimiar | precisao | recall | f1")
    for l in resultados["limiar"]:
        print(f" {l['limiar']:.2f}  |  {l['precisao']:.3f}   | {l['recall']:.3f}  | {l['f1']:.3f}")
    print("\nArquivos criados:")
    for arq in (ARQUIVO_JSON, ARQUIVO_CSV):
        print(" -", arq.relative_to(rl.RAIZ))


if __name__ == "__main__":
    main()
