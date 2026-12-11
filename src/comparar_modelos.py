"""Compara os modelos já implementados nos módulos individuais do Desalagaju.

Este arquivo NÃO reimplementa os algoritmos. Reutiliza:
- regressao_logistica.treinar e sua grade/Pipeline;
- arvore_decisao.treinar e sua grade;
- svm.treinar_variante, montar_pipeline, grades e regra de padronização.

A separação é feita por dia UTC para impedir que medições do mesmo dia sejam
espalhadas entre treino e teste. As métricas finais são agregadas por dia.
Como os rótulos são diários e não há horário confiável do evento, isto não
valida previsão de alagamento em horizonte de três horas.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit, train_test_split

import regressao_logistica as logistica
import arvore_decisao as arvore
import svm as svm_model

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = ROOT / "data" / "processed" / "base_integrada.csv"
DEFAULT_OUTPUT = ROOT / "data" / "processed"
FEATURES = ["chuva_acumulada_3h_mm", "nivel_mare", "n_medicoes_3h"]
TARGET = "alagamento"
TIME_COLS = ("datahora_utc", "datahora", "datahora_local")


def parse_args():
    p = argparse.ArgumentParser(description="Compara os modelos existentes do Desalagaju.")
    p.add_argument("--entrada", type=Path, default=DEFAULT_INPUT)
    p.add_argument("--saida-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--atributos", nargs="+", default=FEATURES)
    p.add_argument("--coluna-dia", choices=TIME_COLS, default="datahora_utc")
    p.add_argument("--divisao", choices=("temporal", "estratificada_por_dia"), default="temporal")
    p.add_argument("--test-size", type=float, default=0.20)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--metrica", choices=("f1", "recall"), default="f1")
    p.add_argument("--grade-svm", choices=("rapida", "completa"), default="completa")
    p.add_argument("--padronizacao-svm", choices=("auto", "sim", "nao"), default="auto")
    p.add_argument("--semente", type=int, default=67)
    p.add_argument("--aceitar-negativos-nao-verificados", action="store_true")
    return p.parse_args()


def carregar_base(path: Path, atributos: list[str], coluna_dia: str) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Base integrada não encontrada: {path}")
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")
    df.columns = df.columns.str.strip()
    necessarias = [TARGET, *atributos, coluna_dia]
    faltantes = [c for c in necessarias if c not in df.columns]
    if faltantes:
        raise ValueError(f"Colunas ausentes na base: {faltantes}")

    if "janela_3h_valida" in df.columns:
        validas = df["janela_3h_valida"].astype(str).str.strip().str.lower().isin(
            {"true", "1", "1.0", "sim"}
        )
        df = df.loc[validas].copy()

    df[coluna_dia] = pd.to_datetime(df[coluna_dia], errors="coerce", utc=True)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    for col in atributos:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=[TARGET, coluna_dia, *atributos]).copy()
    invalidos = set(df[TARGET].unique()) - {0, 1}
    if invalidos:
        raise ValueError(f"O alvo precisa ser binário (0/1). Valores encontrados: {invalidos}")
    df[TARGET] = df[TARGET].astype(int)
    df["__dia"] = df[coluna_dia].dt.tz_convert("America/Maceio").dt.floor("D")

    # Um dia deve possuir um único rótulo. Não escolhemos silenciosamente entre
    # rótulos divergentes: isso precisa ser corrigido na integração da base.
    rotulos_por_dia = df.groupby("__dia")[TARGET].nunique()
    dias_mistos = rotulos_por_dia[rotulos_por_dia > 1]
    if not dias_mistos.empty:
        raise ValueError(
            f"Há {len(dias_mistos)} dias com rótulos 0 e 1. Corrija a integração "
            "dos rótulos antes da comparação."
        )
    return df.sort_values(coluna_dia, kind="stable").reset_index(drop=True)


def dividir_por_dia(df: pd.DataFrame, modo: str, test_size: float, seed: int):
    dias = df[["__dia", TARGET]].drop_duplicates("__dia").sort_values("__dia")
    if not 0 < test_size < 1:
        raise ValueError("--test-size deve estar entre 0 e 1.")
    if modo == "temporal":
        n_teste = max(1, int(np.ceil(len(dias) * test_size)))
        dias_teste = set(dias["__dia"].tail(n_teste))
    else:
        treino_dias, teste_dias = train_test_split(
            dias["__dia"], test_size=test_size, random_state=seed,
            stratify=dias[TARGET],
        )
        dias_teste = set(teste_dias)
    treino = df.loc[~df["__dia"].isin(dias_teste)].copy()
    teste = df.loc[df["__dia"].isin(dias_teste)].copy()
    if treino.empty or teste.empty:
        raise ValueError("A divisão produziu treino ou teste vazio.")
    if treino[TARGET].nunique() < 2 or teste[TARGET].nunique() < 2:
        resumo = (
            f"Treino: {treino['__dia'].nunique()} dias, {int(treino[TARGET].sum())} positivos; "
            f"teste: {teste['__dia'].nunique()} dias, {int(teste[TARGET].sum())} positivos."
        )
        raise ValueError(
            "Não é possível comparar: treino e teste precisam conter as duas classes. "
            + resumo
            + (" A divisão temporal não contém positivos no teste; não será trocada automaticamente." if modo == "temporal" else "")
        )
    return treino, teste


class CVPorDia:
    """Gera folds mantendo todas as medições de cada dia no mesmo fold."""
    def __init__(self, dias: pd.Series, n_splits: int):
        self.dias = pd.Series(dias).reset_index(drop=True)
        self.n_splits = n_splits

    def split(self, X, y=None, groups=None):
        dias_unicos = pd.Index(self.dias.drop_duplicates()).sort_values()
        if len(dias_unicos) <= self.n_splits:
            raise ValueError("Número de dias insuficiente para os folds solicitados.")
        splitter = TimeSeriesSplit(n_splits=self.n_splits)
        for idx_treino_dias, idx_val_dias in splitter.split(dias_unicos):
            dtreino = set(dias_unicos[idx_treino_dias])
            dval = set(dias_unicos[idx_val_dias])
            treino_idx = np.flatnonzero(self.dias.isin(dtreino).to_numpy())
            val_idx = np.flatnonzero(self.dias.isin(dval).to_numpy())
            if y is not None and len(np.unique(np.asarray(y)[treino_idx])) < 2:
                continue
            yield treino_idx, val_idx

    def get_n_splits(self, X=None, y=None, groups=None):
        return len(list(self.split(X, y)))


def scores_e_classes(modelo, X):
    classes = list(modelo.classes_) if hasattr(modelo, "classes_") else None
    pred = modelo.predict(X)
    if hasattr(modelo, "predict_proba"):
        scores = modelo.predict_proba(X)[:, classes.index(1)]
    else:
        scores = modelo.decision_function(X)
        if np.ndim(scores) == 2:
            scores = scores[:, classes.index(1)]
    return np.asarray(pred, dtype=int), np.asarray(scores, dtype=float)


def agregar_por_dia(teste, pred, scores):
    aux = teste[["__dia", TARGET]].copy()
    aux["pred_linha"] = pred
    aux["score_linha"] = scores
    diario = aux.groupby("__dia", as_index=False).agg(
        y_real=(TARGET, "first"),
        y_previsto=("pred_linha", "max"),
        score=("score_linha", "max"),
    )
    return diario


def metricas_diarias(diario):
    y, pred, score = diario["y_real"], diario["y_previsto"], diario["score"]
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = [int(v) for v in cm.ravel()]
    return {
        "n_dias": int(len(diario)),
        "acuracia": float(accuracy_score(y, pred)),
        "acuracia_balanceada": float(balanced_accuracy_score(y, pred)),
        "precisao": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, score)),
        "matriz_confusao": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def main():
    args = parse_args()
    if not args.aceitar_negativos_nao_verificados:
        raise ValueError(
            "Os zeros podem significar ausência de notícia, não ausência comprovada de alagamento. "
            "Para executar um experimento exploratório, informe "
            "--aceitar-negativos-nao-verificados. Isso não valida os rótulos."
        )
    df = carregar_base(args.entrada, args.atributos, args.coluna_dia)
    print(f"Base: {len(df)} medições | {df['__dia'].nunique()} dias | "
          f"{int(df.groupby('__dia')[TARGET].first().sum())} dias positivos")
    treino, teste = dividir_por_dia(df, args.divisao, args.test_size, args.semente)
    print(f"Treino: {treino['__dia'].nunique()} dias; teste: {teste['__dia'].nunique()} dias")

    cv = CVPorDia(treino["__dia"], args.cv_folds)
    ns = SimpleNamespace(
        metrica=args.metrica, cv_folds=args.cv_folds, semente=args.semente,
        grade=args.grade_svm, padronizacao=args.padronizacao_svm,
    )
    X_teste = teste[args.atributos]
    resultados, predicoes = [], []

    # As buscas e estimadores são fornecidos pelos próprios módulos dos modelos.
    buscas = {
        "Regressão Logística": lambda: logistica.treinar(treino, args.atributos, cv, ns),
        "Árvore de Decisão": lambda: arvore.treinar(treino, args.atributos, cv, ns),
    }
    for nome, executar in buscas.items():
        print(f"Treinando {nome} com a implementação original...")
        busca = executar()
        modelo = busca.best_estimator_
        pred, score = scores_e_classes(modelo, X_teste)
        diario = agregar_por_dia(teste, pred, score)
        resultados.append({"modelo": nome, **metricas_diarias(diario),
                           "melhores_parametros": busca.best_params_,
                           "score_cv": float(busca.best_score_)})
        diario["modelo"] = nome
        predicoes.append(diario)

    print("Treinando SVM com a implementação original...")
    variantes = {"auto": [True, False], "sim": [True], "nao": [False]}[args.padronizacao_svm]
    buscas_svm, tempos_svm = {}, {}
    for padronizar in variantes:
        nome_variante = "com_padronizacao" if padronizar else "sem_padronizacao"
        buscas_svm[padronizar], tempos_svm[padronizar] = svm_model.treinar_variante(
            treino, args.atributos, cv, ns, padronizar
        )
    usar_padronizacao, motivo = svm_model.escolher_variante(
        ns, buscas_svm.get(True), buscas_svm.get(False)
    )
    busca_svm = buscas_svm[usar_padronizacao]
    modelo_svm = busca_svm.best_estimator_
    pred_svm, score_svm = scores_e_classes(modelo_svm, X_teste)
    diario_svm = agregar_por_dia(teste, pred_svm, score_svm)
    resultados.append({"modelo": "SVM", **metricas_diarias(diario_svm),
                       "melhores_parametros": busca_svm.best_params_,
                       "score_cv": float(busca_svm.best_score_),
                       "padronizacao": "sim" if usar_padronizacao else "não",
                       "criterio_padronizacao": motivo})
    diario_svm["modelo"] = "SVM"
    predicoes.append(diario_svm)

    args.saida_dir.mkdir(parents=True, exist_ok=True)
    tabela = pd.DataFrame(resultados).sort_values("f1", ascending=False)
    tabela.to_csv(args.saida_dir / "comparacao_modelos.csv", index=False, encoding="utf-8-sig")
    pd.concat(predicoes, ignore_index=True).to_csv(
        args.saida_dir / "predicoes_diarias_comparacao.csv", index=False, encoding="utf-8-sig"
    )
    relatorio = {
        "divisao": args.divisao,
        "unidade_avaliacao": "dia",
        "coluna_dia": args.coluna_dia,
        "atributos": args.atributos,
        "n_dias_treino": int(treino["__dia"].nunique()),
        "n_dias_teste": int(teste["__dia"].nunique()),
        "dias_positivos_treino": int(treino.groupby("__dia")[TARGET].first().sum()),
        "dias_positivos_teste": int(teste.groupby("__dia")[TARGET].first().sum()),
        "cv_folds": args.cv_folds,
        "observacoes": [
            "Os algoritmos, grades e Pipelines são importados dos scripts individuais.",
            "As métricas são agregadas por dia: previsão positiva se alguma medição do dia for positiva.",
            "A seleção de hiperparâmetros mantém o scoring definido nos scripts individuais (por linha de medição).",
            "A comparação não valida previsão em três horas; não há horário confiável dos eventos.",
            "A ausência de notícia não comprova ausência de alagamento.",
            "O treinamento ainda opera sobre medições individuais; a agregação diária é aplicada à avaliação.",
        ],
        "resultados": resultados,
    }
    (args.saida_dir / "comparacao_modelos.json").write_text(
        json.dumps(relatorio, ensure_ascii=False, indent=2, default=str), encoding="utf-8"
    )
    print("\nComparação concluída (métricas por dia):")
    print(tabela[["modelo", "n_dias", "precisao", "recall", "f1", "pr_auc"]].to_string(index=False))
    print(f"\nArquivos salvos em: {args.saida_dir}")


if __name__ == "__main__":
    main()
