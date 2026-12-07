"""
Testes automatizados — SVM (Desalagaju)

Usam dados SINTÉTICOS (não dependem de data/processed/base_integrada.csv).

Executar na raiz do repositório:
    python -m unittest tests.test_svm -v
    # ou, se tiver pytest instalado:
    pytest tests/test_svm.py -v
"""

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

RAIZ_REAL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REAL / "src"))

import svm  # noqa: E402

ATRIBUTOS = ["chuva_acumulada_3h_mm", "nivel_mare", "n_medicoes_3h"]
# Dias (offset a partir do início) com alagamento, espalhados no período
DIAS_ALAGAMENTO = [5, 12, 20, 28, 35, 44, 52, 58]
SEMENTE_PADRAO = 73
SEMENTES_TESTE = [19, 73, 284]


def gerar_base(n_dias=64, passo_min=30, semente=19):
    """Base sintética: chuva alta nos dias de alagamento, rótulo por dia."""
    rng = np.random.default_rng(semente)
    inicio = pd.Timestamp("2025-01-01", tz="UTC")
    tempos = pd.date_range(
        inicio, periods=n_dias * 24 * 60 // passo_min, freq=f"{passo_min}min"
    )
    df = pd.DataFrame({"datahora_utc": tempos})
    df["codEstacao"] = rng.choice(["280030801A", "280030802A", "280030803A"], len(df))
    dia = (df["datahora_utc"] - inicio).dt.days
    df["alagamento"] = dia.isin(DIAS_ALAGAMENTO).astype(int)
    df["chuva_acumulada_3h_mm"] = rng.gamma(1.0, 1.0, len(df)) + 12 * df["alagamento"]
    df["nivel_mare"] = rng.normal(1.0, 0.3, len(df)) + 0.5 * df["alagamento"]
    df["n_medicoes_3h"] = rng.integers(10, 19, len(df))
    df["janela_3h_valida"] = True
    return df


def args_padrao(**kw):
    base = dict(
        entrada=None,
        divisao="temporal",
        test_size=0.2,
        metrica="f1",
        cv_folds=3,
        atributos=ATRIBUTOS,
        semente=SEMENTE_PADRAO,
        padronizacao="sim",
        grade="rapida",
    )
    base.update(kw)
    return Namespace(**base)


def tabela_metricas_por_semente(
    df,
    col_tempo,
    sementes,
    divisao="estratificada",
    padronizar=True,
    grade="rapida",
    cv_folds=2,
    test_size=0.2,
    metrica="f1",
    atributos=ATRIBUTOS,
):
    """
    Executa treino/avaliação para cada semente e devolve uma tabela (DataFrame)
    com as métricas de avaliação por semente.
    """
    linhas = []
    for semente in sementes:
        a = args_padrao(
            divisao=divisao,
            test_size=test_size,
            metrica=metrica,
            cv_folds=cv_folds,
            atributos=atributos,
            semente=semente,
            padronizacao="sim" if padronizar else "nao",
            grade=grade,
        )
        treino, teste, cv = svm.dividir(df, atributos, col_tempo, a)
        busca, _ = svm.treinar_variante(treino, atributos, cv, a, padronizar)
        modelo = busca.best_estimator_
        y_teste = teste[svm.ALVO].to_numpy()
        y_prev = modelo.predict(teste[atributos])
        m = svm.calcular_metricas(y_teste, y_prev)
        cm = m["matriz_confusao"]

        idx = busca.best_index_
        cv_res = busca.cv_results_
        linhas.append(
            {
                "semente": semente,
                "divisao": divisao,
                "acuracia": m["acuracia"],
                "precisao": m["precisao"],
                "recall": m["recall"],
                "f1_score": m["f1_score"],
                "tn": cm["tn"],
                "fp": cm["fp"],
                "fn": cm["fn"],
                "tp": cm["tp"],
                "cv_score": float(busca.best_score_),
                "cv_f1_medio": float(cv_res["mean_test_f1"][idx]),
                "cv_recall_medio": float(cv_res["mean_test_recall"][idx]),
                "cv_precisao_media": float(cv_res["mean_test_precision"][idx]),
                "hiperparametros": json.dumps(busca.best_params_, sort_keys=True),
            }
        )
    return pd.DataFrame(linhas)


class _BaseTeste(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def salvar(self, df, nome="base.csv", **kw):
        caminho = self.dir / nome
        df.to_csv(caminho, index=False, **kw)
        return caminho


# --------------------------------------------------------------------------
# carregar_base
# --------------------------------------------------------------------------
class TestCarregarBase(_BaseTeste):
    def test_arquivo_inexistente(self):
        with self.assertRaises(FileNotFoundError):
            svm.carregar_base(self.dir / "nao_existe.csv", ATRIBUTOS, True)

    def test_sem_coluna_alvo(self):
        c = self.salvar(gerar_base().drop(columns=["alagamento"]))
        with self.assertRaisesRegex(ValueError, "alvo"):
            svm.carregar_base(c, ATRIBUTOS, True)

    def test_atributo_ausente(self):
        c = self.salvar(gerar_base().drop(columns=["nivel_mare"]))
        with self.assertRaisesRegex(ValueError, "nivel_mare"):
            svm.carregar_base(c, ATRIBUTOS, True)

    def test_filtra_janelas_invalidas(self):
        df = gerar_base()
        df.loc[df.index[:100], "janela_3h_valida"] = False
        c = self.salvar(df)
        saida, _ = svm.carregar_base(c, ATRIBUTOS, True)
        self.assertEqual(len(saida), len(df) - 100)

    def test_janela_valida_aceita_formatos_de_texto(self):
        df = gerar_base().head(6).copy()
        df["janela_3h_valida"] = ["True", "1", "1.0", "False", "0", "false"]
        df["alagamento"] = [0, 1, 0, 1, 0, 1]
        c = self.salvar(df)
        saida, _ = svm.carregar_base(c, ATRIBUTOS, False)
        self.assertEqual(len(saida), 3)

    def test_remove_nan_sem_converter_em_zero(self):
        df = gerar_base()
        df.loc[df.index[:10], "alagamento"] = np.nan
        df.loc[df.index[10:15], "nivel_mare"] = np.nan
        c = self.salvar(df)
        saida, _ = svm.carregar_base(c, ATRIBUTOS, True)
        self.assertEqual(len(saida), len(df) - 15)
        self.assertFalse(saida[[svm.ALVO, *ATRIBUTOS]].isna().any().any())

    def test_alvo_nao_binario(self):
        df = gerar_base()
        df.loc[df.index[0], "alagamento"] = 2
        c = self.salvar(df)
        with self.assertRaisesRegex(ValueError, "binario"):
            svm.carregar_base(c, ATRIBUTOS, True)

    def test_uma_unica_classe(self):
        df = gerar_base()
        df["alagamento"] = 0
        c = self.salvar(df)
        with self.assertRaisesRegex(ValueError, "duas classes"):
            svm.carregar_base(c, ATRIBUTOS, True)

    def test_divisao_temporal_exige_coluna_de_tempo(self):
        df = gerar_base().drop(columns=["datahora_utc"])
        c = self.salvar(df)
        with self.assertRaisesRegex(ValueError, "temporal"):
            svm.carregar_base(c, ATRIBUTOS, True)
        saida, col = svm.carregar_base(c, ATRIBUTOS, False)
        self.assertIsNone(col)
        self.assertGreater(len(saida), 0)

    def test_ordena_por_tempo(self):
        df = gerar_base().sample(frac=1.0, random_state=19)
        c = self.salvar(df)
        saida, col = svm.carregar_base(c, ATRIBUTOS, True)
        self.assertTrue(saida[col].is_monotonic_increasing)

    def test_separador_ponto_e_virgula_e_bom_utf8(self):
        c = self.salvar(gerar_base(), sep=";", encoding="utf-8-sig")
        saida, _ = svm.carregar_base(c, ATRIBUTOS, True)
        self.assertEqual(len(saida), len(gerar_base()))


# --------------------------------------------------------------------------
# dividir
# --------------------------------------------------------------------------
class TestDividir(_BaseTeste):
    def setUp(self):
        super().setUp()
        c = self.salvar(gerar_base())
        self.df, self.col = svm.carregar_base(c, ATRIBUTOS, True)

    def test_temporal_sem_sobreposicao_e_teste_mais_recente(self):
        treino, teste, cv = svm.dividir(self.df, ATRIBUTOS, self.col, args_padrao())
        self.assertLess(treino[self.col].max(), teste[self.col].min())
        self.assertEqual(len(treino) + len(teste), len(self.df))
        self.assertIsInstance(cv, TimeSeriesSplit)
        self.assertAlmostEqual(len(teste) / len(self.df), 0.2, delta=0.03)

    def test_estratificada_preserva_proporcao(self):
        a = args_padrao(divisao="estratificada")
        treino, teste, cv = svm.dividir(self.df, ATRIBUTOS, self.col, a)
        self.assertIsInstance(cv, StratifiedKFold)
        p_total = self.df[svm.ALVO].mean()
        self.assertAlmostEqual(treino[svm.ALVO].mean(), p_total, delta=0.01)
        self.assertAlmostEqual(teste[svm.ALVO].mean(), p_total, delta=0.01)
        self.assertEqual(set(treino.index) & set(teste.index), set())

    def test_test_size_invalido(self):
        for ts in (0, 1, -0.1, 1.5):
            with self.assertRaises(ValueError):
                svm.dividir(self.df, ATRIBUTOS, self.col, args_padrao(test_size=ts))

    def test_cv_folds_invalido(self):
        with self.assertRaises(ValueError):
            svm.dividir(self.df, ATRIBUTOS, self.col, args_padrao(cv_folds=1))

    def test_teste_com_uma_classe_gera_erro(self):
        df = self.df.copy()
        df.loc[df.index[-int(len(df) * 0.3) :], svm.ALVO] = 0
        with self.assertRaisesRegex(ValueError, "uma classe"):
            svm.dividir(df, ATRIBUTOS, self.col, args_padrao())

    def test_poucos_positivos_no_treino(self):
        df = self.df.copy()
        positivos = df.index[df[svm.ALVO] == 1]
        corte = df[self.col].iloc[int(len(df) * 0.8)]
        no_treino = [i for i in positivos if df.loc[i, self.col] < corte]
        df.loc[no_treino[2:], svm.ALVO] = 0
        with self.assertRaisesRegex(ValueError, "positivos"):
            svm.dividir(df, ATRIBUTOS, self.col, args_padrao(cv_folds=5))


# --------------------------------------------------------------------------
# calcular_metricas e pipeline/padronizacao
# --------------------------------------------------------------------------
class TestMetricasEPipeline(unittest.TestCase):
    def test_valores_conhecidos(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        p = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])  # TP=3 FN=1 FP=1 TN=5
        m = svm.calcular_metricas(y, p)
        cm = m["matriz_confusao"]
        self.assertEqual((cm["tn"], cm["fp"], cm["fn"], cm["tp"]), (5, 1, 1, 3))
        self.assertEqual(cm["matriz"], [[5, 1], [1, 3]])
        self.assertAlmostEqual(m["acuracia"], 0.8)
        self.assertAlmostEqual(m["precisao"], 0.75)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["f1_score"], 0.75)

    def test_sem_previsoes_positivas_nao_quebra(self):
        m = svm.calcular_metricas(np.array([1, 0, 0, 1]), np.zeros(4, dtype=int))
        self.assertEqual(m["precisao"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["f1_score"], 0.0)

    def test_matriz_2x2_mesmo_se_so_uma_classe_prevista(self):
        m = svm.calcular_metricas(np.array([0, 0, 0]), np.array([0, 0, 0]))
        self.assertEqual(np.array(m["matriz_confusao"]["matriz"]).shape, (2, 2))

    def test_pipeline_passos_com_e_sem_scaler(self):
        p_com = svm.montar_pipeline(True, SEMENTE_PADRAO)
        p_sem = svm.montar_pipeline(False, SEMENTE_PADRAO)
        self.assertEqual([n for n, _ in p_com.steps], ["padronizacao", "svm"])
        self.assertIsInstance(p_com.named_steps["padronizacao"], StandardScaler)
        self.assertEqual(p_sem.named_steps["padronizacao"], "passthrough")

    def test_escolher_variante_respeita_margem_e_flags(self):
        class _BuscaFake:
            def __init__(self, score):
                self.best_score_ = score

        usa, _ = svm.escolher_variante(
            args_padrao(padronizacao="auto"),
            _BuscaFake(0.70),
            _BuscaFake(0.70 + svm.MARGEM_PADRONIZACAO / 2),
        )
        self.assertTrue(usa)

        usa_sem, _ = svm.escolher_variante(
            args_padrao(padronizacao="auto"),
            _BuscaFake(0.70),
            _BuscaFake(0.72 + svm.MARGEM_PADRONIZACAO),
        )
        self.assertFalse(usa_sem)

        self.assertTrue(
            svm.escolher_variante(args_padrao(padronizacao="sim"), None, None)[0]
        )
        self.assertFalse(
            svm.escolher_variante(args_padrao(padronizacao="nao"), None, None)[0]
        )


# --------------------------------------------------------------------------
# treinar_variante e variação de sementes (tabela de métricas)
# --------------------------------------------------------------------------
class TestTreinarESementes(_BaseTeste):
    def setUp(self):
        super().setUp()
        c = self.salvar(gerar_base())
        self.df, self.col = svm.carregar_base(c, ATRIBUTOS, True)

    def test_scaler_ajustado_somente_no_treino(self):
        a = args_padrao(divisao="temporal", cv_folds=2)
        treino, teste, cv = svm.dividir(self.df, ATRIBUTOS, self.col, a)
        busca, tempo = svm.treinar_variante(treino, ATRIBUTOS, cv, a, True)
        self.assertGreaterEqual(tempo, 0.0)
        esc = busca.best_estimator_.named_steps["padronizacao"]
        np.testing.assert_allclose(
            esc.mean_, treino[ATRIBUTOS].mean().to_numpy(), rtol=1e-6
        )
        self.assertFalse(
            np.allclose(esc.mean_, teste[ATRIBUTOS].mean().to_numpy(), rtol=1e-6)
        )

    def test_tabela_metricas_por_semente_estratificada(self):
        tabela = tabela_metricas_por_semente(
            self.df, self.col, SEMENTES_TESTE, divisao="estratificada", cv_folds=2
        )
        self.assertEqual(list(tabela["semente"]), SEMENTES_TESTE)
        self.assertEqual(len(tabela), len(SEMENTES_TESTE))
        for col in (
            "acuracia",
            "precisao",
            "recall",
            "f1_score",
            "tn",
            "fp",
            "fn",
            "tp",
            "cv_f1_medio",
            "cv_recall_medio",
            "cv_precisao_media",
        ):
            self.assertIn(col, tabela.columns)
            self.assertFalse(tabela[col].isna().any())
            if col in ("acuracia", "precisao", "recall", "f1_score"):
                self.assertTrue(tabela[col].between(0.0, 1.0).all())
        self.assertEqual(
            (tabela["tn"] + tabela["fp"] + tabela["fn"] + tabela["tp"]).nunique(),
            1,
        )

    def test_reprodutibilidade_mesma_semente_e_determinismo_temporal(self):
        t_est_1 = tabela_metricas_por_semente(
            self.df, self.col, [73, 73], divisao="estratificada", cv_folds=2
        )
        pd.testing.assert_series_equal(
            t_est_1.iloc[0], t_est_1.iloc[1], check_names=False
        )

        t_temp = tabela_metricas_por_semente(
            self.df, self.col, [19, 284], divisao="temporal", cv_folds=2
        )
        pd.testing.assert_series_equal(
            t_temp.iloc[0].drop("semente"),
            t_temp.iloc[1].drop("semente"),
            check_names=False,
        )


# --------------------------------------------------------------------------
# main (ponta a ponta)
# --------------------------------------------------------------------------
class TestMainPontaAPonta(_BaseTeste):
    def executar(self, *extra):
        entrada = self.salvar(gerar_base())
        processados = self.dir / "processed"
        argv = [
            "svm.py",
            "--entrada",
            str(entrada),
            "--cv-folds",
            "2",
            "--grade",
            "rapida",
            "--padronizacao",
            "sim",
            "--semente",
            str(SEMENTE_PADRAO),
            *extra,
        ]
        patches = [
            mock.patch.object(svm, "RAIZ", self.dir),
            mock.patch.object(svm, "PASTA_PROCESSADOS", processados),
            mock.patch.object(svm, "ARQUIVO_METRICAS", processados / "metricas.json"),
            mock.patch.object(svm, "ARQUIVO_PREDICOES", processados / "predicoes.csv"),
            mock.patch.object(sys, "argv", argv),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        svm.main()
        with open(processados / "metricas.json", encoding="utf-8") as f:
            metricas = json.load(f)
        pred = pd.read_csv(processados / "predicoes.csv", encoding="utf-8-sig")
        return metricas, pred

    def test_gera_arquivos_com_estrutura_correta(self):
        m, pred = self.executar()
        for chave in (
            "modelo",
            "protocolo",
            "atributos",
            "n_treino",
            "n_teste",
            "melhores_hiperparametros",
            "validacao_cruzada_melhor",
            "n_vetores_suporte",
            "importancia_permutacao_f1_teste",
            "avaliacao_padronizacao",
            "teste",
        ):
            self.assertIn(chave, m)
        self.assertEqual(len(pred), m["n_teste"])
        for col in (
            "y_teste",
            "y_previsto",
            "prob_alagamento",
            "score_decisao",
            "acerto",
            "codEstacao",
        ):
            self.assertIn(col, pred.columns)
        self.assertTrue(pred["prob_alagamento"].between(0, 1).all())