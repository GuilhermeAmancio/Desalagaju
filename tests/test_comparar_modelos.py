"""Testes automatizados do comparador de modelos do Desalagaju.

Os testes usam dados sintéticos e não executam GridSearchCV nem treinamentos
reais. Eles verificam as funções de preparação, divisão, validação cruzada,
agregação diária e cálculo de métricas.

Executar na raiz do repositório:
    python -m unittest tests.test_comparar_modelos -v
    # ou:
    pytest tests/test_comparar_modelos.py -v
"""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_PROJETO / "src"))

import comparar_modelos as comparador  # noqa: E402


ATRIBUTOS = ["chuva_acumulada_3h_mm", "nivel_mare", "n_medicoes_3h"]


def gerar_base_sintetica(n_dias: int = 30, registros_por_dia: int = 2) -> pd.DataFrame:
    """Cria uma base pequena com rótulo consistente para cada dia."""
    inicio = pd.Timestamp("2025-01-01", tz="UTC")
    linhas = []
    for deslocamento in range(n_dias):
        dia = inicio + pd.Timedelta(days=deslocamento)
        # Alternância garante as duas classes tanto no histórico quanto no fim.
        alvo = deslocamento % 2
        for hora in range(registros_por_dia):
            linhas.append(
                {
                    "datahora_utc": dia + pd.Timedelta(hours=hora),
                    "alagamento": alvo,
                    "chuva_acumulada_3h_mm": float(2 + 10 * alvo + hora),
                    "nivel_mare": float(1.0 + 0.2 * alvo),
                    "n_medicoes_3h": int(12 + hora),
                    "janela_3h_valida": True,
                }
            )
    return pd.DataFrame(linhas)


class ModeloComProbabilidades:
    classes_ = np.array([0, 1])

    def predict(self, X):
        return np.array([0, 1, 1][: len(X)])

    def predict_proba(self, X):
        return np.tile([0.25, 0.75], (len(X), 1))


class ModeloComMargem:
    classes_ = np.array([0, 1])

    def predict(self, X):
        return np.array([0, 1, 1][: len(X)])

    def decision_function(self, X):
        return np.linspace(-0.5, 1.0, len(X))


class TestCarregarBase(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.diretorio = Path(self.temp.name)

    def salvar_csv(self, df: pd.DataFrame) -> Path:
        caminho = self.diretorio / "base.csv"
        df.to_csv(caminho, index=False)
        return caminho

    def test_arquivo_inexistente_gera_file_not_found_error(self):
        with self.assertRaises(FileNotFoundError):
            comparador.carregar_base(
                self.diretorio / "inexistente.csv", ATRIBUTOS, "datahora_utc"
            )

    def test_rejeita_colunas_obrigatorias_ausentes(self):
        df = gerar_base_sintetica().drop(columns=["nivel_mare"])
        caminho = self.salvar_csv(df)
        with self.assertRaisesRegex(ValueError, "nivel_mare"):
            comparador.carregar_base(caminho, ATRIBUTOS, "datahora_utc")

    def test_filtra_janelas_marcadas_como_invalidas(self):
        df = gerar_base_sintetica()
        df.loc[df.index[:4], "janela_3h_valida"] = False
        caminho = self.salvar_csv(df)
        saida = comparador.carregar_base(caminho, ATRIBUTOS, "datahora_utc")
        self.assertEqual(len(saida), len(df) - 4)

    def test_aceita_representacoes_textuais_de_janela_valida(self):
        df = gerar_base_sintetica(n_dias=4, registros_por_dia=1)
        df["janela_3h_valida"] = ["true", "1", "1.0", "sim"]
        caminho = self.salvar_csv(df)
        saida = comparador.carregar_base(caminho, ATRIBUTOS, "datahora_utc")
        self.assertEqual(len(saida), 4)

    def test_remove_linhas_com_valores_ausentes_nos_atributos(self):
        df = gerar_base_sintetica()
        df.loc[df.index[:3], "nivel_mare"] = np.nan
        caminho = self.salvar_csv(df)
        saida = comparador.carregar_base(caminho, ATRIBUTOS, "datahora_utc")
        self.assertEqual(len(saida), len(df) - 3)
        self.assertFalse(saida[ATRIBUTOS].isna().any().any())

    def test_rejeita_alvo_nao_binario(self):
        df = gerar_base_sintetica()
        df.loc[df.index[0], "alagamento"] = 2
        caminho = self.salvar_csv(df)
        with self.assertRaisesRegex(ValueError, "binário"):
            comparador.carregar_base(caminho, ATRIBUTOS, "datahora_utc")

    def test_rejeita_dia_com_rotulos_conflitantes(self):
        df = gerar_base_sintetica()
        # As duas primeiras linhas pertencem ao mesmo dia.
        df.loc[df.index[1], "alagamento"] = 1 - df.loc[df.index[1], "alagamento"]
        caminho = self.salvar_csv(df)
        with self.assertRaisesRegex(ValueError, "dias com rótulos"):
            comparador.carregar_base(caminho, ATRIBUTOS, "datahora_utc")

    def test_cria_coluna_dia_e_ordena_temporalmente(self):
        df = gerar_base_sintetica().sample(frac=1, random_state=7)
        caminho = self.salvar_csv(df)
        saida = comparador.carregar_base(caminho, ATRIBUTOS, "datahora_utc")
        self.assertIn("__dia", saida.columns)
        self.assertTrue(saida["datahora_utc"].is_monotonic_increasing)
        self.assertEqual(saida["__dia"].nunique(), 30)


class TestDivisaoPorDia(unittest.TestCase):
    def setUp(self):
        df = gerar_base_sintetica(n_dias=30)
        df["__dia"] = df["datahora_utc"].dt.floor("D")
        self.df = df

    def test_divisao_temporal_preserva_dias_e_ordem(self):
        treino, teste = comparador.dividir_por_dia(
            self.df, modo="temporal", test_size=0.2, seed=17
        )
        dias_treino = set(treino["__dia"].unique())
        dias_teste = set(teste["__dia"].unique())
        self.assertTrue(dias_treino.isdisjoint(dias_teste))
        self.assertLess(max(dias_treino), min(dias_teste))
        self.assertEqual(len(teste["__dia"].unique()), 6)
        self.assertEqual(treino["__dia"].nunique() + teste["__dia"].nunique(), 30)

    def test_divisao_estratificada_preserva_dias_e_classes(self):
        treino, teste = comparador.dividir_por_dia(
            self.df, modo="estratificada_por_dia", test_size=0.2, seed=17
        )
        self.assertTrue(set(treino["__dia"]).isdisjoint(set(teste["__dia"])))
        self.assertEqual(set(treino["alagamento"].unique()), {0, 1})
        self.assertEqual(set(teste["alagamento"].unique()), {0, 1})

    def test_rejeita_test_size_fora_do_intervalo(self):
        for valor in (0, 1, -0.1, 1.1):
            with self.subTest(test_size=valor):
                with self.assertRaisesRegex(ValueError, "test-size"):
                    comparador.dividir_por_dia(self.df, "temporal", valor, 17)

    def test_rejeita_teste_temporal_sem_as_duas_classes(self):
        df = self.df.copy()
        # Os últimos dias ficam todos negativos; a função não troca o protocolo.
        dias = sorted(df["__dia"].unique())
        df.loc[df["__dia"].isin(dias[-6:]), "alagamento"] = 0
        with self.assertRaisesRegex(ValueError, "duas classes"):
            comparador.dividir_por_dia(df, "temporal", 0.2, 17)

    def test_rejeita_treino_ou_teste_vazio(self):
        df = self.df[self.df["__dia"] == self.df["__dia"].min()].copy()
        with self.assertRaisesRegex(ValueError, "duas classes|vazio"):
            comparador.dividir_por_dia(df, "temporal", 0.2, 17)


class TestCVPorDia(unittest.TestCase):
    def setUp(self):
        df = gerar_base_sintetica(n_dias=18, registros_por_dia=3)
        self.dias = df["datahora_utc"].dt.floor("D")
        self.y = df["alagamento"].to_numpy()

    def test_folds_nao_separam_medicoes_do_mesmo_dia(self):
        cv = comparador.CVPorDia(self.dias, n_splits=3)
        X = np.zeros((len(self.dias), 1))
        folds = list(cv.split(X, self.y))
        self.assertEqual(len(folds), 3)
        for idx_treino, idx_validacao in folds:
            dias_treino = set(self.dias.iloc[idx_treino])
            dias_validacao = set(self.dias.iloc[idx_validacao])
            self.assertTrue(dias_treino.isdisjoint(dias_validacao))
            # Cada dia deve estar integralmente de um lado do fold.
            self.assertEqual(len(idx_treino) % 3, 0)
            self.assertEqual(len(idx_validacao) % 3, 0)

    def test_folds_sao_temporais(self):
        cv = comparador.CVPorDia(self.dias, n_splits=3)
        X = np.zeros((len(self.dias), 1))
        for idx_treino, idx_validacao in cv.split(X, self.y):
            maior_dia_treino = self.dias.iloc[idx_treino].max()
            menor_dia_validacao = self.dias.iloc[idx_validacao].min()
            self.assertLess(maior_dia_treino, menor_dia_validacao)

    def test_rejeita_quantidade_insuficiente_de_dias(self):
        cv = comparador.CVPorDia(self.dias.iloc[:6], n_splits=6)
        with self.assertRaisesRegex(ValueError, "dias insuficiente"):
            list(cv.split(np.zeros((6, 1)), self.y[:6]))

    def test_ignora_fold_se_treino_tiver_apenas_uma_classe(self):
        dias = pd.Series(pd.date_range("2025-01-01", periods=12, tz="UTC").repeat(1))
        y = np.array([0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0])
        cv = comparador.CVPorDia(dias, n_splits=3)
        folds = list(cv.split(np.zeros((12, 1)), y))
        # Os dois primeiros folds têm treino composto apenas pela classe 0.
        self.assertEqual(len(folds), 1)
        for idx_treino, _ in folds:
            self.assertEqual(set(y[idx_treino]), {0, 1})


class TestScoresEAgregacao(unittest.TestCase):
    def test_scores_e_classes_com_probabilidades(self):
        pred, scores = comparador.scores_e_classes(
            ModeloComProbabilidades(), pd.DataFrame({"x": [1, 2, 3]})
        )
        np.testing.assert_array_equal(pred, [0, 1, 1])
        np.testing.assert_allclose(scores, [0.75, 0.75, 0.75])

    def test_scores_e_classes_com_margem(self):
        pred, scores = comparador.scores_e_classes(
            ModeloComMargem(), pd.DataFrame({"x": [1, 2, 3]})
        )
        np.testing.assert_array_equal(pred, [0, 1, 1])
        np.testing.assert_allclose(scores, [-0.5, 0.25, 1.0])

    def test_agrega_predicoes_e_score_por_dia(self):
        df = gerar_base_sintetica(n_dias=2, registros_por_dia=3)
        df["__dia"] = df["datahora_utc"].dt.floor("D")
        pred = np.array([0, 0, 1, 0, 1, 0])
        scores = np.array([0.1, 0.2, 0.9, 0.3, 0.8, 0.4])
        diario = comparador.agregar_por_dia(df, pred, scores)
        self.assertEqual(len(diario), 2)
        self.assertEqual(diario.loc[0, "y_previsto"], 1)
        self.assertAlmostEqual(diario.loc[0, "score"], 0.9)
        self.assertEqual(diario.loc[1, "y_previsto"], 1)
        self.assertAlmostEqual(diario.loc[1, "score"], 0.8)

    def test_metricas_diarias_retorna_matriz_de_confusao(self):
        diario = pd.DataFrame(
            {
                "y_real": [0, 0, 1, 1],
                "y_previsto": [0, 1, 0, 1],
                "score": [0.1, 0.7, 0.4, 0.9],
            }
        )
        metricas = comparador.metricas_diarias(diario)
        self.assertEqual(metricas["n_dias"], 4)
        self.assertEqual(
            metricas["matriz_confusao"], {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
        )
        self.assertAlmostEqual(metricas["acuracia"], 0.5)
        self.assertAlmostEqual(metricas["recall"], 0.5)
        self.assertAlmostEqual(metricas["f1"], 0.5)
        self.assertIn("pr_auc", metricas)


class TestProtecaoDaExecucao(unittest.TestCase):
    def test_main_exige_aceite_dos_negativos_nao_verificados(self):
        args = mock.Mock(aceitar_negativos_nao_verificados=False)
        with mock.patch.object(comparador, "parse_args", return_value=args):
            with self.assertRaisesRegex(ValueError, "ausência de notícia"):
                comparador.main()


if __name__ == "__main__":
    unittest.main()
