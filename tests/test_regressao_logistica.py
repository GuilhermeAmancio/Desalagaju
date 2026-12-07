"""
Testes automatizados — Regressão Logística (Desalagaju)

Usam dados SINTÉTICOS (não dependem de data/processed/base_integrada.csv).

Executar na raiz do repositório:
    python -m unittest tests.test_regressao_logistica -v
    # ou, se tiver pytest instalado:
    pytest tests/test_regressao_logistica.py -v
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

import regressao_logistica as rl  # noqa: E402

ATRIBUTOS = ["chuva_acumulada_3h_mm", "nivel_mare", "n_medicoes_3h"]
# dias (offset a partir do início) com alagamento, espalhados no período
DIAS_ALAGAMENTO = [5, 12, 20, 28, 35, 44, 52, 58]


def gerar_base(n_dias=64, passo_min=30, semente=0):
    """Base sintética: chuva alta nos dias de alagamento, rótulo por dia (como no projeto)."""
    rng = np.random.default_rng(semente)
    inicio = pd.Timestamp("2025-01-01", tz="UTC")
    tempos = pd.date_range(inicio, periods=n_dias * 24 * 60 // passo_min,
                           freq=f"{passo_min}min")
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
    base = dict(entrada=None, divisao="temporal", test_size=0.2, metrica="f1",
                cv_folds=3, atributos=ATRIBUTOS, semente=67)
    base.update(kw)
    return Namespace(**base)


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
            rl.carregar_base(self.dir / "nao_existe.csv", ATRIBUTOS, True)

    def test_sem_coluna_alvo(self):
        c = self.salvar(gerar_base().drop(columns=["alagamento"]))
        with self.assertRaisesRegex(ValueError, "alvo"):
            rl.carregar_base(c, ATRIBUTOS, True)

    def test_atributo_ausente(self):
        c = self.salvar(gerar_base().drop(columns=["nivel_mare"]))
        with self.assertRaisesRegex(ValueError, "nivel_mare"):
            rl.carregar_base(c, ATRIBUTOS, True)

    def test_filtra_janelas_invalidas(self):
        df = gerar_base()
        df.loc[df.index[:100], "janela_3h_valida"] = False
        c = self.salvar(df)
        saida, _ = rl.carregar_base(c, ATRIBUTOS, True)
        self.assertEqual(len(saida), len(df) - 100)

    def test_janela_valida_aceita_formatos_de_texto(self):
        df = gerar_base().head(6).copy()
        df["janela_3h_valida"] = ["True", "1", "1.0", "False", "0", "false"]
        df["alagamento"] = [0, 1, 0, 1, 0, 1]
        c = self.salvar(df)
        saida, _ = rl.carregar_base(c, ATRIBUTOS, False)
        self.assertEqual(len(saida), 3)

    def test_remove_nan_sem_converter_em_zero(self):
        df = gerar_base()
        df.loc[df.index[:10], "alagamento"] = np.nan
        df.loc[df.index[10:15], "nivel_mare"] = np.nan
        c = self.salvar(df)
        saida, _ = rl.carregar_base(c, ATRIBUTOS, True)
        self.assertEqual(len(saida), len(df) - 15)
        self.assertFalse(saida[[rl.ALVO, *ATRIBUTOS]].isna().any().any())

    def test_alvo_nao_binario(self):
        df = gerar_base()
        df.loc[df.index[0], "alagamento"] = 2
        c = self.salvar(df)
        with self.assertRaisesRegex(ValueError, "binario"):
            rl.carregar_base(c, ATRIBUTOS, True)

    def test_uma_unica_classe(self):
        df = gerar_base()
        df["alagamento"] = 0
        c = self.salvar(df)
        with self.assertRaisesRegex(ValueError, "duas classes"):
            rl.carregar_base(c, ATRIBUTOS, True)

    def test_divisao_temporal_exige_coluna_de_tempo(self):
        df = gerar_base().drop(columns=["datahora_utc"])
        c = self.salvar(df)
        with self.assertRaisesRegex(ValueError, "temporal"):
            rl.carregar_base(c, ATRIBUTOS, True)
        # estratificada não exige
        saida, col = rl.carregar_base(c, ATRIBUTOS, False)
        self.assertIsNone(col)
        self.assertGreater(len(saida), 0)

    def test_ordena_por_tempo(self):
        df = gerar_base().sample(frac=1.0, random_state=1)
        c = self.salvar(df)
        saida, col = rl.carregar_base(c, ATRIBUTOS, True)
        self.assertTrue(saida[col].is_monotonic_increasing)

    def test_separador_ponto_e_virgula_e_bom_utf8(self):
        c = self.salvar(gerar_base(), sep=";", encoding="utf-8-sig")
        saida, _ = rl.carregar_base(c, ATRIBUTOS, True)
        self.assertEqual(len(saida), len(gerar_base()))


# --------------------------------------------------------------------------
# dividir
# --------------------------------------------------------------------------
class TestDividir(_BaseTeste):
    def setUp(self):
        super().setUp()
        c = self.salvar(gerar_base())
        self.df, self.col = rl.carregar_base(c, ATRIBUTOS, True)

    def test_temporal_sem_sobreposicao_e_teste_mais_recente(self):
        treino, teste, cv = rl.dividir(self.df, ATRIBUTOS, self.col, args_padrao())
        self.assertLess(treino[self.col].max(), teste[self.col].min())
        self.assertEqual(len(treino) + len(teste), len(self.df))
        self.assertIsInstance(cv, TimeSeriesSplit)
        self.assertAlmostEqual(len(teste) / len(self.df), 0.2, delta=0.03)

    def test_estratificada_preserva_proporcao(self):
        a = args_padrao(divisao="estratificada")
        treino, teste, cv = rl.dividir(self.df, ATRIBUTOS, self.col, a)
        self.assertIsInstance(cv, StratifiedKFold)
        p_total = self.df[rl.ALVO].mean()
        self.assertAlmostEqual(treino[rl.ALVO].mean(), p_total, delta=0.01)
        self.assertAlmostEqual(teste[rl.ALVO].mean(), p_total, delta=0.01)
        self.assertEqual(set(treino.index) & set(teste.index), set())

    def test_test_size_invalido(self):
        for ts in (0, 1, -0.1, 1.5):
            with self.assertRaises(ValueError):
                rl.dividir(self.df, ATRIBUTOS, self.col, args_padrao(test_size=ts))

    def test_cv_folds_invalido(self):
        with self.assertRaises(ValueError):
            rl.dividir(self.df, ATRIBUTOS, self.col, args_padrao(cv_folds=1))

    def test_teste_com_uma_classe_gera_erro(self):
        df = self.df.copy()
        df.loc[df.index[-int(len(df) * 0.3):], rl.ALVO] = 0  # fim da série sem positivos
        with self.assertRaisesRegex(ValueError, "uma classe"):
            rl.dividir(df, ATRIBUTOS, self.col, args_padrao())

    def test_poucos_positivos_no_treino(self):
        df = self.df.copy()
        positivos = df.index[df[rl.ALVO] == 1]
        # mantém só 2 positivos no treino (início) + todos os do teste
        corte = df[self.col].iloc[int(len(df) * 0.8)]
        no_treino = [i for i in positivos if df.loc[i, self.col] < corte]
        df.loc[no_treino[2:], rl.ALVO] = 0
        with self.assertRaisesRegex(ValueError, "positivos"):
            rl.dividir(df, ATRIBUTOS, self.col, args_padrao(cv_folds=5))


# --------------------------------------------------------------------------
# calcular_metricas
# --------------------------------------------------------------------------
class TestMetricas(unittest.TestCase):
    def test_valores_conhecidos(self):
        y = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
        p = np.array([1, 1, 1, 0, 1, 0, 0, 0, 0, 0])  # TP=3 FN=1 FP=1 TN=5
        m = rl.calcular_metricas(y, p)
        cm = m["matriz_confusao"]
        self.assertEqual((cm["tn"], cm["fp"], cm["fn"], cm["tp"]), (5, 1, 1, 3))
        self.assertEqual(cm["matriz"], [[5, 1], [1, 3]])
        self.assertAlmostEqual(m["acuracia"], 0.8)
        self.assertAlmostEqual(m["precisao"], 0.75)
        self.assertAlmostEqual(m["recall"], 0.75)
        self.assertAlmostEqual(m["f1_score"], 0.75)

    def test_sem_previsoes_positivas_nao_quebra(self):
        y = np.array([1, 0, 0, 1])
        p = np.zeros(4, dtype=int)
        m = rl.calcular_metricas(y, p)  # zero_division=0
        self.assertEqual(m["precisao"], 0.0)
        self.assertEqual(m["recall"], 0.0)
        self.assertEqual(m["f1_score"], 0.0)

    def test_matriz_2x2_mesmo_se_so_uma_classe_prevista(self):
        m = rl.calcular_metricas(np.array([0, 0, 0]), np.array([0, 0, 0]))
        self.assertEqual(np.array(m["matriz_confusao"]["matriz"]).shape, (2, 2))


# --------------------------------------------------------------------------
# treinar / pipeline
# --------------------------------------------------------------------------
class TestTreinar(_BaseTeste):
    def setUp(self):
        super().setUp()
        c = self.salvar(gerar_base())
        self.df, self.col = rl.carregar_base(c, ATRIBUTOS, True)
        self.args = args_padrao()
        self.treino, self.teste, self.cv = rl.dividir(self.df, ATRIBUTOS, self.col, self.args)
        self.busca = rl.treinar(self.treino, ATRIBUTOS, self.cv, self.args)

    def test_pipeline_tem_scaler_antes_do_classificador(self):
        nomes = [n for n, _ in self.busca.best_estimator_.steps]
        self.assertEqual(nomes, ["padronizacao", "classificador"])

    def test_scaler_ajustado_somente_no_treino(self):
        esc = self.busca.best_estimator_.named_steps["padronizacao"]
        self.assertIsInstance(esc, StandardScaler)
        np.testing.assert_allclose(esc.mean_, self.treino[ATRIBUTOS].mean().to_numpy(), rtol=1e-6)
        # a média do teste é diferente: confirma que o teste não entrou no ajuste
        self.assertFalse(np.allclose(esc.mean_, self.teste[ATRIBUTOS].mean().to_numpy(), rtol=1e-6))

    def test_hiperparametros_vem_da_grade(self):
        grade = rl.GRANDE_HIPERPARAMETROS
        for k, v in self.busca.best_params_.items():
            self.assertIn(v, grade[k])

    def test_refit_usa_metrica_escolhida(self):
        self.assertEqual(self.busca.refit, "f1")
        busca_r = rl.treinar(self.treino, ATRIBUTOS, self.cv, args_padrao(metrica="recall"))
        self.assertEqual(busca_r.refit, "recall")

    def test_cv_results_tem_metricas_esperadas(self):
        for chave in ("mean_test_f1", "mean_test_recall", "mean_test_precision"):
            self.assertIn(chave, self.busca.cv_results_)

    def test_modelo_aprende_sinal_obvio(self):
        # dados sintéticos separáveis: chuva alta => alagamento
        X, y = self.teste[ATRIBUTOS], self.teste[rl.ALVO]
        prev = self.busca.best_estimator_.predict(X)
        self.assertGreater((prev == y).mean(), 0.9)
        coef = dict(zip(ATRIBUTOS, self.busca.best_estimator_.named_steps["classificador"].coef_[0]))
        self.assertGreater(coef["chuva_acumulada_3h_mm"], 0)

    def test_probabilidades_validas(self):
        mod = self.busca.best_estimator_
        prob = mod.predict_proba(self.teste[ATRIBUTOS])[:, list(mod.classes_).index(1)]
        self.assertTrue(((prob >= 0) & (prob <= 1)).all())


# --------------------------------------------------------------------------
# main (ponta a ponta)
# --------------------------------------------------------------------------
class TestMainPontaAPonta(_BaseTeste):
    def executar(self, *extra):
        entrada = self.salvar(gerar_base())
        processados = self.dir / "processed"
        argv = ["regressao_logistica.py", "--entrada", str(entrada),
                "--cv-folds", "3", *extra]
        patches = [
            mock.patch.object(rl, "RAIZ", self.dir),
            mock.patch.object(rl, "PASTA_PROCESSADOS", processados),
            mock.patch.object(rl, "ARQUIVO_METRICAS", processados / "metricas.json"),
            mock.patch.object(rl, "ARQUIVO_PREDICOES", processados / "predicoes.csv"),
            mock.patch.object(sys, "argv", argv),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        rl.main()
        with open(processados / "metricas.json", encoding="utf-8") as f:
            metricas = json.load(f)
        pred = pd.read_csv(processados / "predicoes.csv", encoding="utf-8-sig")
        return metricas, pred

    def test_gera_arquivos_com_estrutura_correta(self):
        m, pred = self.executar()
        for chave in ("modelo", "protocolo", "atributos", "n_treino", "n_teste",
                      "melhores_hiperparametros", "validacao_cruzada_melhor",
                      "intercepto", "coeficientes", "teste"):
            self.assertIn(chave, m)
        self.assertEqual(set(m["coeficientes"]), set(ATRIBUTOS))
        self.assertEqual(m["protocolo"]["divisao"], "temporal")
        self.assertEqual(len(pred), m["n_teste"])
        for col in ("y_teste", "y_previsto", "prob_alagamento", "acerto", "codEstacao"):
            self.assertIn(col, pred.columns)
        self.assertTrue(pred["prob_alagamento"].between(0, 1).all())
        self.assertTrue(((pred["y_teste"] == pred["y_previsto"]).astype(int) == pred["acerto"]).all())

    def test_metricas_do_json_batem_com_as_predicoes(self):
        m, pred = self.executar()
        cm = m["teste"]["matriz_confusao"]
        self.assertEqual(cm["tn"] + cm["fp"] + cm["fn"] + cm["tp"], len(pred))
        self.assertEqual(cm["tp"], int(((pred.y_teste == 1) & (pred.y_previsto == 1)).sum()))
        self.assertEqual(cm["fn"], int(((pred.y_teste == 1) & (pred.y_previsto == 0)).sum()))

    def test_reprodutibilidade_mesma_semente(self):
        m1, p1 = self.executar()
        m2, p2 = self.executar()
        self.assertEqual(m1["teste"], m2["teste"])
        self.assertEqual(m1["melhores_hiperparametros"], m2["melhores_hiperparametros"])
        pd.testing.assert_frame_equal(p1, p2)

    def test_divisao_estratificada_via_cli(self):
        m, _ = self.executar("--divisao", "estratificada")
        self.assertEqual(m["protocolo"]["divisao"], "estratificada")

    def test_atributos_customizados_via_cli(self):
        m, _ = self.executar("--atributos", "chuva_acumulada_3h_mm", "nivel_mare")
        self.assertEqual(m["atributos"], ["chuva_acumulada_3h_mm", "nivel_mare"])
        self.assertEqual(len(m["coeficientes"]), 2)

    def test_json_e_serializavel_e_sem_nan(self):
        m, _ = self.executar()
        texto = json.dumps(m)
        self.assertNotIn("NaN", texto)


if __name__ == "__main__":
    unittest.main(verbosity=2)
