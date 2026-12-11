import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ_REAL = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ_REAL / "src"))

import engenharia_atributos as ea


class TestCalculoJanela3h(unittest.TestCase):
    def _grupo(self, minutos):
        inicio = pd.Timestamp("2025-01-01", tz="UTC")
        tempos = inicio + pd.to_timedelta(np.asarray(minutos), unit="m")
        return pd.DataFrame(
            {
                "codEstacao": "280030801A",
                "datahora_utc": tempos,
                "valorMedida": np.ones(len(minutos)),
            }
        )

    def test_aceita_cobertura_completa_sem_lacuna_grande(self):
        grupo = self._grupo(list(range(0, 181, 10)))
        saida = ea.calcular_chuva_3h_por_estacao(grupo)
        self.assertTrue(bool(saida["janela_3h_valida"].iloc[-1]))
        self.assertAlmostEqual(
            saida["chuva_acumulada_3h_mm"].iloc[-1],
            18.0,
        )

    def test_rejeita_janela_com_lacuna_maior_que_60_min(self):
        grupo = self._grupo([0, 10, 20, 30, 40, 50, 130, 140, 150, 160, 170, 180])
        saida = ea.calcular_chuva_3h_por_estacao(grupo)
        self.assertFalse(bool(saida["janela_3h_valida"].iloc[-1]))
        self.assertTrue(np.isnan(saida["chuva_acumulada_3h_mm"].iloc[-1]))

    def test_rejeita_borda_inicial_distante(self):
        grupo = self._grupo([0, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180])
        saida = ea.calcular_chuva_3h_por_estacao(grupo)
        self.assertFalse(bool(saida["janela_3h_valida"].iloc[-1]))

    def test_rejeita_cobertura_inferior_a_80_porcento(self):
        minutos = list(range(0, 181, 10))
        minutos = [m for m in minutos if m not in {100, 110, 120, 130}]
        grupo = self._grupo(minutos)
        saida = ea.calcular_chuva_3h_por_estacao(grupo)
        self.assertFalse(bool(saida["janela_3h_valida"].iloc[-1]))

    def test_ausencia_nao_e_convertida_em_zero(self):
        grupo = self._grupo([0, 10, 20, 30, 130, 140, 150, 160, 170, 180])
        saida = ea.calcular_chuva_3h_por_estacao(grupo)
        self.assertTrue(saida["chuva_acumulada_3h_mm"].isna().any())


if __name__ == "__main__":
    unittest.main()
