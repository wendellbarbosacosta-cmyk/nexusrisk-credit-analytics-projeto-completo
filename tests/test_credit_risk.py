#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Testes automatizados do módulo NexusRisk (Crédito & Resolução BACEN 2.682)."""

from pathlib import Path
import os
import sys
import numpy as np
import pandas as pd
import pytest

MODULE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if MODULE_DIR not in sys.path:
    sys.path.insert(0, MODULE_DIR)

from pipeline_credit_risk import (
    REGRAS_BACEN,
    RegrasNegocioBacen,
    aplicar_feature_engineering,
    export_visual_reports,
    gerar_dataset_carteira_credito,
    responder_pergunta_1,
    responder_pergunta_2,
    responder_pergunta_3,
)


@pytest.fixture(scope="module")
def raw_df() -> pd.DataFrame:
    return gerar_dataset_carteira_credito(n_registros=300, random_seed=42)


@pytest.fixture(scope="module")
def feat_df(raw_df: pd.DataFrame) -> pd.DataFrame:
    return aplicar_feature_engineering(raw_df)


def test_regras_bacen_defaults():
    """Valida a tabela regulatória de alíquotas PCLD da Resolução CMN 2.682."""
    regras = RegrasNegocioBacen()
    assert regras.ALÍQUOTAS_PCLD["AA"] == 0.000
    assert regras.ALÍQUOTAS_PCLD["A"] == 0.005
    assert regras.ALÍQUOTAS_PCLD["C"] == 0.030
    assert regras.ALÍQUOTAS_PCLD["F"] == 0.500
    assert regras.ALÍQUOTAS_PCLD["H"] == 1.000
    assert REGRAS_BACEN.ALÍQUOTAS_PCLD == regras.ALÍQUOTAS_PCLD


def test_gerar_dataset_carteira_credito_estrutura(raw_df: pd.DataFrame):
    """Valida formato, integridade de schema e ausência de nulos na geração vetorizada."""
    assert len(raw_df) == 300
    assert not raw_df.isnull().values.any()
    colunas_obrigatorias = [
        "id_cliente", "canal_aquisicao", "produto", "score_credito",
        "renda_mensal", "limite_concedido", "saldo_devedor", "dias_atraso",
        "taxa_juros_mensal", "meses_relacionamento",
    ]
    for col in colunas_obrigatorias:
        assert col in raw_df.columns
    assert (raw_df["score_credito"] >= 300).all() and (raw_df["score_credito"] <= 950).all()
    assert (raw_df["renda_mensal"] >= 1412.0).all()
    assert (raw_df["limite_concedido"] >= 500.0).all() and (raw_df["limite_concedido"] <= 50000.0).all()


def test_gerar_dataset_determinismo():
    """Garante reprodutibilidade determinística sob a mesma seed."""
    df_a = gerar_dataset_carteira_credito(n_registros=100, random_seed=42)
    df_b = gerar_dataset_carteira_credito(n_registros=100, random_seed=42)
    pd.testing.assert_frame_equal(df_a, df_b)


def test_aplicar_feature_engineering_regras_bacen():
    """Verifica regras regulatórias BACEN 2.682 vetorizadas e mapeamento de PCLD."""
    df_teste = pd.DataFrame({
        "id_cliente": [f"CLI-{i}" for i in range(1, 10)],
        "canal_aquisicao": ["Organico"] * 9,
        "produto": ["Cartão de Crédito"] * 9,
        "score_credito": [800, 650, 500, 700, 700, 700, 700, 700, 700],
        "renda_mensal": [5000.0] * 9,
        "limite_concedido": [3000.0] * 9,
        "saldo_devedor": [1000.0] * 9,
        "dias_atraso": [0, 0, 0, 10, 20, 45, 70, 100, 200],
        "taxa_juros_mensal": [0.03] * 9,
        "meses_relacionamento": [12] * 9,
    })

    df_res = aplicar_feature_engineering(df_teste)
    assert df_res["rating_bacen"].tolist() == ["AA", "A", "B", "B", "C", "D", "E", "F", "H"]
    assert df_res.loc[0, "pcld_reais"] == 0.0
    assert df_res.loc[5, "aliquota_pcld"] == 0.100
    assert df_res.loc[7, "flag_d90"] == 1
    assert df_res.loc[8, "pcld_reais"] == 1000.0


def test_feature_engineering_faixas_e_dti(feat_df: pd.DataFrame):
    """Valida faixas de score, renda, status de cobrança e fórmula do DTI."""
    expected_dti = (feat_df["limite_concedido"] / feat_df["renda_mensal"]).round(3)
    np.testing.assert_allclose(feat_df["dti"], expected_dti, atol=1e-4)
    assert "Indefinido" not in feat_df["faixa_score"].values
    assert "Indefinido" not in feat_df["faixa_renda"].values
    assert "Indefinido" not in feat_df["status_cobranca"].values


def test_pcld_consistency(feat_df: pd.DataFrame):
    """Confirma que pcld_reais corresponde exatamente a saldo_devedor * aliquota_pcld."""
    expected_pcld = (feat_df["saldo_devedor"] * feat_df["aliquota_pcld"]).round(2)
    np.testing.assert_allclose(feat_df["pcld_reais"], expected_pcld, atol=0.02)
    assert (feat_df["pcld_reais"] >= 0.0).all()
    assert (feat_df["pcld_reais"] <= feat_df["saldo_devedor"]).all()


def test_pergunta_1_canais_e_default(feat_df: pd.DataFrame):
    """Valida Pergunta 1: agrupamento por canal/renda e ordenação por taxa de default."""
    p1 = responder_pergunta_1(feat_df)
    assert isinstance(p1, pd.DataFrame)
    assert "taxa_default_pct" in p1.columns
    assert p1["taxa_default_pct"].iloc[0] == p1["taxa_default_pct"].max()
    assert int(p1["total_clientes"].sum()) == len(feat_df)


def test_pergunta_2_calibracao_score_dti(feat_df: pd.DataFrame):
    """Valida Pergunta 2: calibração de limite e DTI por faixa de score."""
    p2 = responder_pergunta_2(feat_df)
    assert isinstance(p2, pd.DataFrame)
    assert "dti_medio" in p2.columns
    assert int(p2["clientes"].sum()) == len(feat_df)


def test_pergunta_3_roi_regua_preventiva(feat_df: pd.DataFrame):
    """Valida Pergunta 3: economia projetada de PCLD e ROI da régua D16-D60."""
    p3 = responder_pergunta_3(feat_df)
    assert isinstance(p3, dict)
    assert p3["custo_implementacao"] == 150000.0
    assert p3["saldo_em_alerta"] >= 0.0
    assert p3["roi_multiplicador"] >= 0.0


def test_export_visual_reports(tmp_path: Path, feat_df: pd.DataFrame):
    """Garante geração de gráficos PNG (300 DPI) e painel Plotly HTML sem erros."""
    export_visual_reports(feat_df, output_dir=tmp_path)
    png1 = tmp_path / "01_inadimplencia_por_canal_e_score.png"
    png2 = tmp_path / "02_pcld_por_rating_bacen.png"
    html = tmp_path / "painel_credito_interativo.html"
    assert png1.exists() and png1.stat().st_size > 10_000
    assert png2.exists() and png2.stat().st_size > 10_000
    assert html.exists() and html.stat().st_size > 10_000
