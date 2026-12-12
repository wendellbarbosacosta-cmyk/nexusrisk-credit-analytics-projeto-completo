#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Projeto: NexusRisk - Otimização de Carteira de Crédito e Mitigação de Inadimplência D90+
Segmento: Fintech & Bancos Digitais (Crédito PF & Meios de Pagamento)
Autor: Wendell Barbosa Costa (Portfólio de Data Analytics)
Norma: PEP 8 Compliant, Type Annotations e Docstrings Executivas

Descrição:
    Este script orquestra a ingestão, geração 100% vetorizada em NumPy/Pandas,
    feature engineering regulatória sem uso de `.apply()` e modelagem de regras de
    negócio para diagnóstico de risco de crédito, respondendo a 3 perguntas críticas
    e calculando provisões PCLD conforme a Resolução CMN/BACEN nº 2.682.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sys
from typing import Dict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns

# Configuração de encoding UTF-8 para ambientes Windows PowerShell/CMD
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


# =============================================================================
# 1. CONFIGURAÇÕES GLOBAIS E ESTILO PEP 8
# =============================================================================

sns.set_theme(style="whitegrid", palette="muted")
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

OUTPUT_DIR = Path("relatorios_credito")


@dataclass(frozen=True)
class RegrasNegocioBacen:
    """Parâmetros regulatórios de provisão BACEN (Resolução CMN nº 2.682)."""

    ALÍQUOTAS_PCLD: Dict[str, float] = field(
        default_factory=lambda: {
            "AA": 0.000,
            "A": 0.005,
            "B": 0.010,
            "C": 0.030,
            "D": 0.100,
            "E": 0.300,
            "F": 0.500,
            "G": 0.700,
            "H": 1.000,
        }
    )


REGRAS_BACEN = RegrasNegocioBacen()


# =============================================================================
# 2. GERAÇÃO VETORIZADA DE DADOS SINTÉTICOS REALISTAS
# =============================================================================

def gerar_dataset_carteira_credito(
    n_registros: int = 1000, random_seed: int = 42
) -> pd.DataFrame:
    """Gera um conjunto de dados 100% vetorizado de uma carteira de crédito PF.

    Args:
        n_registros: Quantidade de clientes na carteira.
        random_seed: Semente pseudoaleatória para reprodutibilidade estrita.

    Returns:
        pd.DataFrame com colunas cadastrais, financeiras e comportamentais.
    """
    rng = np.random.default_rng(random_seed)

    canais = [
        "Organico",
        "Trafego Pago",
        "Parcerias & Afiliados",
        "Member-get-Member",
    ]
    prob_canais = [0.28, 0.35, 0.22, 0.15]

    produtos = ["Cartão de Crédito", "Empréstimo Pessoal", "Cheque Especial"]
    prob_produtos = [0.65, 0.25, 0.10]

    cliente_ids = np.array([f"CLI-{i:06d}" for i in range(1, n_registros + 1)])
    canais_atribuidos = rng.choice(canais, size=n_registros, p=prob_canais)
    produtos_atribuidos = rng.choice(produtos, size=n_registros, p=prob_produtos)

    n_baixo = int(n_registros * 0.3)
    n_alto = n_registros - n_baixo
    scores_baixo = rng.normal(loc=480, scale=60, size=n_baixo)
    scores_alto = rng.normal(loc=720, scale=75, size=n_alto)
    scores = np.concatenate([scores_baixo, scores_alto])
    rng.shuffle(scores)
    scores = np.clip(np.round(scores), 300, 950).astype(int)

    rendas = np.round(
        np.exp(rng.normal(loc=8.0, scale=0.55, size=n_registros)) + (scores * 2.5),
        2,
    )
    rendas = np.clip(rendas, 1412.0, 35000.0)

    multiplicadores = np.select(
        [
            canais_atribuidos == "Parcerias & Afiliados",
            canais_atribuidos == "Trafego Pago",
            scores >= 750,
            scores < 550,
        ],
        [0.95, 0.75, 0.85, 0.35],
        default=0.50,
    )
    limites_raw = rendas * multiplicadores * rng.uniform(0.7, 1.4, size=n_registros)
    limites_arr = np.round(np.clip(limites_raw, 500.0, 50000.0), 2)

    utilizacao = rng.uniform(0.35, 0.98, size=n_registros)
    saldos_devedores = np.round(limites_arr * utilizacao, 2)

    dti_arr = limites_arr / rendas
    prob_default = (
        0.05
        + np.where(canais_atribuidos == "Parcerias & Afiliados", 0.18, 0.0)
        + np.where(scores < 550, 0.22, 0.0)
        + np.where(dti_arr > 0.8, 0.15, 0.0)
    )
    prob_default = np.minimum(0.85, prob_default)

    atraso_opcoes = np.array([20, 45, 75, 115, 180, 240])
    atraso_sorteado = rng.choice(
        atraso_opcoes, size=n_registros, p=[0.20, 0.20, 0.15, 0.25, 0.10, 0.10]
    )
    dias_atraso = np.where(rng.random(n_registros) < prob_default, atraso_sorteado, 0)

    taxas_juros_mensal = np.select(
        [scores >= 750, scores >= 600],
        [0.029, 0.045],
        default=0.079,
    )
    meses_relacionamento = rng.integers(1, 48, size=n_registros)

    return pd.DataFrame(
        {
            "id_cliente": cliente_ids,
            "canal_aquisicao": canais_atribuidos,
            "produto": produtos_atribuidos,
            "score_credito": scores,
            "renda_mensal": rendas,
            "limite_concedido": limites_arr,
            "saldo_devedor": saldos_devedores,
            "dias_atraso": dias_atraso,
            "taxa_juros_mensal": taxas_juros_mensal,
            "meses_relacionamento": meses_relacionamento,
        }
    )


# =============================================================================
# 3. FEATURE ENGINEERING & REGRAS DE NEGÓCIO (100% VETORIZADO)
# =============================================================================

def aplicar_feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """Enriquece o DataFrame com métricas regulatórias, DTI e rating BACEN vetorizado."""
    df_feat = df.copy()

    df_feat["dti"] = (
        df_feat["limite_concedido"] / df_feat["renda_mensal"]
    ).round(3)

    condicoes_score = [
        df_feat["score_credito"] < 550,
        (df_feat["score_credito"] >= 550) & (df_feat["score_credito"] < 700),
        (df_feat["score_credito"] >= 700) & (df_feat["score_credito"] < 850),
        df_feat["score_credito"] >= 850,
    ]
    rotulos_score = [
        "Baixo (<550)",
        "Médio (550-699)",
        "Alto (700-849)",
        "Excelente (>=850)",
    ]
    df_feat["faixa_score"] = np.select(
        condicoes_score, rotulos_score, default="Indefinido"
    )

    condicoes_renda = [
        df_feat["renda_mensal"] <= 2500,
        (df_feat["renda_mensal"] > 2500) & (df_feat["renda_mensal"] <= 5000),
        (df_feat["renda_mensal"] > 5000) & (df_feat["renda_mensal"] <= 10000),
        df_feat["renda_mensal"] > 10000,
    ]
    rotulos_renda = [
        "Até R$ 2.500",
        "R$ 2.501 - R$ 5.000",
        "R$ 5.001 - R$ 10.000",
        "Acima de R$ 10.000",
    ]
    df_feat["faixa_renda"] = np.select(
        condicoes_renda, rotulos_renda, default="Indefinido"
    )

    condicoes_atraso = [
        df_feat["dias_atraso"] == 0,
        (df_feat["dias_atraso"] >= 1) & (df_feat["dias_atraso"] <= 15),
        (df_feat["dias_atraso"] >= 16) & (df_feat["dias_atraso"] <= 60),
        (df_feat["dias_atraso"] >= 61) & (df_feat["dias_atraso"] <= 90),
        df_feat["dias_atraso"] > 90,
    ]
    rotulos_atraso = [
        "Em Dia (D0)",
        "Atraso Leve (D1-D15)",
        "Alerta (D16-D60)",
        "Crítico (D61-D90)",
        "Inadimplente (D90+)",
    ]
    df_feat["status_cobranca"] = np.select(
        condicoes_atraso, rotulos_atraso, default="Indefinido"
    )

    df_feat["flag_d90"] = (df_feat["dias_atraso"] > 90).astype(int)

    # Classificação de Rating BACEN CMN 2.682 100% vetorizada via np.select
    dias = df_feat["dias_atraso"]
    score = df_feat["score_credito"]
    condicoes_rating = [
        dias > 180,
        dias > 120,
        dias > 90,
        dias > 60,
        dias > 30,
        dias > 15,
        dias > 0,
        score >= 750,
        score >= 600,
    ]
    escolhas_rating = ["H", "G", "F", "E", "D", "C", "B", "AA", "A"]
    df_feat["rating_bacen"] = np.select(condicoes_rating, escolhas_rating, default="B")

    df_feat["aliquota_pcld"] = df_feat["rating_bacen"].map(
        REGRAS_BACEN.ALÍQUOTAS_PCLD
    )
    df_feat["pcld_reais"] = (
        df_feat["saldo_devedor"] * df_feat["aliquota_pcld"]
    ).round(2)

    return df_feat


# =============================================================================
# 4. STORYTELLING & RESPOSTA ÀS 3 PERGUNTAS CRÍTICAS DE NEGÓCIO
# =============================================================================

def responder_pergunta_1(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 1: Canal de aquisição e faixa de renda com maior taxa de default."""
    resumo_canal = (
        df.groupby(["canal_aquisicao", "faixa_renda"])
        .agg(
            total_clientes=("id_cliente", "count"),
            volume_carteira=("saldo_devedor", "sum"),
            inadimplentes_d90=("flag_d90", "sum"),
            pcld_acumulado=("pcld_reais", "sum"),
        )
        .reset_index()
    )

    resumo_canal["taxa_default_pct"] = (
        (resumo_canal["inadimplentes_d90"] / resumo_canal["total_clientes"]) * 100
    ).round(2)

    return resumo_canal.sort_values(by="taxa_default_pct", ascending=False)


def responder_pergunta_2(df: pd.DataFrame) -> pd.DataFrame:
    """Pergunta 2: Calibração de limite e score na carteira."""
    resumo_calibracao = (
        df.groupby("faixa_score")
        .agg(
            clientes=("id_cliente", "count"),
            limite_medio=("limite_concedido", "mean"),
            renda_media=("renda_mensal", "mean"),
            dti_medio=("dti", "mean"),
            taxa_default_pct=("flag_d90", "mean"),
            pcld_total=("pcld_reais", "sum"),
        )
        .reset_index()
    )

    resumo_calibracao["taxa_default_pct"] = (
        resumo_calibracao["taxa_default_pct"] * 100
    ).round(2)
    return resumo_calibracao


def responder_pergunta_3(df: pd.DataFrame) -> Dict[str, float]:
    """Pergunta 3: ROI da régua preventiva no estágio D16-D60."""
    clientes_alerta = df[df["status_cobranca"] == "Alerta (D16-D60)"]
    saldo_em_risco = float(clientes_alerta["saldo_devedor"].sum())
    pcld_atual_alerta = float(clientes_alerta["pcld_reais"].sum())

    perda_esperada_sem_intervencao = saldo_em_risco * 0.55 * 0.70
    perda_esperada_com_intervencao = saldo_em_risco * 0.16 * 0.70

    economia_estimada_anual = (
        perda_esperada_sem_intervencao - perda_esperada_com_intervencao
    )
    custo_implementacao_tech = 150000.0
    roi_estrategia = round(economia_estimada_anual / custo_implementacao_tech, 2)

    return {
        "saldo_em_alerta": round(saldo_em_risco, 2),
        "pcld_atual_alerta": round(pcld_atual_alerta, 2),
        "economia_projetada_pld": round(economia_estimada_anual, 2),
        "custo_implementacao": custo_implementacao_tech,
        "roi_multiplicador": roi_estrategia,
    }


def export_visual_reports(
    df: pd.DataFrame,
    output_dir: Optional[Path] = None,
) -> None:
    """Exporta gráficos estáticos Seaborn (300 DPI) e painel interativo Plotly."""
    target_dir = output_dir or (Path(__file__).resolve().parent / OUTPUT_DIR)
    target_dir.mkdir(parents=True, exist_ok=True)

    # 1. Inadimplência D90+ por Canal de Aquisição e Faixa de Score
    resumo_canal = (
        df.groupby(["canal_aquisicao", "faixa_score"], as_index=False)["flag_d90"]
        .mean()
    )
    resumo_canal["taxa_default_pct"] = (resumo_canal["flag_d90"] * 100.0).round(2)

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=resumo_canal,
        x="canal_aquisicao",
        y="taxa_default_pct",
        hue="faixa_score",
        palette="viridis",
        ax=ax,
    )
    ax.set_title(
        "NexusRisk — Inadimplência D90+ (%) por Canal de Aquisição e Faixa de Score",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Canal de Aquisição", fontsize=11)
    ax.set_ylabel("Taxa de Default D90+ (%)", fontsize=11)
    ax.legend(title="Faixa de Score", fontsize=9)
    plt.xticks(rotation=12)
    plt.tight_layout()
    fig.savefig(target_dir / "01_inadimplencia_por_canal_e_score.png", dpi=300)
    plt.close(fig)

    # 2. Exposição de Provisão PCLD por Rating BACEN CMN 2.682
    ordem_rating = ["AA", "A", "B", "C", "D", "E", "F", "G", "H"]
    resumo_pcld = (
        df.groupby("rating_bacen", as_index=False)["pcld_reais"]
        .sum()
    )
    resumo_pcld["pcld_mil"] = resumo_pcld["pcld_reais"] / 1e3

    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(
        data=resumo_pcld,
        x="rating_bacen",
        y="pcld_mil",
        order=[r for r in ordem_rating if r in resumo_pcld["rating_bacen"].values],
        hue="rating_bacen",
        palette="rocket",
        legend=False,
        ax=ax,
    )
    ax.set_title(
        "NexusRisk — Provisão Regulatória PCLD (R$ Mil) por Rating BACEN CMN 2.682",
        fontsize=13,
        fontweight="bold",
    )
    ax.set_xlabel("Rating Regulatório BACEN (AA a H)", fontsize=11)
    ax.set_ylabel("Provisão PCLD Acumulada (R$ Mil)", fontsize=11)
    plt.tight_layout()
    fig.savefig(target_dir / "02_pcld_por_rating_bacen.png", dpi=300)
    plt.close(fig)

    # 3. Painel Interativo Plotly (Score vs DTI & PCLD)
    fig_plotly = px.scatter(
        df,
        x="score_credito",
        y="dti",
        size="saldo_devedor",
        color="status_cobranca",
        hover_data=["id_cliente", "canal_aquisicao", "rating_bacen", "pcld_reais"],
        title="NexusRisk Analytics — Score de Crédito vs. Alavancagem DTI e PCLD",
        labels={
            "score_credito": "Score de Crédito",
            "dti": "Índice DTI (Limite / Renda)",
            "status_cobranca": "Status de Cobrança",
        },
        template="plotly_dark",
    )
    fig_plotly.write_html(str(target_dir / "painel_credito_interativo.html"))


def main() -> None:
    """Executa o pipeline completo de crédito NexusRisk."""
    base_dir = Path(__file__).resolve().parent
    print("=" * 80)
    print("🚀 NEXUSRISK: PIPELINE EXECUTIVO DE ANÁLISE DE RISCO DE CRÉDITO PF")
    print("=" * 80)
    df_bruto = gerar_dataset_carteira_credito(n_registros=1200, random_seed=42)
    df_final = aplicar_feature_engineering(df_bruto)

    taxa_d90 = round(float(df_final["flag_d90"].mean() * 100.0), 2)
    pcld_total = float(df_final["pcld_reais"].sum())
    print(f"✓ Carteira processada: {len(df_final):,} clientes | Default D90+: {taxa_d90}%")
    print(f"✓ Saldo Devedor Total: R$ {df_final['saldo_devedor'].sum():,.2f}")
    print(f"✓ Provisão PCLD Total (CMN 2.682): R$ {pcld_total:,.2f}")

    print("\n--- PERGUNTA 1: Canal e Faixa de Renda com Maior Default ---")
    print(responder_pergunta_1(df_final).head(5).to_string(index=False))

    print("\n--- PERGUNTA 2: Calibração de Limite, DTI e Score ---")
    print(responder_pergunta_2(df_final).to_string(index=False))

    print("\n--- PERGUNTA 3: ROI da Régua Preventiva no Estágio D16-D60 ---")
    for k, v in responder_pergunta_3(df_final).items():
        print(f"  • {k}: {v:,.2f}")

    export_visual_reports(df_final, output_dir=base_dir / OUTPUT_DIR)
    df_final.to_csv(base_dir / "dataset_carteira_credito_analisada.csv", index=False, encoding="utf-8")
    print("✓ Relatórios 300 DPI, painel Plotly HTML e CSV exportados com sucesso.")
    print("=" * 80)


if __name__ == "__main__":
    main()
