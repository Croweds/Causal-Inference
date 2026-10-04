"""Experimento semi-sintético de inferência causal para escalonamento horizontal.

Este programa reproduz o experimento descrito no artigo "Estimativa do Efeito
Causal do Escalonamento Horizontal sobre a Latência P95 de Aplicações em Nuvem".

O objetivo é comparar três formas de estimar o efeito de ampliar uma aplicação
de uma para duas instâncias:

1. diferença simples de médias, sem ajuste causal;
2. regressão linear ajustada;
3. ponderação pelo inverso da probabilidade de tratamento (IPW).

Por padrão, são executadas 20 repetições com 2.000 observações e 500
reamostragens bootstrap por repetição. Esses valores correspondem à versão
final do artigo. Parâmetros menores podem ser informados pela linha de comando
para testar a instalação mais rapidamente.
"""

from __future__ import annotations

# argparse interpreta os parâmetros opcionais fornecidos no terminal.
import argparse

# json é usado para registrar os parâmetros e o ambiente computacional.
import json

# platform e sys registram informações da máquina e da versão do Python.
import platform
import sys

# dataclass organiza os parâmetros do experimento em uma estrutura imutável.
from dataclasses import asdict, dataclass

# importlib.metadata consulta as versões das bibliotecas instaladas.
from importlib.metadata import PackageNotFoundError, version

# Path cria caminhos compatíveis com Windows, Linux e macOS.
from pathlib import Path

# matplotlib produz as duas figuras utilizadas na seção de resultados.
import matplotlib.pyplot as plt

# NumPy realiza cálculos matriciais, amostragem aleatória e álgebra linear.
import numpy as np

# pandas organiza as observações e exporta os resultados em arquivos CSV.
import pandas as pd


# ---------------------------------------------------------------------------
# 1. DEFINIÇÕES GERAIS DO EXPERIMENTO
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Configuracao:
    """Agrupa todas as definições que controlam a execução do experimento.

    A classe é imutável (``frozen=True``) para evitar alterações acidentais nos
    parâmetros durante a simulação. Os valores padrão são exatamente os usados
    para produzir os resultados apresentados no artigo.

    Attributes:
        n_observacoes: quantidade de janelas operacionais em cada repetição.
        n_repeticoes: quantidade de conjuntos independentes simulados.
        n_bootstrap: quantidade de reamostragens usadas em cada intervalo.
        carga_min: menor taxa simulada de requisições por segundo.
        carga_max: maior taxa simulada de requisições por segundo.
        prob_complexidade: probabilidade de uma requisição ser complexa.
        ps_min: limite inferior do propensity score aceito no suporte comum.
        ps_max: limite superior do propensity score aceito no suporte comum.
        semente_inicial: primeira semente pseudoaleatória da sequência.
    """

    n_observacoes: int = 2_000
    n_repeticoes: int = 20
    n_bootstrap: int = 500
    carga_min: float = 20.0
    carga_max: float = 120.0
    prob_complexidade: float = 0.50
    ps_min: float = 0.05
    ps_max: float = 0.95
    semente_inicial: int = 20_261_001

    @property
    def sementes(self) -> tuple[int, ...]:
        """Retorna uma semente diferente e reproduzível para cada repetição."""

        return tuple(
            range(self.semente_inicial, self.semente_inicial + self.n_repeticoes)
        )


# Ordem fixa dos métodos nas tabelas e nas figuras.
METODOS = ("Diferença de médias", "Regressão ajustada", "IPW")

# Paleta de cores usada para manter as figuras visualmente consistentes.
CORES = {
    "Diferença de médias": "#A44A3F",
    "Regressão ajustada": "#23668F",
    "IPW": "#2E918C",
}


# ---------------------------------------------------------------------------
# 2. FUNÇÕES AUXILIARES
# ---------------------------------------------------------------------------


def sigmoide(valor: np.ndarray) -> np.ndarray:
    """Transforma valores reais em probabilidades entre zero e um.

    A função logística é usada na geração e na estimação da probabilidade de
    escalonamento. A implementação separa valores positivos e negativos para
    evitar estouro numérico ao calcular a exponencial.

    Args:
        valor: vetor NumPy contendo os preditores lineares.

    Returns:
        Vetor com probabilidades no intervalo aberto entre zero e um.
    """

    valor = np.asarray(valor, dtype=float)
    resultado = np.empty_like(valor)

    # Para valores positivos, usa-se a forma tradicional da função logística.
    positivos = valor >= 0
    resultado[positivos] = 1.0 / (1.0 + np.exp(-valor[positivos]))

    # Para valores negativos, esta forma equivalente evita calcular exp(-x)
    # quando -x é muito grande.
    exponencial = np.exp(valor[~positivos])
    resultado[~positivos] = exponencial / (1.0 + exponencial)

    return resultado


def versao_pacote(nome: str) -> str:
    """Consulta a versão instalada de uma biblioteca.

    O registro das versões ajuda outra pessoa a reproduzir o mesmo ambiente.

    Args:
        nome: nome do pacote conforme registrado no Python.

    Returns:
        Versão instalada ou a expressão ``não instalado``.
    """

    try:
        return version(nome)
    except PackageNotFoundError:
        return "não instalado"


# ---------------------------------------------------------------------------
# 3. PROCESSO GERADOR DOS DADOS
# ---------------------------------------------------------------------------


def gerar_dados(semente: int, cfg: Configuracao) -> pd.DataFrame:
    """Gera uma repetição completa do estudo semi-sintético.

    Cada linha representa uma janela operacional. Primeiro são geradas as
    condições anteriores à intervenção: carga, complexidade e CPU inicial.
    Depois é sorteada a decisão de escalonamento. Por fim são calculadas as
    latências potenciais com uma e duas instâncias e selecionada a latência
    correspondente ao tratamento efetivamente observado.

    Args:
        semente: número que torna a geração pseudoaleatória reproduzível.
        cfg: configuração completa do experimento.

    Returns:
        DataFrame com covariáveis, tratamento, resultados potenciais, efeito
        individual conhecido e latência P95 observada.
    """

    # O gerador local impede que outras operações aleatórias alterem a sequência.
    rng = np.random.default_rng(semente)

    # A carga é distribuída uniformemente entre 20 e 120 requisições/segundo.
    carga = rng.uniform(cfg.carga_min, cfg.carga_max, cfg.n_observacoes)

    # Complexidade 0 representa requisições simples e 1, requisições complexas.
    complexidade = rng.binomial(
        1, cfg.prob_complexidade, cfg.n_observacoes
    )

    # O termo aleatório representa variações de CPU não explicadas pelas
    # covariáveis observadas.
    erro_cpu = rng.normal(0.0, 5.0, cfg.n_observacoes)

    # Equação 2 do artigo: utilização inicial de CPU.
    # np.clip restringe os valores finais ao intervalo fisicamente possível.
    cpu = np.clip(
        20.0 + 0.45 * carga + 15.0 * complexidade + erro_cpu,
        0.0,
        100.0,
    )

    # Equação 3 do artigo: probabilidade conhecida de escalonamento.
    # Carga e CPU maiores tornam o tratamento mais provável e criam o
    # confundimento que os métodos ajustados deverão controlar.
    ps_verdadeiro = sigmoide(-6.0 + 0.06 * cpu + 0.02 * carga)

    # O tratamento vale 1 para duas instâncias e 0 para uma instância.
    tratamento = rng.binomial(1, ps_verdadeiro, cfg.n_observacoes)

    # O erro da latência representa oscilações não explicadas pelo modelo.
    erro_y = rng.normal(0.0, 10.0, cfg.n_observacoes)

    # Y(0): latência potencial que seria observada com uma instância.
    y0 = 60.0 + 1.2 * carga + 20.0 * complexidade + 0.5 * cpu + erro_y

    # Efeito individual programado: o escalonamento reduz mais a latência em
    # condições de carga elevada. O sinal negativo representa uma redução.
    efeito_individual = -(25.0 + 0.25 * carga)

    # Y(1): latência potencial que seria observada com duas instâncias.
    y1 = y0 + efeito_individual

    # Em dados observacionais somente um dos resultados potenciais é visto.
    # A simulação mantém ambos para que o efeito de referência seja conhecido.
    y_observado = np.where(tratamento == 1, y1, y0)

    return pd.DataFrame(
        {
            "carga": carga,
            "complexidade": complexidade,
            "cpu_inicial": cpu,
            "ps_verdadeiro": ps_verdadeiro,
            "tratamento": tratamento,
            "y0": y0,
            "y1": y1,
            "efeito_verdadeiro": efeito_individual,
            "latencia_p95": y_observado,
        }
    )


# ---------------------------------------------------------------------------
# 4. PROPENSITY SCORE E SUPORTE COMUM
# ---------------------------------------------------------------------------


def ajustar_propensity_score(df: pd.DataFrame) -> np.ndarray:
    """Estima a probabilidade de tratamento por regressão logística.

    A regressão logística é ajustada pelo algoritmo de Newton-Raphson usando
    somente NumPy. Isso reduz o número de dependências e evita exigir
    ``statsmodels`` ou ``scikit-learn``.

    As variáveis usadas são carga, CPU inicial e complexidade, todas medidas
    antes do tratamento.

    Args:
        df: observações de uma repetição ou reamostragem bootstrap.

    Returns:
        Propensity score estimado para cada observação.
    """

    # X contém as covariáveis anteriores ao tratamento; y indica o tratamento.
    x_bruto = df[["carga", "cpu_inicial", "complexidade"]].to_numpy(dtype=float)
    y = df["tratamento"].to_numpy(dtype=float)

    # A padronização coloca as covariáveis em escalas semelhantes e melhora a
    # estabilidade numérica do algoritmo iterativo.
    medias = x_bruto.mean(axis=0)
    desvios = x_bruto.std(axis=0)
    desvios[desvios == 0] = 1.0
    x_padronizado = (x_bruto - medias) / desvios

    # A primeira coluna de valores 1 representa o intercepto da regressão.
    x = np.column_stack([np.ones(len(df)), x_padronizado])

    # Os coeficientes começam em zero e são atualizados a cada iteração.
    beta = np.zeros(x.shape[1])

    # Uma regularização numérica muito pequena evita matrizes singulares. O
    # intercepto não é regularizado.
    identidade = np.eye(x.shape[1])
    identidade[0, 0] = 0.0

    for _ in range(100):
        # Probabilidades extremas são limitadas para evitar divisões por zero.
        probabilidades = np.clip(sigmoide(x @ beta), 1e-8, 1.0 - 1e-8)

        # Termos necessários ao gradiente e à matriz de informação.
        pesos = probabilidades * (1.0 - probabilidades)
        gradiente = x.T @ (y - probabilidades)
        informacao = x.T @ (pesos[:, None] * x) + 1e-8 * identidade

        # Newton-Raphson resolve o passo que atualiza os coeficientes.
        passo = np.linalg.solve(informacao, gradiente)
        beta_novo = beta + passo

        # O algoritmo para quando a maior mudança é inferior à tolerância.
        if np.max(np.abs(beta_novo - beta)) < 1e-8:
            beta = beta_novo
            break

        beta = beta_novo

    return np.clip(sigmoide(x @ beta), 1e-8, 1.0 - 1e-8)


def restringir_suporte(
    df: pd.DataFrame, cfg: Configuracao
) -> pd.DataFrame:
    """Mantém apenas observações com comparabilidade entre os grupos.

    A região de suporte comum é definida por propensity scores entre 0,05 e
    0,95. Assim, são removidas situações nas quais o escalonamento ou o não
    escalonamento era quase certo e havia pouca base para comparação.

    Args:
        df: conjunto de dados antes da restrição.
        cfg: configuração que contém os limites do propensity score.

    Returns:
        Cópia do DataFrame com ``ps_estimado`` e somente observações elegíveis.
    """

    trabalho = df.copy()
    trabalho["ps_estimado"] = ajustar_propensity_score(trabalho)

    mascara = trabalho["ps_estimado"].between(
        cfg.ps_min, cfg.ps_max, inclusive="both"
    )

    return trabalho.loc[mascara].copy()


# ---------------------------------------------------------------------------
# 5. ESTIMADORES COMPARADOS
# ---------------------------------------------------------------------------


def estimar_diferenca_medias(df: pd.DataFrame) -> float:
    """Calcula a comparação associativa sem ajuste de confundimento.

    A média do grupo com uma instância é subtraída da média do grupo com duas
    instâncias. O método é deliberadamente simples e serve como referência
    para demonstrar o viés produzido pela falta de ajuste.
    """

    medias = df.groupby("tratamento")["latencia_p95"].mean()
    return float(medias.loc[1] - medias.loc[0])


def matriz_regressao(
    df: pd.DataFrame, tratamento: np.ndarray | pd.Series
) -> pd.DataFrame:
    """Constrói a matriz usada pela regressão linear ajustada.

    Além das covariáveis, o modelo contém a interação tratamento × carga. Essa
    interação permite que o efeito do escalonamento varie conforme a demanda,
    como foi definido no processo gerador dos dados.
    """

    t = np.asarray(tratamento)

    return pd.DataFrame(
        {
            "const": 1.0,
            "tratamento": t,
            "carga": df["carga"].to_numpy(),
            "cpu_inicial": df["cpu_inicial"].to_numpy(),
            "complexidade": df["complexidade"].to_numpy(),
            "tratamento_x_carga": t * df["carga"].to_numpy(),
        },
        index=df.index,
    )


def estimar_regressao(df: pd.DataFrame) -> float:
    """Estima o efeito médio por regressão ajustada e padronização.

    Primeiro, uma regressão linear é ajustada aos resultados observados. Em
    seguida, o modelo prevê, para cada observação, a latência sob T=1 e sob T=0.
    A média das diferenças entre essas duas previsões estima o ATE.

    Args:
        df: observações já restritas à região de suporte comum.

    Returns:
        Efeito médio estimado em milissegundos.
    """

    # Ajusta os coeficientes por mínimos quadrados usando os tratamentos vistos.
    x_observado = matriz_regressao(df, df["tratamento"])
    coeficientes, _, _, _ = np.linalg.lstsq(
        x_observado.to_numpy(dtype=float),
        df["latencia_p95"].to_numpy(dtype=float),
        rcond=None,
    )

    # Cria os dois cenários contrafactuais para todas as observações.
    x_tratado = matriz_regressao(df, np.ones(len(df)))
    x_controle = matriz_regressao(df, np.zeros(len(df)))

    # Calcula as latências previstas em cada cenário.
    previsao_tratado = x_tratado.to_numpy(dtype=float) @ coeficientes
    previsao_controle = x_controle.to_numpy(dtype=float) @ coeficientes

    # A média da diferença individual prevista corresponde ao ATE estimado.
    return float(np.mean(previsao_tratado - previsao_controle))


def estimar_ipw(df: pd.DataFrame) -> float:
    """Estima o efeito por ponderação inversa da probabilidade de tratamento.

    Observações tratadas recebem peso 1/PS e observações de controle recebem
    peso 1/(1-PS). A ponderação cria uma população sintética na qual as
    covariáveis observadas ficam mais comparáveis entre os grupos.

    Args:
        df: observações com propensity score estimado.

    Returns:
        Diferença entre as médias ponderadas dos grupos, em milissegundos.
    """

    tratamento = df["tratamento"].to_numpy()
    resultado = df["latencia_p95"].to_numpy()
    ps = df["ps_estimado"].to_numpy()

    # Cada observação recebe peso somente no grupo ao qual pertence.
    pesos_tratados = tratamento / ps
    pesos_controles = (1 - tratamento) / (1 - ps)

    # A normalização pelo somatório dos pesos produz médias ponderadas.
    media_tratados = np.sum(pesos_tratados * resultado) / np.sum(pesos_tratados)
    media_controles = np.sum(pesos_controles * resultado) / np.sum(pesos_controles)

    return float(media_tratados - media_controles)


def estimar_todos(df_suporte: pd.DataFrame) -> dict[str, float]:
    """Executa os três estimadores sobre a mesma população analisada."""

    return {
        "Diferença de médias": estimar_diferenca_medias(df_suporte),
        "Regressão ajustada": estimar_regressao(df_suporte),
        "IPW": estimar_ipw(df_suporte),
    }


# ---------------------------------------------------------------------------
# 6. DIAGNÓSTICO DE BALANCEAMENTO
# ---------------------------------------------------------------------------


def media_ponderada(valores: np.ndarray, pesos: np.ndarray) -> float:
    """Calcula uma média considerando o peso atribuído a cada observação."""

    return float(np.sum(pesos * valores) / np.sum(pesos))


def variancia_ponderada(valores: np.ndarray, pesos: np.ndarray) -> float:
    """Calcula a variância ponderada usada na padronização das diferenças."""

    media = media_ponderada(valores, pesos)
    return float(np.sum(pesos * (valores - media) ** 2) / np.sum(pesos))


def diferenca_media_padronizada(
    df: pd.DataFrame, variavel: str, ponderado: bool
) -> float:
    """Calcula a diferença média padronizada (SMD) entre os grupos.

    A SMD expressa a diferença de médias em unidades de desvio-padrão conjunto.
    Valores absolutos próximos de zero indicam grupos mais semelhantes. Quando
    ``ponderado=True``, são aplicados os mesmos pesos do estimador IPW.

    Args:
        df: dados na região de suporte comum.
        variavel: nome da covariável que será comparada.
        ponderado: indica se os pesos IPW devem ser aplicados.

    Returns:
        SMD com sinal; as tabelas apresentam seu valor absoluto.
    """

    tratamento = df["tratamento"].to_numpy()
    valores = df[variavel].to_numpy(dtype=float)

    if ponderado:
        ps = df["ps_estimado"].to_numpy()
        pesos_tratados = tratamento / ps
        pesos_controles = (1 - tratamento) / (1 - ps)
    else:
        # Sem ponderação, cada observação do próprio grupo recebe peso 1.
        pesos_tratados = tratamento.astype(float)
        pesos_controles = (1 - tratamento).astype(float)

    media_tratados = media_ponderada(valores, pesos_tratados)
    media_controles = media_ponderada(valores, pesos_controles)
    variancia_tratados = variancia_ponderada(valores, pesos_tratados)
    variancia_controles = variancia_ponderada(valores, pesos_controles)

    # O denominador é o desvio-padrão combinado dos dois grupos.
    denominador = np.sqrt((variancia_tratados + variancia_controles) / 2.0)

    if denominador == 0:
        return 0.0

    return float((media_tratados - media_controles) / denominador)


# ---------------------------------------------------------------------------
# 7. BOOTSTRAP E EXECUÇÃO DE UMA REPETIÇÃO
# ---------------------------------------------------------------------------


def bootstrap(
    df_original: pd.DataFrame, semente: int, cfg: Configuracao
) -> dict[str, tuple[float, float]]:
    """Calcula intervalos de confiança percentis por bootstrap.

    Em cada reamostragem, linhas do conjunto original são sorteadas com
    reposição. O propensity score, o suporte comum e os três estimadores são
    recalculados, de modo que o intervalo incorpore a incerteza de todas essas
    etapas, e não somente da última estimação.

    Args:
        df_original: dados completos de uma repetição, antes do suporte comum.
        semente: semente da repetição, usada para criar sequência independente.
        cfg: configuração com a quantidade de reamostragens.

    Returns:
        Dicionário contendo os limites de 2,5% e 97,5% para cada método.
    """

    # O deslocamento separa a sequência do bootstrap da geração dos dados.
    rng = np.random.default_rng(semente + 1_000_000)
    valores = {metodo: [] for metodo in METODOS}
    n = len(df_original)

    for _ in range(cfg.n_bootstrap):
        # Sorteio com reposição: uma linha pode aparecer várias vezes ou nenhuma.
        indices = rng.integers(0, n, size=n)
        amostra = df_original.iloc[indices].reset_index(drop=True)

        try:
            # O propensity score e o suporte comum são reestimados em cada amostra.
            suporte = restringir_suporte(amostra, cfg)

            # Amostras sem os dois grupos ou excessivamente pequenas são inválidas.
            if suporte["tratamento"].nunique() < 2 or len(suporte) < 100:
                continue

            estimativas = estimar_todos(suporte)

            for metodo, valor in estimativas.items():
                valores[metodo].append(valor)

        # Algumas amostras podem produzir problemas numéricos na regressão.
        except (ValueError, np.linalg.LinAlgError):
            continue

    intervalos: dict[str, tuple[float, float]] = {}

    for metodo, serie in valores.items():
        # Exige pelo menos 90% das reamostragens planejadas para evitar um
        # intervalo baseado em quantidade insuficiente de resultados válidos.
        minimo_valido = int(0.90 * cfg.n_bootstrap)
        if len(serie) < minimo_valido:
            raise RuntimeError(
                f"Bootstrap insuficiente para {metodo}: "
                f"{len(serie)} amostras válidas"
            )

        # O intervalo percentil utiliza diretamente os quantis da distribuição.
        limites = np.percentile(serie, [2.5, 97.5]).astype(float)
        intervalos[metodo] = (float(limites[0]), float(limites[1]))

    return intervalos


def executar_repeticao(
    semente: int, cfg: Configuracao
) -> tuple[list[dict], list[dict], dict]:
    """Executa todas as etapas para uma única semente.

    A função gera os dados, restringe o suporte, calcula os três efeitos,
    constrói os intervalos bootstrap, avalia a cobertura e mede o balanceamento.

    Returns:
        Três objetos: resultados dos estimadores, diagnósticos de balanceamento
        e indicadores gerais do cenário.
    """

    dados = gerar_dados(semente, cfg)
    suporte = restringir_suporte(dados, cfg)
    estimativas = estimar_todos(suporte)
    intervalos = bootstrap(dados, semente, cfg)

    # Como a simulação mantém Y(0) e Y(1), o ATE de referência pode ser
    # calculado diretamente para a população total e para o suporte comum.
    ate_total = float(dados["efeito_verdadeiro"].mean())
    ate_suporte = float(suporte["efeito_verdadeiro"].mean())

    resultados: list[dict] = []

    for metodo in METODOS:
        estimativa = estimativas[metodo]
        limite_inferior, limite_superior = intervalos[metodo]

        resultados.append(
            {
                "semente": semente,
                "metodo": metodo,
                "efeito_verdadeiro_suporte_ms": ate_suporte,
                "estimativa_ms": estimativa,
                "ic95_inferior_ms": limite_inferior,
                "ic95_superior_ms": limite_superior,
                "vies_ms": estimativa - ate_suporte,
                "erro_absoluto_ms": abs(estimativa - ate_suporte),
                "cobertura_ic95": int(
                    limite_inferior <= ate_suporte <= limite_superior
                ),
            }
        )

    # O balanceamento é calculado antes e depois do IPW para cada covariável.
    balanceamento: list[dict] = []

    for variavel in ("carga", "cpu_inicial", "complexidade"):
        balanceamento.append(
            {
                "semente": semente,
                "covariavel": variavel,
                "smd_antes": diferenca_media_padronizada(
                    suporte, variavel, ponderado=False
                ),
                "smd_depois_ipw": diferenca_media_padronizada(
                    suporte, variavel, ponderado=True
                ),
            }
        )

    # Estes indicadores descrevem a composição da repetição e permitem explicar
    # por que a comparação não ajustada é enviesada.
    cenario = {
        "semente": semente,
        "n_total": len(dados),
        "n_suporte": len(suporte),
        "percentual_retido": 100.0 * len(suporte) / len(dados),
        "proporcao_tratada_total": float(dados["tratamento"].mean()),
        "proporcao_tratada_suporte": float(suporte["tratamento"].mean()),
        "ate_verdadeiro_total_ms": ate_total,
        "ate_verdadeiro_suporte_ms": ate_suporte,
        "carga_media_controle": float(
            suporte.loc[suporte["tratamento"] == 0, "carga"].mean()
        ),
        "carga_media_tratado": float(
            suporte.loc[suporte["tratamento"] == 1, "carga"].mean()
        ),
        "cpu_media_controle": float(
            suporte.loc[suporte["tratamento"] == 0, "cpu_inicial"].mean()
        ),
        "cpu_media_tratado": float(
            suporte.loc[suporte["tratamento"] == 1, "cpu_inicial"].mean()
        ),
    }

    return resultados, balanceamento, cenario


# ---------------------------------------------------------------------------
# 8. CONSOLIDAÇÃO E EXPORTAÇÃO DOS RESULTADOS
# ---------------------------------------------------------------------------


def criar_resumos(
    resultados: pd.DataFrame,
    cenarios: pd.DataFrame,
    balanceamento: pd.DataFrame,
    pasta_saida: Path,
) -> None:
    """Consolida as repetições e grava tabelas resumidas em CSV."""

    # Resume desempenho, erro e cobertura de cada estimador.
    resumo_estimadores = (
        resultados.groupby("metodo", sort=False)
        .agg(
            estimativa_media_ms=("estimativa_ms", "mean"),
            desvio_padrao_estimativas_ms=("estimativa_ms", "std"),
            vies_medio_ms=("vies_ms", "mean"),
            erro_absoluto_medio_ms=("erro_absoluto_ms", "mean"),
            cobertura_ic95_percentual=(
                "cobertura_ic95",
                lambda x: 100.0 * x.mean(),
            ),
        )
        .reindex(METODOS)
        .reset_index()
    )

    # Os percentis mostram a dispersão das estimativas entre as 20 repetições.
    resumo_estimadores["percentil_2_5_estimativas_ms"] = (
        resultados.groupby("metodo")["estimativa_ms"]
        .quantile(0.025)
        .reindex(METODOS)
        .to_numpy()
    )
    resumo_estimadores["percentil_97_5_estimativas_ms"] = (
        resultados.groupby("metodo")["estimativa_ms"]
        .quantile(0.975)
        .reindex(METODOS)
        .to_numpy()
    )

    resumo_estimadores.to_csv(
        pasta_saida / "resumo_estimadores.csv",
        index=False,
        float_format="%.4f",
    )

    # Resume as características gerais do cenário analisado.
    resumo_cenario = pd.DataFrame(
        {
            "indicador": [
                "ATE verdadeiro na população completa (ms)",
                "ATE verdadeiro na região de suporte comum (ms)",
                "Observações mantidas após suporte comum",
                "Percentual médio de observações mantidas",
                "Proporção média de janelas tratadas",
                "Carga média no grupo controle",
                "Carga média no grupo tratado",
                "CPU média no grupo controle",
                "CPU média no grupo tratado",
            ],
            "valor_medio": [
                cenarios["ate_verdadeiro_total_ms"].mean(),
                cenarios["ate_verdadeiro_suporte_ms"].mean(),
                cenarios["n_suporte"].mean(),
                cenarios["percentual_retido"].mean(),
                cenarios["proporcao_tratada_total"].mean(),
                cenarios["carga_media_controle"].mean(),
                cenarios["carga_media_tratado"].mean(),
                cenarios["cpu_media_controle"].mean(),
                cenarios["cpu_media_tratado"].mean(),
            ],
            "desvio_padrao": [
                cenarios["ate_verdadeiro_total_ms"].std(),
                cenarios["ate_verdadeiro_suporte_ms"].std(),
                cenarios["n_suporte"].std(),
                cenarios["percentual_retido"].std(),
                cenarios["proporcao_tratada_total"].std(),
                cenarios["carga_media_controle"].std(),
                cenarios["carga_media_tratado"].std(),
                cenarios["cpu_media_controle"].std(),
                cenarios["cpu_media_tratado"].std(),
            ],
        }
    )

    resumo_cenario.to_csv(
        pasta_saida / "resumo_cenario.csv",
        index=False,
        float_format="%.4f",
    )

    # Resume o balanceamento antes e depois da ponderação IPW.
    resumo_balanceamento = (
        balanceamento.groupby("covariavel", sort=False)
        .agg(
            smd_absoluto_medio_antes=(
                "smd_antes",
                lambda x: np.mean(np.abs(x)),
            ),
            smd_absoluto_medio_depois_ipw=(
                "smd_depois_ipw",
                lambda x: np.mean(np.abs(x)),
            ),
            smd_absoluto_maximo_depois_ipw=(
                "smd_depois_ipw",
                lambda x: np.max(np.abs(x)),
            ),
        )
        .reset_index()
    )

    resumo_balanceamento.to_csv(
        pasta_saida / "balanceamento_covariaveis.csv",
        index=False,
        float_format="%.4f",
    )

    criar_figuras(
        resultados,
        cenarios,
        resumo_balanceamento,
        pasta_saida,
    )


def criar_figuras(
    resultados: pd.DataFrame,
    cenarios: pd.DataFrame,
    resumo_balanceamento: pd.DataFrame,
    pasta_saida: Path,
) -> None:
    """Gera as figuras de estimativas e balanceamento usadas no artigo."""

    # Define uma fonte disponível na maioria dos ambientes Python.
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

    # A quantidade é obtida dos dados para que execuções de teste não sejam
    # rotuladas incorretamente como se contivessem as 20 repetições do artigo.
    numero_repeticoes = resultados["semente"].nunique()

    # Figura 1: distribuição das estimativas nas repetições.
    figura, eixo = plt.subplots(figsize=(8.2, 4.8))
    dados_boxplot = [
        resultados.loc[resultados["metodo"] == metodo, "estimativa_ms"]
        for metodo in METODOS
    ]
    boxplot = eixo.boxplot(
        dados_boxplot,
        patch_artist=True,
        widths=0.52,
        showmeans=True,
    )

    for caixa, metodo in zip(boxplot["boxes"], METODOS):
        caixa.set_facecolor(CORES[metodo])
        caixa.set_alpha(0.78)

    # A linha horizontal é o efeito conhecido na região de suporte comum.
    eixo.axhline(
        cenarios["ate_verdadeiro_suporte_ms"].mean(),
        color="#172B3A",
        linestyle="--",
        linewidth=1.7,
        label="Valor de referência da simulação",
    )
    eixo.set_xticks(range(1, len(METODOS) + 1), METODOS)
    eixo.set_ylabel("Efeito estimado na latência P95 (ms)")
    eixo.set_title(
        f"Distribuição das estimativas nas {numero_repeticoes} repetições"
    )
    eixo.grid(axis="y", color="#D9E1E7", linewidth=0.7)
    eixo.legend(frameon=False, loc="upper right")
    figura.tight_layout()
    figura.savefig(
        pasta_saida / "figura_estimativas.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(figura)

    # Figura 2: SMD médio antes e depois do IPW.
    figura, eixo = plt.subplots(figsize=(7.8, 4.5))
    posicoes = np.arange(len(resumo_balanceamento))
    largura = 0.34

    eixo.bar(
        posicoes - largura / 2,
        resumo_balanceamento["smd_absoluto_medio_antes"],
        largura,
        label="Antes do IPW",
        color="#A44A3F",
    )
    eixo.bar(
        posicoes + largura / 2,
        resumo_balanceamento["smd_absoluto_medio_depois_ipw"],
        largura,
        label="Depois do IPW",
        color="#2E918C",
    )

    # O limite de 0,10 é a referência prática adotada no artigo.
    eixo.axhline(
        0.10,
        color="#172B3A",
        linestyle="--",
        linewidth=1.4,
        label="Referência: 0,10",
    )

    rotulos = {
        "carga": "Carga",
        "cpu_inicial": "CPU inicial",
        "complexidade": "Complexidade",
    }
    eixo.set_xticks(
        posicoes,
        [rotulos[valor] for valor in resumo_balanceamento["covariavel"]],
    )
    eixo.set_ylabel("Diferença média padronizada absoluta")
    eixo.set_title("Balanceamento das covariáveis antes e depois do IPW")
    eixo.grid(axis="y", color="#D9E1E7", linewidth=0.7)
    eixo.legend(frameon=False)
    figura.tight_layout()
    figura.savefig(
        pasta_saida / "figura_balanceamento.png",
        dpi=220,
        bbox_inches="tight",
    )
    plt.close(figura)


def registrar_ambiente(
    cfg: Configuracao, pasta_saida: Path
) -> None:
    """Registra parâmetros, versões e características da máquina em JSON."""

    ambiente = {
        "configuracao": {
            **asdict(cfg),
            "sementes": list(cfg.sementes),
        },
        "maquina": {
            "plataforma": platform.platform(),
            "sistema": platform.system(),
            "release": platform.release(),
            "arquitetura": platform.machine(),
            "processador": platform.processor(),
            "python": sys.version,
        },
        "bibliotecas": {
            "numpy": versao_pacote("numpy"),
            "pandas": versao_pacote("pandas"),
            "matplotlib": versao_pacote("matplotlib"),
        },
        "observacao": (
            "A probabilidade de complexidade foi fixada em 0,50 porque esse "
            "parâmetro não estava explicitado na metodologia original."
        ),
    }

    with (pasta_saida / "parametros_e_ambiente.json").open(
        "w", encoding="utf-8"
    ) as arquivo:
        json.dump(ambiente, arquivo, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# 9. INTERFACE DE LINHA DE COMANDO E FUNÇÃO PRINCIPAL
# ---------------------------------------------------------------------------


def ler_argumentos() -> tuple[Configuracao, Path]:
    """Lê opções do terminal e constrói a configuração da execução.

    Sem argumentos, o programa usa a configuração completa do artigo. As
    opções existem para facilitar testes rápidos de instalação e não modificam
    os valores padrão.
    """

    parser = argparse.ArgumentParser(
        description=(
            "Simula o efeito causal do escalonamento horizontal sobre a "
            "latência P95."
        )
    )
    parser.add_argument(
        "--observacoes",
        type=int,
        default=2_000,
        help="observações por repetição (padrão: 2000)",
    )
    parser.add_argument(
        "--repeticoes",
        type=int,
        default=20,
        help="número de repetições independentes (padrão: 20)",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=500,
        help="reamostragens bootstrap por repetição (padrão: 500)",
    )
    parser.add_argument(
        "--semente-inicial",
        type=int,
        default=20_261_001,
        help="primeira semente pseudoaleatória (padrão: 20261001)",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=Path(__file__).resolve().parent / "resultados_execucao",
        help="diretório de saída (padrão: resultados_execucao)",
    )

    argumentos = parser.parse_args()

    # Validações simples evitam configurações inválidas ou sem sentido.
    if argumentos.observacoes < 100:
        parser.error("--observacoes deve ser igual ou superior a 100")
    if argumentos.repeticoes < 1:
        parser.error("--repeticoes deve ser igual ou superior a 1")
    if argumentos.bootstrap < 20:
        parser.error("--bootstrap deve ser igual ou superior a 20")

    cfg = Configuracao(
        n_observacoes=argumentos.observacoes,
        n_repeticoes=argumentos.repeticoes,
        n_bootstrap=argumentos.bootstrap,
        semente_inicial=argumentos.semente_inicial,
    )

    return cfg, argumentos.saida.resolve()


def main() -> None:
    """Coordena a execução completa e grava todos os arquivos de resultado."""

    cfg, pasta_saida = ler_argumentos()

    # Cria o diretório de resultados caso ele ainda não exista.
    pasta_saida.mkdir(parents=True, exist_ok=True)

    # As listas acumulam os resultados de todas as repetições antes da
    # conversão final para DataFrames.
    todos_resultados: list[dict] = []
    todos_balanceamentos: list[dict] = []
    todos_cenarios: list[dict] = []

    for numero, semente in enumerate(cfg.sementes, start=1):
        print(
            f"Repetição {numero:02d}/{cfg.n_repeticoes} - semente {semente}",
            flush=True,
        )

        resultados, balanceamento, cenario = executar_repeticao(semente, cfg)
        todos_resultados.extend(resultados)
        todos_balanceamentos.extend(balanceamento)
        todos_cenarios.append(cenario)

    # Converte as coleções para estruturas tabulares.
    df_resultados = pd.DataFrame(todos_resultados)
    df_balanceamento = pd.DataFrame(todos_balanceamentos)
    df_cenarios = pd.DataFrame(todos_cenarios)

    # Arquivos detalhados: uma linha por repetição, método ou covariável.
    df_resultados.to_csv(
        pasta_saida / "resultados_repeticoes.csv",
        index=False,
        float_format="%.6f",
    )
    df_balanceamento.to_csv(
        pasta_saida / "balanceamento_repeticoes.csv",
        index=False,
        float_format="%.6f",
    )
    df_cenarios.to_csv(
        pasta_saida / "cenario_repeticoes.csv",
        index=False,
        float_format="%.6f",
    )

    # Arquivos consolidados, figuras e registro do ambiente.
    criar_resumos(
        df_resultados,
        df_cenarios,
        df_balanceamento,
        pasta_saida,
    )
    registrar_ambiente(cfg, pasta_saida)

    # Exibe no terminal o principal resumo produzido pelo programa.
    print("\nExecução concluída.")
    print(
        pd.read_csv(pasta_saida / "resumo_estimadores.csv")
        .round(3)
        .to_string(index=False)
    )
    print(f"\nArquivos gravados em: {pasta_saida}")


# Esta condição executa main() apenas quando o arquivo é iniciado diretamente.
# Ela também permite importar suas funções em testes ou notebooks sem disparar
# automaticamente a simulação completa.
if __name__ == "__main__":
    main()
