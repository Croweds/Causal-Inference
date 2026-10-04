# Inferência causal aplicada ao escalonamento horizontal

Código do experimento semi-sintético apresentado no estudo **"Estimativa do
Efeito Causal do Escalonamento Horizontal sobre a Latência P95 de Aplicações em
Nuvem"**.

O programa simula uma aplicação que pode operar com uma ou duas instâncias e
compara três formas de estimar o efeito do escalonamento sobre a latência P95:

- diferença simples de médias;
- regressão linear ajustada;
- ponderação pelo inverso da probabilidade de tratamento (IPW).

O processo gerador cria deliberadamente confundimento: o escalonamento é mais
provável quando a carga e a utilização inicial de CPU estão elevadas, e essas
mesmas condições também aumentam a latência. Como os dois resultados potenciais
são conhecidos na simulação, é possível medir a capacidade de cada estimador de
recuperar o efeito causal definido previamente.

## Estrutura do repositório

```text
inferencia-causal-escalonamento/
├── main.py             # simulação, estimação, bootstrap, tabelas e figuras
├── README.md           # documentação do projeto
├── requirements.txt    # versões usadas na execução original
├── CITATION.cff        # forma sugerida de citar o código
└── .gitignore          # arquivos locais que não devem ser enviados
```

O diretório `resultados_execucao/` é criado automaticamente quando o programa é
executado.

## Requisitos

- Python 3.11 ou superior;
- NumPy;
- pandas;
- matplotlib.

O código não depende de `statsmodels`, `scikit-learn` ou `DoWhy`. A regressão
logística do propensity score é implementada diretamente com NumPy.

## Instalação no Windows, Linux ou macOS

Abra um terminal na pasta do projeto e crie um ambiente virtual:

```bash
python -m venv .venv
```

Ative o ambiente no Windows:

```powershell
.venv\Scripts\activate
```

No Linux ou macOS:

```bash
source .venv/bin/activate
```

Instale as dependências usando o mesmo interpretador que executará o programa:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### Configuração no PyCharm

1. Abra a pasta do projeto no PyCharm.
2. Acesse **File > Settings > Project > Python Interpreter**.
3. Selecione o interpretador localizado em `.venv`.
4. Abra `main.py` e escolha **Run 'main'**.

Usar `python -m pip` evita instalar as bibliotecas em um Python diferente do
interpretador configurado no projeto.

## Execução completa do artigo

Execute sem argumentos para usar 2.000 observações, 20 repetições e 500
reamostragens bootstrap:

```bash
python main.py
```

Essa é a configuração que deve ser usada para reproduzir os resultados do
artigo. A execução pode demorar porque realiza 10.000 reamostragens bootstrap e
reestima o propensity score em cada uma delas.

## Teste rápido da instalação

Antes da execução completa, é possível testar o ambiente com parâmetros
menores:

```bash
python main.py --observacoes 300 --repeticoes 2 --bootstrap 20 --saida resultados_teste
```

Esse comando verifica o funcionamento do programa, mas seus resultados não
devem ser usados no artigo.

## Parâmetros opcionais

```text
--observacoes       número de janelas em cada repetição
--repeticoes        número de repetições independentes
--bootstrap         reamostragens usadas nos intervalos de confiança
--semente-inicial   primeira semente pseudoaleatória
--saida             diretório em que os arquivos serão gravados
```

Para exibir a ajuda no terminal:

```bash
python main.py --help
```

## Arquivos produzidos

| Arquivo | Conteúdo |
| --- | --- |
| `resultados_repeticoes.csv` | estimativa, intervalo, viés, erro e cobertura de cada método |
| `resumo_estimadores.csv` | médias e medidas consolidadas dos três estimadores |
| `cenario_repeticoes.csv` | características de cada repetição simulada |
| `resumo_cenario.csv` | médias das características do cenário |
| `balanceamento_repeticoes.csv` | SMD antes e depois do IPW em cada repetição |
| `balanceamento_covariaveis.csv` | resumo do balanceamento por covariável |
| `parametros_e_ambiente.json` | parâmetros, sementes, máquina e versões |
| `figura_estimativas.png` | distribuição das estimativas nas repetições |
| `figura_balanceamento.png` | balanceamento antes e depois do IPW |

## Resultados de referência

Na execução completa realizada para o artigo, o efeito de referência na região
de suporte comum foi uma redução média de **43,76 ms**. Os resultados médios
foram:

| Método | Estimativa | Erro absoluto médio | Cobertura do IC95% |
| --- | ---: | ---: | ---: |
| Diferença de médias | −8,62 ms | 35,15 ms | 0% |
| Regressão ajustada | −43,66 ms | 0,43 ms | 100% |
| IPW | −43,73 ms | 1,10 ms | 95% |

Resultados idênticos exigem as mesmas sementes e versões das bibliotecas. Em
outras versões ou plataformas, podem ocorrer diferenças numéricas muito
pequenas decorrentes das rotinas de álgebra linear.

## Correspondência com a metodologia

- `gerar_dados`: implementa as equações de CPU, tratamento e latência P95;
- `ajustar_propensity_score`: estima a probabilidade de escalonamento;
- `restringir_suporte`: mantém propensity scores entre 0,05 e 0,95;
- `estimar_diferenca_medias`: comparação associativa sem ajuste;
- `estimar_regressao`: regressão com carga, CPU, complexidade e interação;
- `estimar_ipw`: ponderação pelo inverso da probabilidade de tratamento;
- `diferenca_media_padronizada`: diagnóstico do balanceamento;
- `bootstrap`: intervalos de confiança com reestimação de todas as etapas;
- `criar_resumos` e `criar_figuras`: geração dos resultados apresentados.

## Reprodutibilidade

As sementes padrão vão de `20261001` a `20261020`. O arquivo
`parametros_e_ambiente.json` registra automaticamente a configuração usada, as
versões das bibliotecas e as características da máquina. Para preservar a
reprodutibilidade, mantenha esse arquivo junto aos resultados de cada execução.

## Publicação no GitHub

Depois de criar um repositório vazio no GitHub, execute na pasta do projeto:

```bash
git init
git add .
git commit -m "Adiciona experimento de inferência causal"
git branch -M main
git remote add origin URL_DO_REPOSITORIO
git push -u origin main
```

Substitua `URL_DO_REPOSITORIO` pela URL exibida pelo GitHub. Antes de tornar o
repositório público, defina a licença de uso desejada.

## Autor

Rolf Veiga.
