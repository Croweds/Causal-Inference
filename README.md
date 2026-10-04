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

## Execução completa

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

Rolf Veiga.
