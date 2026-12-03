# Uma amostra de 1% da RAIS protege? Canaã dos Carajás, 2025

Reprodução de Rocher, Hendrickx e de Montjoye, *Estimating the success of re-identifications in incomplete datasets using generative models* (Nature Communications 10, 3069, 2019), com uma base brasileira no lugar do ADULT.

| Arquivo | O que é |
|---|---|
| `preparar_dados.py` | baixa a RAIS 2025 do FTP do MTE e recorta o município |
| `copula.py` | o método: marginais, Σ, q(x), ξ, κ e população sintética |
| `reidentificacao_rais.ipynb` | o experimento, já executado |
| `figuras/`, `resultados/` | o que o notebook gera |

Para rodar: `pip install -r requirements.txt`, `python preparar_dados.py` e depois executar o notebook (uns 30 min numa máquina de 10 núcleos, quase tudo na Parte C). A pasta `dados/bruto/` guarda o arquivo da região Norte inteiro (1,7 GB) e pode ser apagada depois do recorte.

## A base

Usamos a RAIS (Relação Anual de Informações Sociais) de 2025, nos microdados públicos de vínculos que o Ministério do Trabalho disponibiliza no PDET. Escolhemos ela por três motivos.

1. É pública e tem um registro por vínculo de emprego, sem nome e sem CPF.
2. Os atributos são do tipo que alguém sabe de outra pessoa sem esforço: idade, sexo, raça, escolaridade, profissão, se a empresa é grande ou pequena, há quanto tempo a pessoa trabalha lá.
3. No mesmo registro vêm coisas que ninguém quer ver circulando: o salário de cada mês e a causa e a duração dos afastamentos do ano (acidente de trabalho, doença, licença-maternidade).

O recorte é Canaã dos Carajás (PA), com os vínculos ativos em 31/12/2025. São 36.417 vínculos, quase o tamanho do ADULT (32.561), o que deixa a comparação com a aula direta. Canaã é uma cidade de mineração em volta da mina S11D, cresceu muito na última década e tem o emprego formal concentrado em poucos empregadores grandes. Esse último detalhe acabou importando para o modelo, como mostra a Parte D.

Uma ressalva: a unidade da RAIS é o vínculo, não a pessoa. Quem tem dois empregos aparece duas vezes, e sem identificador não dá para juntar os registros. A "população" aqui é a de vínculos.

## Quase-identificador

São sete atributos: idade, sexo, raça/cor, escolaridade, grupo ocupacional (os dois primeiros dígitos da CBO), tamanho do estabelecimento (faixas da RAIS) e anos de casa. Pensamos num colega de trabalho ou num vizinho. Com esses sete, 49,8% dos vínculos são únicos na população, perto dos 53,7% do ADULT na aula.

## Método

O método segue o artigo:

- As marginais saem da amostra. Para os ordinais a família é escolhida por BIC entre categórica, binomial negativa e logarítmica, e para os nominais a marginal é categórica com ordem sorteada.
- Cada σᵢⱼ é o valor em que a informação mútua ajustada (eq. 10) de uma amostra simulada do modelo, do mesmo tamanho da amostra real, iguala a da amostra real (eq. 8). Depois vem a projeção na matriz de correlação PSD mais próxima (eq. 9).
- q(x) é calculado por Genz-Bretz no hiperretângulo de x.
- A unicidade da população vem de uma população sintética.

Há três diferenças em relação ao artigo:

- **Esperança da AMI.** Calculamos a exata, em vez de estimá-la por permutações.
- **Sinal de σ.** Para pares de ordinais ele vem da correlação de Spearman. No artigo σ fica em [0, 1], e isso não deixaria escolaridade cair com a idade, como acontece aqui.
- **Média sobre ordens.** O q é a média de 8 ajustes com ordens sorteadas diferentes, como na aula.

O primeiro teste comparou a AMI da amostra com a informação mútua exata do modelo, sem simular. Com 364 registros, isso subestimava muito a dependência entre atributos de muitas categorias e superestimava a unicidade. Simular Y do mesmo tamanho da amostra, como diz a eq. 8, resolve boa parte do problema.

## Resultados

**Parte A.** Na amostra de 1% (364 registros), 98,4% são únicos. Na população são 49,8%. Dos únicos na amostra, só 51,1% são únicos de fato. A regra "achei um registro igual, então é ele" erra metade das vezes, que é o argumento de quem publica.

**Parte B.** A estimativa da unicidade da população usando só a amostra:

| | únicos |
|---|---|
| verdade (população) | 49,8% |
| amostra | 98,4% |
| atributos independentes | 71,1% |
| cópula, só com a amostra | 48,9% |

Repetindo com amostras independentes, o erro absoluto médio fica assim:

| fração | registros | MAE cópula | MAE independentes |
|---|---|---|---|
| 100% | 36.417 | 0,026 ± 0,005 | 0,214 |
| 10% | 3.642 | 0,039 ± 0,011 | 0,214 |
| 5% | 1.821 | 0,037 ± 0,012 | 0,211 |
| 1% | 364 | 0,043 ± 0,031 | 0,217 |
| 0,5% | 182 | 0,046 ± 0,023 | 0,200 |

O artigo reporta 0,027 para o ADULT a 1% e 0,041 na média das cinco bases. Ficamos na mesma faixa.

Em 30 populações montadas com subconjuntos de 11 atributos (como na Figura 1a do artigo), o MAE sobe para 0,084 ± 0,083. O erro grande se concentra nos subconjuntos em que setor, grupo ocupacional e tamanho do estabelecimento entram juntos (`figuras/populacoes.png`).

**Parte C.** Os resultados abaixo são a média de 5 amostras de 1%, e ξ̂ foi avaliado em 1.000 registros fora da amostra.

| | Canaã | artigo | aula (ADULT) |
|---|---|---|---|
| AUC de ξ̂ para prever quem é único | 0,80 ± 0,03 | 0,84 a 0,97 | 0,855 |
| falsos acima de ξ̂ = 0,95 | 23,7% | 6,67% | 23% |
| Brier, cópula / melhor estimador uniforme | 0,246 / 0,250 | 39% menor | – |

Ordenar, o modelo ordena: a AUC é de 0,80. Mas ele é otimista, e o Brier quase não melhora em relação a dar a todo mundo a unicidade média. Na amostra publicada, a calibração de κ̂ ficou assim:

| κ̂ | registros | κ̂ médio | κ real médio |
|---|---|---|---|
| abaixo de 0,5 | 257 | 0,33 | 0,26 |
| 0,5 a 0,8 | 314 | 0,65 | 0,42 |
| 0,8 a 0,95 | 377 | 0,89 | 0,65 |
| 0,95 ou mais | 872 | 0,99 | 0,83 |

Para o atacante, o que conta é que quase metade dos registros publicados (174 de 364, em média) sai com κ̂ ≥ 0,95. Desses, 72% são únicos na população, contra 50% da regra "único na amostra". O modelo não acerta o número, mas separa bem os casos em que vale a pena confiar.

No ataque, o registro escolhido tem 45 anos, sexo masculino, raça parda, ensino médio completo, trabalha na indústria extrativa ou construção, num estabelecimento de até 4 empregados, e tem 7 anos de casa. Ele é o único registro compatível na amostra, e o modelo dá κ̂ = 1,00 usando só a amostra. Na população ele também é o único. O registro diz que a pessoa é pedreiro e ficou os 365 dias do ano afastada por doença, sem remuneração. Dos 13 registros publicados com algum afastamento, 11 têm κ̂ ≥ 0,95, e 10 desses são de fato únicos.

**Parte D.** Os atributos entram um a um. A cópula acompanha a verdade até o sétimo atributo, com cerca de 2 pontos de diferença no máximo. A partir do setor ela se descola, e com a CBO de 4 dígitos chega a estimar 89% contra 70% reais. Ajustada na população inteira, ela erra igual, então o problema não é o tamanho da amostra. A explicação mais provável é que setor, tamanho e ocupação detalhada formam praticamente a impressão digital do empregador: em Canaã, poucas empresas grandes concentram combinações inteiras desses três atributos. Uma única normal latente, com a ordem dos nominais sorteada, não reproduz uma dependência quase funcional como essa. O resultado são valores de σ perto de 1 que espalham massa por combinações que não existem. O modelo independente erra muito mais, chegando a 100% de únicos.

## O que isso diz sobre o risco

Publicar só 1% não dá a proteção que parece. Usando apenas a amostra, um atacante consegue apontar perto de metade dos registros como reidentificações quase certas, e acerta em 7 de cada 10. Isso com sete atributos que um colega conhece. Quanto mais o atacante sabe sobre o emprego, mais únicos aparecem. Nessa faixa o modelo erra para cima, e o resultado é um atacante otimista demais, não uma base mais segura.

Tem um agravante: a RAIS não é publicada como amostra. Os microdados públicos trazem 100% dos vínculos formais do país. O argumento de que "o registro pode ser de outra pessoa" nem se aplica. Quem é único nesses sete atributos é reidentificado com certeza, e isso vale para metade dos trabalhadores formais de Canaã, ou 70% com setor e ocupação exata. Junto vêm salário mensal e afastamento por doença ou acidente, que são dados de saúde e, pela LGPD, dados sensíveis. Para ser publicável como anônima, a base precisaria no mínimo de faixas de idade e de tempo de emprego, CBO agregada em municípios pequenos e a causa de afastamento fora do arquivo aberto, num ambiente de acesso restrito. É o tipo de corte que o INEP passou a aplicar aos microdados do ENEM.

## Referências

- Rocher, L.; Hendrickx, J. M.; de Montjoye, Y.-A. Estimating the success of re-identifications in incomplete datasets using generative models. *Nature Communications* 10, 3069, 2019.
- Vinh, N. X.; Epps, J.; Bailey, J. Information theoretic measures for clusterings comparison. *JMLR* 11, 2837–2854, 2010.
- Higham, N. Computing the nearest correlation matrix. *IMA Journal of Numerical Analysis* 22, 329–343, 2002.
- Genz, A.; Bretz, F. *Computation of Multivariate Normal and t Probabilities*. Springer, 2009.
- Ministério do Trabalho e Emprego. Microdados RAIS 2025. ftp://ftp.mtps.gov.br/pdet/microdados/RAIS/2025/
