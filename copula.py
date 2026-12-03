"""Cópula gaussiana para unicidade e correção (Rocher, Hendrickx e de Montjoye, 2019).

Notação do artigo:
  q(x)  probabilidade que o modelo dá à combinação x           (eq. 6, 17-19)
  ξ(x)  chance de x ser único numa população de n pessoas      (eq. 2, 23)
  κ(x)  chance de um registro igual a x ser a pessoa procurada  (eq. 4, 29)
  Ξ     unicidade da população                                  (eq. 11-16)

Cada atributo é uma coluna de inteiros. Atributos ordinais guardam o valor
(idade em anos, faixa de escolaridade...) e têm um limite inferior conhecido;
atributos nominais são só códigos, e a ordem deles no eixo latente é sorteada.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats
from sklearn.metrics import adjusted_mutual_info_score

Z_MAX = 8.5  # Φ(±8,5) já é 1 - 1e-17; serve de "infinito" nas integrais


# ---------------------------------------------------------------- marginais
@dataclass
class Marginal:
    """Distribuição discreta de um atributo, com as fronteiras no eixo latente.

    `cortes` tem K+1 fronteiras em z (de -Z_MAX a +Z_MAX). A categoria de
    posição k ocupa (cortes[k], cortes[k+1]]. `posicao` leva um valor do
    atributo à sua posição; valores sem massa no modelo levam a -1.
    """
    familia: str
    valores: np.ndarray       # valor do atributo em cada posição
    probs: np.ndarray
    cortes: np.ndarray
    bic: dict

    def posicao(self, x: np.ndarray) -> np.ndarray:
        idx = np.searchsorted(self.valores, x)
        idx = np.clip(idx, 0, len(self.valores) - 1)
        ok = self.valores[idx] == x
        pos = np.where(ok, self._ordem[idx], -1)
        return pos

    def faixa(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Limites (inferior, superior) em z para cada valor de x."""
        p = self.posicao(x)
        lo = np.where(p >= 0, self.cortes[np.maximum(p, 0)], 0.0)
        hi = np.where(p >= 0, self.cortes[np.maximum(p, 0) + 1], 0.0)
        return lo, hi

    def categoria(self, z: np.ndarray) -> np.ndarray:
        """Inverso: em que categoria cai cada coordenada latente."""
        p = np.searchsorted(self.cortes, z, side="left") - 1
        p = np.clip(p, 0, len(self.probs) - 1)
        return self._valor_na_posicao[p]

    def __post_init__(self):
        # valores ficam ordenados (para busca); a posição no eixo latente pode
        # ser outra (ordem sorteada, nos nominais)
        self._ordem = np.arange(len(self.valores))
        self._valor_na_posicao = self.valores.copy()


def _cortes(probs: np.ndarray) -> np.ndarray:
    F = np.concatenate([[0.0], np.cumsum(probs)])
    F = np.clip(F / F[-1], 0.0, 1.0)
    return np.clip(stats.norm.ppf(F), -Z_MAX, Z_MAX)


def _loglik_categorica(contagens: np.ndarray) -> float:
    c = contagens[contagens > 0]
    return float(np.sum(c * np.log(c / c.sum())))


def ajusta_marginal(x: np.ndarray, ordinal: bool, minimo: int | None,
                    rng: np.random.Generator, cauda: float = 1e-6) -> Marginal:
    """Marginal de um atributo a partir da amostra.

    Nominal: categórica (estimador plug-in), ordem sorteada.
    Ordinal: categórica, binomial negativa ou logarítmica, escolhida por BIC
    (eq. 7). As de contagem são ajustadas em x - minimo (binomial negativa,
    suporte 0, 1, ...) ou x - minimo + 1 (logarítmica, suporte 1, 2, ...) e dão
    massa a valores que não apareceram na amostra.
    """
    x = np.asarray(x)
    n = len(x)
    vals, cont = np.unique(x, return_counts=True)
    bic = {"categorica": -2 * _loglik_categorica(cont) + (len(vals) - 1) * np.log(n)}

    if not ordinal:
        m = Marginal("categorica", vals, cont / n, None, bic)
        perm = rng.permutation(len(vals))       # posição de cada valor
        m._ordem = perm
        m._valor_na_posicao = np.empty_like(vals)
        m._valor_na_posicao[perm] = vals
        m.probs = (cont / n)[np.argsort(perm)]   # probs na ordem latente
        m.cortes = _cortes(m.probs)
        return m

    k = x - minimo                                # 0, 1, 2, ...
    candidatos = {"categorica": (vals, cont / n)}

    # binomial negativa por máxima verossimilhança
    media, var = k.mean(), k.var()
    if var > media > 0:
        def nll_nb(t):
            r, p = np.exp(t[0]), special.expit(t[1])
            return -stats.nbinom.logpmf(k, r, p).sum()
        r0 = media ** 2 / (var - media)
        t0 = [np.log(r0), special.logit(r0 / (r0 + media))]
        res = optimize.minimize(nll_nb, t0, method="Nelder-Mead",
                                options={"xatol": 1e-6, "fatol": 1e-6, "maxiter": 4000})
        r, p = np.exp(res.x[0]), special.expit(res.x[1])
        bic["binomial_negativa"] = 2 * res.fun + 2 * np.log(n)
        topo = int(stats.nbinom.ppf(1 - cauda, r, p))
        suporte = np.arange(0, max(topo, k.max()) + 1)
        pm = stats.nbinom.pmf(suporte, r, p)
        candidatos["binomial_negativa"] = (suporte + minimo, pm / pm.sum())

    # logarítmica (série logarítmica) em k + 1
    k1 = k + 1
    if k1.mean() > 1:
        res = optimize.minimize_scalar(lambda p: -stats.logser.logpmf(k1, p).sum(),
                                       bounds=(1e-9, 1 - 1e-9), method="bounded")
        p = res.x
        bic["logaritmica"] = 2 * res.fun + 1 * np.log(n)
        topo = int(stats.logser.ppf(1 - cauda, p))
        suporte = np.arange(1, max(topo, k1.max()) + 1)
        pm = stats.logser.pmf(suporte, p)
        candidatos["logaritmica"] = (suporte - 1 + minimo, pm / pm.sum())

    familia = min(bic, key=bic.get)
    v, pr = candidatos[familia]
    return Marginal(familia, np.asarray(v), np.asarray(pr), _cortes(pr), bic)


# -------------------------------------------- dependência (informação mútua)
def ami(a, b) -> float:
    """Informação mútua ajustada ao acaso, normalizada pelo máximo das entropias
    (eq. 10; Vinh, Epps e Bailey, 2010). A esperança sob independência é a
    exata do modelo de permutação, a mesma que as permutações do artigo estimam.
    """
    return float(adjusted_mutual_info_score(a, b, average_method="max"))


def ajusta_rho(ma: Marginal, mb: Marginal, xa, xb, sinal: float,
               rng: np.random.Generator, reps: int = 10) -> float:
    """σ_ij em [0, 1) pela eq. 8: a AMI de uma amostra Y simulada do modelo
    bivariado, do mesmo tamanho que a amostra real, tem de bater com a AMI da
    amostra real.

    Simular Y com o tamanho de D é o que faz o método funcionar com poucos
    registros: o viés da informação mútua em amostra pequena aparece dos dois
    lados e se cancela. As normais são sorteadas uma vez (números aleatórios
    comuns), o que deixa a AMI simulada monótona em σ e permite bisseção.

    Para pares de atributos ordinais o sinal vem da correlação de Spearman na
    amostra. Com algum nominal a ordem é sorteada, o sinal não quer dizer nada
    e σ fica em [0, 1], como no artigo.
    """
    n = len(xa)
    alvo = ami(xa, xb)
    if alvo <= 0:
        return 0.0
    Z1 = rng.standard_normal((reps, n))
    E = rng.standard_normal((reps, n))

    def ami_modelo(r):
        Z2 = r * Z1 + np.sqrt(1 - r * r) * E
        A = np.searchsorted(ma.cortes, Z1)
        B = np.searchsorted(mb.cortes, Z2)
        return np.mean([ami(A[k], B[k]) for k in range(reps)])

    lo, hi = 0.0, 0.995
    if ami_modelo(hi) <= alvo:
        return sinal * hi
    for _ in range(14):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if ami_modelo(m) < alvo else (lo, m)
    return sinal * (lo + hi) / 2


def correlacao_mais_proxima(S: np.ndarray, iters: int = 200) -> np.ndarray:
    """Projeção na matriz de correlação semidefinida positiva mais próxima.

    É a eq. 9 com diagonal unitária: projeções alternadas de Higham (2002).
    """
    Y, dS = S.copy(), np.zeros_like(S)
    for _ in range(iters):
        R = Y - dS
        w, V = np.linalg.eigh((R + R.T) / 2)
        X = (V * np.clip(w, 1e-8, None)) @ V.T
        dS = X - R
        Y_ant, Y = Y, X.copy()
        np.fill_diagonal(Y, 1.0)
        if np.linalg.norm(Y - Y_ant) < 1e-10:
            break
    return Y


# ------------------------------------------------------------------ modelo
@dataclass
class Copula:
    colunas: list[str]
    marginais: list[Marginal]
    Sigma: np.ndarray

    @property
    def d(self):
        return len(self.colunas)

    def faixas(self, X: np.ndarray):
        lo = np.empty(X.shape, float)
        hi = np.empty(X.shape, float)
        for j, m in enumerate(self.marginais):
            lo[:, j], hi[:, j] = m.faixa(X[:, j])
        fora = np.zeros(len(X), bool)
        for j, m in enumerate(self.marginais):
            fora |= m.posicao(X[:, j]) < 0
        return lo, hi, fora

    def q(self, X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """q(x | Σ, Ψ): massa da normal no hiperretângulo de x (eq. 17-19).

        Integração quase-Monte Carlo de Genz e Bretz (é o que o scipy usa por
        baixo de multivariate_normal.cdf). A tolerância é relativa porque q
        costuma ser da ordem de 1e-5 ou menor.
        """
        lo, hi, fora = self.faixas(X)
        out = np.zeros(len(X))
        for i in range(len(X)):
            if fora[i]:
                continue  # combinação sem massa no modelo: q = 0
            out[i] = stats.multivariate_normal.cdf(
                hi[i], mean=np.zeros(self.d), cov=self.Sigma, allow_singular=True,
                lower_limit=lo[i], maxpts=100_000 * self.d, abseps=1e-13, releps=1e-3,
                rng=np.random.default_rng(rng.integers(2**32)))
        return np.clip(out, 0.0, 1.0)

    def sorteia(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """População sintética: Z ~ N(0, Σ) e cada coordenada vira categoria."""
        L = np.linalg.cholesky(self.Sigma + 1e-10 * np.eye(self.d))
        Z = rng.standard_normal((n, self.d)) @ L.T
        return np.column_stack([m.categoria(Z[:, j]) for j, m in enumerate(self.marginais)])


def ajusta_copula(amostra, colunas, ordinais: dict, rng, independente=False,
                  reps=None) -> Copula:
    """Ajusta marginais e Σ só com a amostra.

    `ordinais` mapeia coluna -> limite inferior (as ausentes são nominais).
    """
    X = amostra[colunas].to_numpy()
    margs = [ajusta_marginal(X[:, j], c in ordinais, ordinais.get(c), rng)
             for j, c in enumerate(colunas)]
    d = len(colunas)
    S = np.eye(d)
    if reps is None:  # amostras grandes já dão uma AMI estável com poucas réplicas
        reps = int(np.clip(4000 // len(X), 2, 10))
    if not independente:
        for i in range(d):
            for j in range(i + 1, d):
                sinal = 1.0
                if colunas[i] in ordinais and colunas[j] in ordinais:
                    r = stats.spearmanr(X[:, i], X[:, j]).statistic
                    sinal = -1.0 if (np.isfinite(r) and r < 0) else 1.0
                S[i, j] = S[j, i] = ajusta_rho(margs[i], margs[j], X[:, i], X[:, j],
                                               sinal, rng, reps)
        S = correlacao_mais_proxima(S)
    return Copula(list(colunas), margs, S)


# --------------------------------------------- unicidade e correção (ξ, κ)
def xi(q, n):
    """ξ = (1 - q)^(n-1), eq. 2."""
    return np.exp((n - 1) * np.log1p(-np.minimum(q, 1 - 1e-15)))


def kappa(q, n):
    """κ = [1 - (1 - q)^n] / (n q), eq. 27; tende a 1 quando q → 0."""
    q = np.asarray(q, float)
    out = np.ones_like(q)
    m = q > 0
    out[m] = -np.expm1(n * np.log1p(-np.minimum(q[m], 1 - 1e-15))) / (n * q[m])
    return out


def unicidade(X: np.ndarray) -> float:
    """Fração de linhas cuja combinação aparece uma vez só (eq. 16)."""
    _, inv, cont = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    return float(np.mean(cont[inv.ravel()] == 1))


def tamanho_classe(pop: np.ndarray, X: np.ndarray) -> np.ndarray:
    """Quantas pessoas da população têm a combinação de cada linha de X."""
    chaves, cont = np.unique(pop, axis=0, return_counts=True)
    tab = {tuple(k): c for k, c in zip(chaves.tolist(), cont)}
    return np.array([tab.get(tuple(r), 0) for r in X.tolist()])


# ------------------------------------------------- q em paralelo, várias ordens
def _q_bloco(args):
    copulas, X, semente = args
    rng = np.random.default_rng(semente)
    return np.mean([c.q(X, rng) for c in copulas], axis=0)


def q_medio(copulas: list[Copula], X: np.ndarray, semente: int = 0,
            processos: int | None = None) -> np.ndarray:
    """q(x) médio sobre ajustes com ordens sorteadas diferentes dos nominais.

    O artigo sorteia a ordem dos nominais; a média sobre algumas ordens tira a
    dependência do resultado em um sorteio só (é o que a aula faz com 8 ordens).
    """
    from concurrent.futures import ProcessPoolExecutor
    import os
    processos = processos or os.cpu_count()
    blocos = np.array_split(np.arange(len(X)), processos * 4)
    tarefas = [(copulas, X[b], semente + i) for i, b in enumerate(blocos) if len(b)]
    with ProcessPoolExecutor(processos) as ex:
        partes = list(ex.map(_q_bloco, tarefas))
    return np.concatenate(partes)
