
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.signal import savgol_filter, detrend
from scipy.spatial import cKDTree
from scipy.stats import linregress, t


# ============================================================
# 1. PARÂMETROS GERAIS
# ============================================================

ARQUIVO = "dados1.csv"

JANELA_SAVGOL = 11
ORDEM_SAVGOL = 3

W_THEILER = 30
KMAX = 100

# Região linear escolhida a partir das análises anteriores
T_INICIO = 0.152542
T_FIM = 0.661017

# Parâmetros para busca de regiões lineares candidatas
MIN_PONTOS = 25
MAX_PONTOS = 45

# Parâmetros das análises de sensibilidade
THEILER_TESTES = [15, 20, 26, 30, 40]

JANELAS_TESTE = [7, 9, 11, 13, 15, 17, 19, 21]

# Autocorrelação
MAX_LAG = 1000


# ============================================================
# 2. LEITURA E VALIDAÇÃO DOS DADOS
# ============================================================

def carregar_dados(arquivo):

    df = pd.read_csv(arquivo)

    theta1 = df["alpha"].to_numpy(dtype=float)
    theta2 = df["beta"].to_numpy(dtype=float)
    tempo = df["tempo"].to_numpy(dtype=float)

    if not (
        np.all(np.isfinite(tempo))
        and np.all(np.isfinite(theta1))
        and np.all(np.isfinite(theta2))
    ):
        raise ValueError("Existem valores inválidos nos dados.")

    intervalos = np.diff(tempo)

    if np.any(intervalos <= 0):
        raise ValueError(
            "Os timestamps devem ser estritamente crescentes."
        )

    dt = np.mean(intervalos)

    desvio = np.std(intervalos)
    cv = desvio / dt * 100

    print("\n========== ANÁLISE TEMPORAL ==========")

    print(f"Número de amostras: {len(tempo)}")
    print(f"Intervalo médio: {dt:.6f} s")
    print(f"Desvio padrão: {desvio:.8f} s")
    print(f"Coeficiente de variação: {cv:.4f}%")
    print(f"Frequência média: {1/dt:.4f} Hz")

    return tempo, theta1, theta2, dt


# ============================================================
# 3. CONSTRUÇÃO DO ESPAÇO DE FASE
# ============================================================

def construir_espaco_fase(
    theta1,
    theta2,
    dt,
    janela=11,
    ordem=3
):

    if janela % 2 == 0:
        raise ValueError("A janela Savitzky-Golay deve ser ímpar.")

    if janela <= ordem:
        raise ValueError("A janela deve ser maior que a ordem.")

    if janela > len(theta1):
        raise ValueError("Janela maior que o número de amostras.")

    # Desembrulhamento dos ângulos
    theta1_unwrap = np.unwrap(theta1)
    theta2_unwrap = np.unwrap(theta2)

    # Cálculo das velocidades angulares
    omega1 = savgol_filter(
        theta1_unwrap,
        window_length=janela,
        polyorder=ordem,
        deriv=1,
        delta=dt
    )

    omega2 = savgol_filter(
        theta2_unwrap,
        window_length=janela,
        polyorder=ordem,
        deriv=1,
        delta=dt
    )

    # Quadrivetor do espaço de fase
    X = np.column_stack((
        theta1_unwrap,
        theta2_unwrap,
        omega1,
        omega2
    ))

    return X, theta1_unwrap, theta2_unwrap, omega1, omega2


# ============================================================
# 4. MÉTODO DE ROSENSTEIN
# ============================================================

def calcular_rosenstein(X, dt, W=30, kmax=100):

    # Normalização das coordenadas
    media = np.mean(X, axis=0)
    escala = np.std(X, axis=0)

    if np.any(escala == 0):
        raise ValueError(
            "Uma das coordenadas possui desvio padrão zero."
        )

    X_norm = (X - media) / escala

    N = len(X_norm)

    if N <= kmax + W + 1:
        raise ValueError(
            "Poucos dados para os parâmetros escolhidos."
        )

    # Só usamos pontos com kmax passos futuros
    M = N - kmax

    pontos = X_norm[:M]

    arvore = cKDTree(pontos)

    # Busca dos vizinhos mais próximos
    k_busca = min(16, M)

    while True:

        _, candidatos = arvore.query(
            pontos,
            k=k_busca
        )

        if candidatos.ndim == 1:
            candidatos = candidatos[:, None]

        indices = np.arange(M)[:, None]

        # Exclusão temporal de Theiler
        validos = np.abs(candidatos - indices) > W

        encontrados = np.any(validos, axis=1)

        if np.all(encontrados):
            break

        if k_busca == M:
            raise ValueError(
                "Não foi possível encontrar vizinhos válidos."
            )

        k_busca = min(2 * k_busca, M)

    # Selecionar o primeiro vizinho válido
    posicoes = np.argmax(validos, axis=1)

    vizinhos = candidatos[
        np.arange(M),
        posicoes
    ]

    # Evolução das distâncias
    divergencia = []

    for k in range(kmax):

        diferencas = (
            X_norm[np.arange(M) + k]
            - X_norm[vizinhos + k]
        )

        distancias = np.linalg.norm(
            diferencas,
            axis=1
        )

        distancias = np.maximum(
            distancias,
            1e-15
        )

        divergencia.append(
            np.mean(np.log(distancias))
        )

    divergencia = np.array(divergencia)

    tempo_rosenstein = np.arange(kmax) * dt

    return tempo_rosenstein, divergencia


# ============================================================
# 5. AJUSTE LINEAR E INCERTEZA
# ============================================================

def ajustar_regiao(
    tempo,
    divergencia,
    t_inicio,
    t_fim
):

    mascara = (
        (tempo >= t_inicio)
        & (tempo <= t_fim)
    )

    x = tempo[mascara]
    y = divergencia[mascara]

    if len(x) < 3:
        raise ValueError(
            "Poucos pontos na região escolhida para o ajuste."
        )

    resultado = linregress(x, y)

    lyapunov = resultado.slope
    erro_padrao = resultado.stderr
    r2 = resultado.rvalue**2

    # Intervalo de confiança de 95% para a inclinação
    graus_liberdade = len(x) - 2

    valor_t = t.ppf(
        0.975,
        graus_liberdade
    )

    margem = valor_t * erro_padrao

    limite_inferior = lyapunov - margem
    limite_superior = lyapunov + margem

    return {
        "inicio": x[0],
        "fim": x[-1],
        "duracao": x[-1] - x[0],
        "lyapunov": lyapunov,
        "erro_padrao": erro_padrao,
        "IC_inferior": limite_inferior,
        "IC_superior": limite_superior,
        "R2": r2,
        "pontos": len(x),
        "x": x,
        "y": y
    }


# ============================================================
# 6. BUSCA DE REGIÕES LINEARES CANDIDATAS
# ============================================================

def buscar_regioes_lineares(
    tempo,
    divergencia,
    min_pontos=25,
    max_pontos=45
):

    resultados = []

    for tamanho in range(
        min_pontos,
        max_pontos + 1
    ):

        for inicio in range(
            3,
            len(divergencia) - tamanho + 1
        ):

            fim = inicio + tamanho

            x = tempo[inicio:fim]
            y = divergencia[inicio:fim]

            resultado = linregress(x, y)

            if resultado.slope <= 0:
                continue

            resultados.append({
                "inicio": x[0],
                "fim": x[-1],
                "duracao": x[-1] - x[0],
                "lyapunov": resultado.slope,
                "R2": resultado.rvalue**2,
                "pontos": tamanho
            })

    tabela = pd.DataFrame(resultados)

    if tabela.empty:
        return tabela

    tabela = tabela.sort_values(
        by="R2",
        ascending=False
    )

    return tabela


# ============================================================
# 7. AUTOCORRELAÇÃO
# ============================================================

def calcular_autocorrelacao(
    sinal,
    max_lag=1000
):

    sinal = np.asarray(sinal, dtype=float)

    sinal = sinal - np.mean(sinal)

    N = len(sinal)

    if max_lag >= N:
        raise ValueError(
            "max_lag deve ser menor que o número de amostras."
        )

    variancia = np.dot(sinal, sinal)

    if variancia == 0:
        raise ValueError(
            "Não é possível calcular a autocorrelação "
            "de um sinal constante."
        )

    # Correlação completa
    correlacao = np.correlate(
        sinal,
        sinal,
        mode="full"
    )[N-1:]

    # CORREÇÃO:
    # manter somente os atrasos de 0 até max_lag
    correlacao = correlacao[:max_lag + 1]

    # Número de pares disponíveis em cada atraso
    numero_pares = np.arange(
        N,
        N - max_lag - 1,
        -1
    )

    # Correção pelo número de pares
    correlacao = correlacao / numero_pares

    # Normalização
    correlacao = correlacao / correlacao[0]

    return correlacao


def metricas_autocorrelacao(
    correlacao,
    dt
):

    # Primeiro cruzamento por zero
    cruzamento_zero = np.where(
        correlacao <= 0
    )[0]

    lag_zero = (
        cruzamento_zero[0]
        if len(cruzamento_zero) > 0
        else np.nan
    )

    # Primeiro cruzamento de 1/e
    cruzamento_decay = np.where(
        correlacao <= 1 / np.e
    )[0]

    lag_decay = (
        cruzamento_decay[0]
        if len(cruzamento_decay) > 0
        else np.nan
    )

    return {
        "lag_zero": lag_zero,
        "tempo_zero": lag_zero * dt,
        "lag_decay": lag_decay,
        "tempo_decay": lag_decay * dt
    }


# ============================================================
# 8. EXECUÇÃO PRINCIPAL
# ============================================================

tempo, theta1, theta2, dt = carregar_dados(ARQUIVO)

X, theta1_unwrap, theta2_unwrap, omega1, omega2 = (
    construir_espaco_fase(
        theta1,
        theta2,
        dt,
        janela=JANELA_SAVGOL,
        ordem=ORDEM_SAVGOL
    )
)

print("\n========== ESPAÇO DE FASE ==========")
print(f"Dimensões do quadrivetor: {X.shape}")


# ============================================================
# 9. ROSENSTEIN PRINCIPAL
# ============================================================

tempo_rosenstein, divergencia = calcular_rosenstein(
    X,
    dt,
    W=W_THEILER,
    kmax=KMAX
)

plt.figure(figsize=(9, 5))

plt.plot(
    tempo_rosenstein,
    divergencia,
    label="Divergência média"
)

plt.xlabel("Tempo (s)")
plt.ylabel("Média de ln(distância)")
plt.title("Método de Rosenstein")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 10. BUSCA DE REGIÕES LINEARES
# ============================================================

tabela = buscar_regioes_lineares(
    tempo_rosenstein,
    divergencia,
    min_pontos=MIN_PONTOS,
    max_pontos=MAX_PONTOS
)

print("\n========== MELHORES REGIÕES LINEARES ==========")

if not tabela.empty:
    print(
        tabela.head(20).to_string(index=False)
    )
else:
    print("Nenhuma região linear candidata encontrada.")


# Gráfico das três melhores regiões
plt.figure(figsize=(10, 6))

plt.plot(
    tempo_rosenstein,
    divergencia,
    label="Divergência média"
)

for _, linha in tabela.head(3).iterrows():

    mascara = (
        (tempo_rosenstein >= linha["inicio"])
        & (tempo_rosenstein <= linha["fim"])
    )

    x = tempo_rosenstein[mascara]
    y = divergencia[mascara]

    coef = np.polyfit(x, y, 1)

    plt.plot(
        x,
        np.polyval(coef, x),
        "--",
        label=(
            f"λ={coef[0]:.3f} s⁻¹; "
            f"R²={linha['R2']:.4f}"
        )
    )

plt.xlabel("Tempo (s)")
plt.ylabel("Média de ln(distância)")
plt.title("Análise das regiões lineares")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 11. AJUSTE NA REGIÃO ESCOLHIDA E INCERTEZA
# ============================================================

ajuste = ajustar_regiao(
    tempo_rosenstein,
    divergencia,
    T_INICIO,
    T_FIM
)

print("\n========== AJUSTE NA REGIÃO CANDIDATA ==========")

print(f"Início: {ajuste['inicio']:.6f} s")
print(f"Fim: {ajuste['fim']:.6f} s")
print(f"Duração: {ajuste['duracao']:.6f} s")

print(
    f"Expoente de Lyapunov: "
    f"{ajuste['lyapunov']:.6f} s⁻¹"
)

print(
    f"Erro padrão do ajuste: "
    f"{ajuste['erro_padrao']:.6f} s⁻¹"
)

print(
    f"Intervalo de confiança de 95%: "
    f"[{ajuste['IC_inferior']:.6f}, "
    f"{ajuste['IC_superior']:.6f}] s⁻¹"
)

print(f"R²: {ajuste['R2']:.6f}")
print(f"Número de pontos: {ajuste['pontos']}")

if ajuste["lyapunov"] > 0:
    print(
        f"Tempo de Lyapunov: "
        f"{1 / ajuste['lyapunov']:.6f} s"
    )


# Gráfico do ajuste principal
plt.figure(figsize=(9, 5))

plt.plot(
    tempo_rosenstein,
    divergencia,
    label="Dados"
)

plt.plot(
    ajuste["x"],
    ajuste["lyapunov"] * ajuste["x"]
    + np.mean(ajuste["y"])
    - ajuste["lyapunov"] * np.mean(ajuste["x"]),
    "--",
    label=(
        f"λ={ajuste['lyapunov']:.4f} ± "
        f"{ajuste['erro_padrao']:.4f} s⁻¹"
    )
)

plt.xlabel("Tempo (s)")
plt.ylabel("Média de ln(distância)")
plt.title("Ajuste linear da divergência")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 12. SENSIBILIDADE À JANELA DE THEILER
# ============================================================

resultados_theiler = []

for W in THEILER_TESTES:

    tempo_temp, div_temp = calcular_rosenstein(
        X,
        dt,
        W=W,
        kmax=KMAX
    )

    ajuste_temp = ajustar_regiao(
        tempo_temp,
        div_temp,
        T_INICIO,
        T_FIM
    )

    resultados_theiler.append({
        "W": W,
        "tempo_excluido_s": W * dt,
        "lyapunov": ajuste_temp["lyapunov"],
        "erro_padrao": ajuste_temp["erro_padrao"],
        "R2": ajuste_temp["R2"],
        "duracao": ajuste_temp["duracao"],
        "pontos": ajuste_temp["pontos"]
    })

tabela_theiler = pd.DataFrame(
    resultados_theiler
)

print("\n========== SENSIBILIDADE A THEILER ==========")

print(
    tabela_theiler.to_string(index=False)
)


# Gráfico da sensibilidade a Theiler
plt.figure(figsize=(9, 5))

for W in THEILER_TESTES:

    tempo_temp, div_temp = calcular_rosenstein(
        X,
        dt,
        W=W,
        kmax=KMAX
    )

    plt.plot(
        tempo_temp,
        div_temp,
        label=f"W={W}"
    )

plt.xlabel("Tempo (s)")
plt.ylabel("Média de ln(distância)")
plt.title("Sensibilidade à janela de Theiler")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 13. SENSIBILIDADE À SUAVIZAÇÃO
# ============================================================

resultados_suavizacao = []

for janela in JANELAS_TESTE:

    X_temp, _, _, _, _ = construir_espaco_fase(
        theta1,
        theta2,
        dt,
        janela=janela,
        ordem=ORDEM_SAVGOL
    )

    tempo_temp, div_temp = calcular_rosenstein(
        X_temp,
        dt,
        W=W_THEILER,
        kmax=KMAX
    )

    ajuste_temp = ajustar_regiao(
        tempo_temp,
        div_temp,
        T_INICIO,
        T_FIM
    )

    resultados_suavizacao.append({
        "janela_savgol": janela,
        "lyapunov": ajuste_temp["lyapunov"],
        "erro_padrao": ajuste_temp["erro_padrao"],
        "R2": ajuste_temp["R2"],
        "duracao": ajuste_temp["duracao"]
    })

tabela_suavizacao = pd.DataFrame(
    resultados_suavizacao
)

print("\n========== SENSIBILIDADE À SUAVIZAÇÃO ==========")

print(
    tabela_suavizacao.to_string(index=False)
)


# Gráfico da sensibilidade à suavização
plt.figure(figsize=(10, 5))

for janela in JANELAS_TESTE:

    X_temp, _, _, _, _ = construir_espaco_fase(
        theta1,
        theta2,
        dt,
        janela=janela,
        ordem=ORDEM_SAVGOL
    )

    tempo_temp, div_temp = calcular_rosenstein(
        X_temp,
        dt,
        W=W_THEILER,
        kmax=KMAX
    )

    plt.plot(
        tempo_temp,
        div_temp,
        label=f"Janela={janela}"
    )

plt.xlabel("Tempo (s)")
plt.ylabel("Média de ln(distância)")
plt.title("Sensibilidade à suavização")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 14. AUTOCORRELAÇÃO DAS COORDENADAS
# ============================================================

sinais = {
    "theta1": theta1_unwrap,
    "theta2": theta2_unwrap,
    "omega1": omega1,
    "omega2": omega2
}

autocorrelacoes = {}
resultados_acf = []

for nome, sinal in sinais.items():

    acf = calcular_autocorrelacao(
        sinal,
        max_lag=MAX_LAG
    )

    autocorrelacoes[nome] = acf

    metricas = metricas_autocorrelacao(
        acf,
        dt
    )

    resultados_acf.append({
        "variavel": nome,
        **metricas
    })


tabela_acf = pd.DataFrame(
    resultados_acf
)

print("\n========== ANÁLISE DE AUTOCORRELAÇÃO ==========")

print(
    tabela_acf.to_string(index=False)
)


# Gráfico das autocorrelações
tempo_acf = np.arange(MAX_LAG + 1) * dt

plt.figure(figsize=(11, 6))

for nome, acf in autocorrelacoes.items():

    plt.plot(
        tempo_acf,
        acf,
        label=nome
    )

plt.axhline(
    1 / np.e,
    color="gray",
    linestyle=":",
    label="1/e"
)

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel("Atraso temporal (s)")
plt.ylabel("Autocorrelação")
plt.title("Autocorrelação das coordenadas do espaço de fase")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()


# ============================================================
# 15. EFEITO DA TENDÊNCIA LINEAR NA AUTOCORRELAÇÃO DE THETA2
# ============================================================

theta2_sem_tendencia = detrend(
    theta2_unwrap,
    type="linear"
)

acf_theta2_original = calcular_autocorrelacao(
    theta2_unwrap,
    max_lag=MAX_LAG
)

acf_theta2_detrend = calcular_autocorrelacao(
    theta2_sem_tendencia,
    max_lag=MAX_LAG
)

metricas_original = metricas_autocorrelacao(
    acf_theta2_original,
    dt
)

metricas_detrend = metricas_autocorrelacao(
    acf_theta2_detrend,
    dt
)

print("\n========== THETA2: COMPARAÇÃO ==========")

print("Original:")
print(metricas_original)

print("\nSem tendência linear:")
print(metricas_detrend)


plt.figure(figsize=(10, 5))

plt.plot(
    tempo_acf,
    acf_theta2_original,
    label="θ₂ desembrulhado"
)

plt.plot(
    tempo_acf,
    acf_theta2_detrend,
    label="θ₂ sem tendência linear"
)

plt.axhline(
    1 / np.e,
    color="gray",
    linestyle=":",
    label="1/e"
)

plt.axhline(
    0,
    color="black",
    linestyle="--"
)

plt.xlabel("Atraso temporal (s)")
plt.ylabel("Autocorrelação")
plt.title("Efeito da tendência na autocorrelação de θ₂")

plt.grid()
plt.legend()
plt.tight_layout()
plt.show()
