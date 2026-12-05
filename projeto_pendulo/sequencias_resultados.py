import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import savgol_filter
from scipy.spatial import cKDTree
from scipy.stats import linregress, t
from pathlib import Path
from IPython.display import display

ARQUIVOS = {a: f"dados{a}.csv" for a in [45, 90, 135, 180]}
MODO_TEMPO = "fps"
FPS = 60

REPRESENTACAO = "periodica"

JANELA_SAVGOL = 11
ORDEM_SAVGOL = 3

W_THEILER = 30
KMAX = 120

INTERVALOS = {
    45:  (0.3, 0.8),
    90:  (0.3, 0.8),
    135: (0.3, 0.8),
    180: (0.3, 0.8)
}

MAX_LAG = 1000

TESTAR_SENSIBILIDADE = True
SAIDA = Path("resultados_lyapunov")
SAIDA.mkdir(exist_ok=True)

def carregar_dados(arquivo):
    df = pd.read_csv(arquivo)
    tempo, theta1, theta2 = (df[k].to_numpy(float) for k in ["tempo", "alpha", "beta"])
    if len(tempo) < 3 or not np.isfinite([tempo, theta1, theta2]).all():
        raise ValueError("Dados insuficientes ou inválidos.")
    intervalos = np.diff(tempo)
    if np.any(intervalos <= 0):
        raise ValueError("Tempos não crescentes.")
    med = np.median(intervalos)
    print(f"{arquivo}: N={len(tempo)}, dt mediano={med:.6f} s, CV={100*np.std(intervalos)/np.mean(intervalos):.4f}%")
    if MODO_TEMPO == "fps":
        frames = df["frame"].to_numpy(float)
        if not np.isfinite(frames).all() or not np.all(np.diff(frames)==1):
            raise ValueError("Frames não consecutivos.")
        dt = 1/FPS
        tempo = (frames-frames[0])*dt
    elif MODO_TEMPO == "csv":
        if np.max(np.abs(intervalos-med))/med > TOLERANCIA:
            raise ValueError("Amostragem irregular: verificar timestamps antes de prosseguir.")
        dt = np.mean(intervalos)
        tempo = tempo-tempo[0]
    else:
        raise ValueError("Modo temporal inválido.")
    return tempo, theta1, theta2, dt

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

def preparar_estado(X):
    if REPRESENTACAO == "original":
        return X
    if REPRESENTACAO == "periodica":
        a,b,u,v = X.T
        return np.column_stack([np.cos(a),np.sin(a),np.cos(b),np.sin(b),u,v])
    raise ValueError("Representação inválida.")

def calcular_rosenstein(X, dt, W=30, kmax=100):

    # Normalização das coordenadas
    media = np.mean(X, axis=0)
    escala = np.std(X, axis=0)

    if np.any(escala == 0):
        raise ValueError(
            "Uma das coordenadas possui desvio padrão zero."
        )

    if REPRESENTACAO == "periodica":
        X_norm = X.copy()
        X_norm[:, -2:] = (X[:, -2:] - media[-2:]) / escala[-2:]
    else:
        X_norm = (X - media) / escala

    N = len(X_norm)

    if N - kmax <= 2*W + 1:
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

        dist, candidatos = arvore.query(
            pontos,
            k=k_busca
        )

        if candidatos.ndim == 1:
            candidatos = candidatos[:, None]

        indices = np.arange(M)[:, None]

        # Exclusão temporal de Theiler
        validos = (np.abs(candidatos - indices) > W) & (dist > 0)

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

        distancias = distancias[distancias > 0]
        if not len(distancias):
            raise ValueError("Todas as distâncias são nulas.")

        divergencia.append(
            np.mean(np.log(distancias))
        )

    divergencia = np.array(divergencia)

    tempo_rosenstein = np.arange(kmax) * dt

    return tempo_rosenstein, divergencia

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

resultados = []
curvas = {}
dados = {}
for angulo, arquivo in ARQUIVOS.items():
    tempo, a, b, dt = carregar_dados(arquivo)
    X, a_u, b_u, u, v = construir_espaco_fase(a,b,dt,JANELA_SAVGOL,ORDEM_SAVGOL)
    tr, div = calcular_rosenstein(preparar_estado(X),dt,W_THEILER,KMAX)
    fit = ajustar_regiao(tr,div,*INTERVALOS[angulo])
    lam = fit["lyapunov"]
    resultados.append({"angulo_nominal":angulo,"lambda_s-1":lam,"R2":fit["R2"],"erro_formal":fit["erro_padrao"],"tau_s":1/lam if lam>0 else np.nan,"inicio_s":fit["inicio"],"fim_s":fit["fim"],"pontos":fit["pontos"],"dt":dt,"SG":JANELA_SAVGOL,"Theiler":W_THEILER,"representacao":REPRESENTACAO,"modo_tempo":MODO_TEMPO})
    curvas[angulo]=(tr,div)
    dados[angulo]=(a,b,dt,X)
    fig,ax=plt.subplots(figsize=(8,4))
    ax.plot(tr,div,label="Divergência média")
    ax.plot(fit["x"],np.mean(fit["y"])+lam*(fit["x"]-np.mean(fit["x"])),"--",label=f"λ={lam:.3f} s⁻¹; R²={fit['R2']:.3f}")
    ax.set(xlabel="Tempo (s)",ylabel="Média de ln(distância)",title=f"Rosenstein — {angulo}°")
    ax.legend(); ax.grid(alpha=.25); fig.tight_layout()
    fig.savefig(SAIDA/f"rosenstein_{angulo}.png",dpi=300); plt.show(); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4))
    acfs=[]
    for nome,sinal in zip(["θ1","θ2","ω1","ω2"],X.T):
        acf=calcular_autocorrelacao(sinal,min(MAX_LAG,len(sinal)//2))
        acfs.append({"variavel":nome,**metricas_autocorrelacao(acf,dt)})
        ax.plot(np.arange(len(acf))*dt,acf,label=nome)
    ax.axhline(0,ls="--",color="gray"); ax.axhline(1/np.e,ls=":",color="gray")
    ax.set(xlabel="Atraso (s)",ylabel="Autocorrelação",title=f"Autocorrelação — {angulo}°")
    ax.legend(); fig.tight_layout(); fig.savefig(SAIDA/f"acf_{angulo}.png",dpi=300); plt.show(); plt.close(fig)
    display(pd.DataFrame(acfs)); pd.DataFrame(acfs).to_csv(SAIDA/f"acf_{angulo}.csv",index=False)
    pd.DataFrame({"tempo_s":tr,"divergencia":div}).to_csv(SAIDA/f"curva_{angulo}.csv",index=False)
tabela=pd.DataFrame(resultados)
display(tabela)
tabela.to_csv(SAIDA/"expoentes.csv",index=False)
fig,ax=plt.subplots(figsize=(8,4))
for angulo,(tr,div) in curvas.items(): ax.plot(tr,div,label=f"{angulo}°")
ax.set(xlabel="Tempo (s)",ylabel="Média de ln(distância)",title="Comparação das curvas de Rosenstein")
ax.legend(); fig.tight_layout(); fig.savefig(SAIDA/"comparacao.png",dpi=300); plt.show(); plt.close(fig)


if TESTAR_SENSIBILIDADE:
    linhas=[]
    for angulo,(a,b,dt,X) in dados.items():
        for sg,w in [(j,W_THEILER) for j in [7,11,15,21]]+[(JANELA_SAVGOL,w) for w in [15,20,40,60]]:
            Y,*_=construir_espaco_fase(a,b,dt,sg,ORDEM_SAVGOL)
            tr,div=calcular_rosenstein(preparar_estado(Y),dt,w,KMAX)
            f=ajustar_regiao(tr,div,*INTERVALOS[angulo])
            linhas.append({"angulo":angulo,"SG":sg,"Theiler":w,"lambda":f["lyapunov"],"R2":f["R2"]})
    sens=pd.DataFrame(linhas)
    display(sens)
    sens.to_csv(SAIDA/"sensibilidade.csv",index=False)