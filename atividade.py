import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
# BLOCO 1 - CARREGAMENTO E PREPARAÇÃO DOS DADOS
# =============================================================================
try:
    print('Obtendo dados...')

    ENDERECO_DADOS = 'https://www.ispdados.rj.gov.br/Arquivos/BaseDPEvolucaoMensalCisp.csv'

    df_veiculos_recuperados = pd.read_csv(ENDERECO_DADOS, sep=';', encoding='iso-8859-1')

    df_recuperados = df_veiculos_recuperados[['cisp', 'recuperacao_veiculos']]

    df_recuperados = df_recuperados.groupby('cisp', as_index=False)['recuperacao_veiculos'].sum()

    df_recuperados = df_recuperados.sort_values(by='recuperacao_veiculos', ascending=False)

except Exception as e:
    print(f'Erro ao obter dados: {e}')
    exit()

# =============================================================================
# BLOCO 2 - MEDIDAS DE TENDÊNCIA CENTRAL, QUARTIS, MAIORES E MENORES
# =============================================================================
try:
    print('Informações a cerca das recuperações de veículos roubados...')

    array_veiculos_recuperados = np.array(df_recuperados['recuperacao_veiculos'])

    media_veiculos_recuperados   = np.mean(array_veiculos_recuperados)
    mediana_veiculos_recuperados = np.median(array_veiculos_recuperados)
    distancia = abs((media_veiculos_recuperados - mediana_veiculos_recuperados)
                    / mediana_veiculos_recuperados * 100)

    print('\nMedidas de tendência central: ')
    print(30 * '-')
    print(f'Média: {media_veiculos_recuperados:.2f}')
    print(f'Mediana: {mediana_veiculos_recuperados:.2f}')
    print(f'Distância: {distancia:.2f}%')

    q1 = np.quantile(array_veiculos_recuperados, 0.25)
    q2 = np.quantile(array_veiculos_recuperados, 0.50)
    q3 = np.quantile(array_veiculos_recuperados, 0.75)

    print('\nObtendo Quartis: ')
    print(30 * '-')
    print(f'Q1: {q1:.2f}')
    print(f'Q2: {q2:.2f}')
    print(f'Q3: {q3:.2f}')

    df_veiculos_recuperados_menores = df_recuperados[
        df_recuperados['recuperacao_veiculos'] < q1
    ]
    df_veiculos_recuperados_maiores = df_recuperados[
        df_recuperados['recuperacao_veiculos'] > q3
    ]

    print('\nDelegacias com menos recuperações: ')
    print(30 * '-')
    print(df_veiculos_recuperados_menores.head(10)
          .sort_values(by='recuperacao_veiculos', ascending=False))

    print('\nDelegacias com mais recuperações: ')
    print(30 * '-')
    print(df_veiculos_recuperados_maiores.head(10)
          .sort_values(by='recuperacao_veiculos', ascending=True))

except Exception as e:
    print(f'Erro ao obter informações: {e}')
    exit()

# =============================================================================
# BLOCO 3 - MEDIDAS DE DISPERSÃO
# =============================================================================
try:
    maximo    = np.max(array_veiculos_recuperados)
    minimo    = np.min(array_veiculos_recuperados)
    amplitude = maximo - minimo

    print('\nObtendo medidas de dispersão: Dados se mostram heterogêneos, com grande dispersão')
    print(80 * '-')
    print(f'Máximo: {maximo}')
    print(f'Mínimo: {minimo}')
    print(f'Amplitude total: {amplitude}')

except Exception as e:
    print(f'Erro ao obter medidas de dispersão: {e}')
    exit()

# =============================================================================
# BLOCO 4 - IQR, LIMITES E OUTLIERS
# =============================================================================
try:
    iqr = q3 - q1

    limite_superior = q3 + (1.5 * iqr)
    limite_inferior = q1 - (1.5 * iqr)

    df_veiculos_recuperados_outliers_superiores = df_recuperados[
        df_recuperados['recuperacao_veiculos'] > limite_superior
    ]
    df_veiculos_recuperados_outliers_inferiores = df_recuperados[
        df_recuperados['recuperacao_veiculos'] < limite_inferior
    ]

    print('\nObtendo limites e outliers: Dados com grande dispersão')
    print(30 * '-')
    print(f'Mínimo: {minimo}')
    print(f'Limite Inferior: {limite_inferior:.2f}')
    print(f'IQR: {iqr:.2f}')
    print(f'Limite Superior: {limite_superior:.2f}')
    print(f'Máximo: {maximo}')

    print('\nOutliers superiores: ')
    print(50 * '-')
    if len(df_veiculos_recuperados_outliers_superiores) == 0:
        print('Não existem Outliers superiores')
    else:
        print(f'\n{df_veiculos_recuperados_outliers_superiores}')

    print('\nOutliers inferiores: ')
    print(50 * '-')
    if len(df_veiculos_recuperados_outliers_inferiores) == 0:
        print('Não existem Outliers inferiores')
    else:
        print(f'\n{df_veiculos_recuperados_outliers_inferiores}')

except Exception as e:
    print(f'Erro ao obter outliers: {e}')
    exit()

# =============================================================================
# BLOCO 5 - MEDIDAS DE DISTRIBUIÇÃO (ASSIMETRIA E CURTOSE)
# =============================================================================
try:
    assimetria = df_recuperados['recuperacao_veiculos'].skew()
    curtose    = df_recuperados['recuperacao_veiculos'].kurtosis()

    print('\nObtendo medidas de distribuição: ')
    print(40 * '-')
    print(f'Assimetria: {assimetria:.2f} = Positiva alta, pois está acima de 1')
    print(f'Curtose: {curtose:.2f} = Leptocúrtica')

except Exception as e:
    print(f'Erro ao obter medidas de distribuição: {e}')
    exit()

# =============================================================================
# BLOCO 6 - MEDIDAS DE VARIABILIDADE
# =============================================================================
try:
    print('Calculando a variabilidade dos dados: ')

    variancia             = np.var(array_veiculos_recuperados)
    distancia_var_media   = variancia / (media_veiculos_recuperados ** 2) * 100
    desvio_padrao         = np.std(array_veiculos_recuperados)
    coef_variacao_recuperados = (desvio_padrao / media_veiculos_recuperados) * 100

    print('\nMedidas de variabilidade: ')
    print(40 * '-')
    print(f'Variância: {variancia:.2f}, apresenta alta dispersão.')
    print(f'Distância entre Média e Variância: {distancia_var_media:.2f}%')
    print(f'Desvio Padrão: {desvio_padrao:.2f}')
    print(f'Coeficiente de Variação: {coef_variacao_recuperados:.2f}%')

except Exception as e:
    print(f'Erro ao obter variabilidades: {e}')
    exit()

# =============================================================================
# BLOCO 7 - GRÁFICOS
# =============================================================================
try:
    fig, axs = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle('Recuperação de Veículos Roubados — Delegacias do RJ', fontsize=14, fontweight='bold')

    # --- Gráfico 1: Maiores índices ---
    ax1 = axs[0, 0]
    df_maiores_plot = (
        df_veiculos_recuperados_maiores
        .sort_values(by='recuperacao_veiculos', ascending=False)
        .head(10)
        .sort_values(by='recuperacao_veiculos', ascending=True)
    )
    ax1.barh(df_maiores_plot['cisp'].astype(str), df_maiores_plot['recuperacao_veiculos'], color='steelblue')
    ax1.set_title('Delegacias com maiores índices de recuperação de veículos')
    ax1.set_xlabel('Total de Recuperações')
    ax1.set_ylabel('CISP')

    # --- Gráfico 2: Menores índices ---
    ax2 = axs[0, 1]
    df_menores_plot = (
        df_veiculos_recuperados_menores
        .sort_values(by='recuperacao_veiculos', ascending=True)
        .head(10)
        .sort_values(by='recuperacao_veiculos', ascending=False)
    )
    ax2.barh(df_menores_plot['cisp'].astype(str), df_menores_plot['recuperacao_veiculos'], color='salmon')
    ax2.set_title('Delegacias com menores índices de recuperação de veículos')
    ax2.set_xlabel('Total de Recuperações')
    ax2.set_ylabel('CISP')

    # --- Gráfico 3: Boxplot (dispersão e outliers) ---
    ax3 = axs[1, 0]
    ax3.boxplot(array_veiculos_recuperados, vert=True, patch_artist=True,
                boxprops=dict(facecolor='lightblue', color='steelblue'),
                medianprops=dict(color='red', linewidth=2),
                flierprops=dict(marker='o', color='orange', markersize=5))
    ax3.axhline(limite_superior, color='red',    linestyle='--', linewidth=1, label=f'Lim. Sup. ({limite_superior:,.0f})')
    ax3.axhline(limite_inferior, color='orange', linestyle='--', linewidth=1, label=f'Lim. Inf. ({limite_inferior:,.0f})')
    ax3.set_title('Boxplot — Dispersão e Outliers')
    ax3.set_ylabel('Total de Recuperações')
    ax3.set_xticks([1])
    ax3.set_xticklabels(['CISP'])
    ax3.legend(fontsize=8)

    # --- Gráfico 4: Histograma (distribuição, assimetria, curtose) ---
    ax4 = axs[1, 1]
    ax4.hist(array_veiculos_recuperados, bins=20, color='steelblue', edgecolor='white', alpha=0.8)
    ax4.axvline(media_veiculos_recuperados,   color='red',   linestyle='-',  linewidth=2, label=f'Média ({media_veiculos_recuperados:,.0f})')
    ax4.axvline(mediana_veiculos_recuperados, color='green', linestyle='--', linewidth=2, label=f'Mediana ({mediana_veiculos_recuperados:,.0f})')
    ax4.set_title(f'Histograma — Assimetria: {assimetria:.2f} | Curtose: {curtose:.2f}')
    ax4.set_xlabel('Total de Recuperações')
    ax4.set_ylabel('Frequência')
    ax4.legend(fontsize=8)

    plt.tight_layout()
    plt.show()

except Exception as e:
    print(f'Erro ao plotar o gráfico: {e}')