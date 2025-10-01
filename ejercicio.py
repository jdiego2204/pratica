import numpy as np
import matplotlib.pyplot as plt

# 1) Vector aleatorio de 720 (semilla para repetir resultados)
np.random.seed(0)
vector_720 = np.random.randn(720)

# 2) Reshape (120, 6)
matriz_120x6 = vector_720.reshape(120, 6)

# 3) Transpuesta y copias F/C (solo para demostrar)
matriz_T = matriz_120x6.T          # 6 x 120
copia_F = np.array(matriz_T, order='F', copy=True)
copia_C = np.array(matriz_T, order='C', copy=True)

# Usaremos la transpuesta para graficar (6 filas = 6 series)
datos = matriz_T
x = np.arange(datos.shape[1])      # 0..119

# 4) Subplots “a mano” (add_axes) – distribución 2x3 equilibrada
fig = plt.figure(figsize=(12, 7))

# coordenadas [left, bottom, width, height] (todas del mismo tamaño)
w, h = 0.28, 0.36
ax1 = fig.add_axes([0.06, 0.58, w, h])  # fila 0, col 0
ax2 = fig.add_axes([0.36, 0.58, w, h])  # fila 0, col 1
ax3 = fig.add_axes([0.66, 0.58, w, h])  # fila 0, col 2
ax4 = fig.add_axes([0.06, 0.10, w, h])  # fila 1, col 0
ax5 = fig.add_axes([0.36, 0.10, w, h])  # fila 1, col 1
ax6 = fig.add_axes([0.66, 0.10, w, h])  # fila 1, col 2

# 5) Seis gráficos distintos (cada uno usa una fila distinta)

# Panel 1: línea (Fila 0)
ax1.plot(x, datos[0], lw=1.2, label='Fila 0')
ax1.set_title('Línea')
ax1.set_xlabel('Índice')
ax1.set_ylabel('Valor')
ax1.grid(True, alpha=0.4)
ax1.legend(frameon=False, fontsize=9)

# Panel 2: dispersión (Fila 1) – menos puntos y alpha
idx = np.arange(0, datos.shape[1], 2)  # tomamos 1 de cada 2 para no saturar
ax2.scatter(idx, datos[1, idx], s=16, alpha=0.7, label='Fila 1')
ax2.set_title('Dispersión')
ax2.set_xlabel('Índice')
ax2.set_ylabel('Valor')
ax2.grid(True, alpha=0.4)
ax2.legend(frameon=False, fontsize=9)

# Panel 3: barras (Fila 2) – primeros 10 para que respire
k = 10
ax3.bar(np.arange(k), datos[2, :k])
ax3.set_title('Barras (10)')
ax3.set_xlabel('Categoría')
ax3.set_ylabel('Valor')
ax3.grid(True, axis='y', alpha=0.4)

# Panel 4: histograma (Fila 3) – menos bins
ax4.hist(datos[3], bins=15, edgecolor='black', alpha=0.85)
ax4.set_title('Histograma')
ax4.set_xlabel('Valor')
ax4.set_ylabel('Frecuencia')
ax4.grid(True, alpha=0.4)

# Panel 5: pie (Fila 4) – 5 sectores
wpie = np.abs(datos[4, :5])
wpie = wpie / wpie.sum()
etq = [f's{i}' for i in range(5)]
ax5.pie(wpie, labels=etq, autopct='%1.1f%%', startangle=90)
ax5.set_title('Pie')

# Panel 6: boxplot (de bigotes) con las 6 filas
#   Pasamos datos.T para que cada caja sea una fila distinta
bp = ax6.boxplot(datos.T, vert=True, showfliers=False, widths=0.6)
ax6.set_title('Boxplot (bigotes)')
ax6.set_xlabel('Filas')
ax6.set_ylabel('Valor')
ax6.set_xticks(range(1, 7))
ax6.set_xticklabels([f'F{i}' for i in range(6)], fontsize=9)
ax6.grid(True, axis='y', alpha=0.4)


fig.suptitle('Subplots “a mano” (más limpio) – 6 tipos de gráficos', y=0.99)

plt.show()
