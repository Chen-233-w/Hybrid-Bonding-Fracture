import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch, Polygon
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
matplotlib.use("Agg")


dispCut = 1.5  # um
sigma_ii = 100  # MPa
sigma_mi = 50  # MPa
geo_rateRange = [1, 0.1, 0.01]
geo_labels = ["1", "0.1", "0.01"]

Gc_DCB = []

fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))

fig2 = plt.figure(2, figsize=(8, 6))
ax2 = fig2.add_axes((0.15, 0.1, 0.8, 0.8))

for iGeo in range(len(geo_rateRange)):
    geo_rate = geo_rateRange[iGeo]
    geo_label = geo_labels[iGeo]

    a = np.loadtxt(f"crackfront-main-load-{sigma_ii:d}-{sigma_mi:d}-geo{geo_label:s}.txt", skiprows=5)
    # a = a[a[:, 0] <= dispCut, :]
    P = np.loadtxt(f"RFz-load-{sigma_ii:d}-{sigma_mi:d}-geo{geo_label:s}.txt", skiprows=5)
    # P = P[P[:, 0] <= dispCut, :]
    tb = P[:, 0] * 2

    ax1.plot(a[:, 1]/(20*geo_rate), P[:, 1]/geo_rate)

    P = P[:, 1]
    B = 20*geo_rate  # um
    tw = 10*geo_rate  # um
    Gc_SBT = 3 * P * tb / (2 * B * 1e-6 * a[:, 1])
    condition = (a[:, 1] >= 20*geo_rate) & (a[:, 1] <= 80*geo_rate)
    ax2.plot(a[condition, 1]/geo_rate, Gc_SBT[condition])
    Gc_DCB.append([sigma_ii, sigma_mi, np.mean(Gc_SBT[condition]), np.std(Gc_SBT[condition])])

ax1.legend(loc='best', frameon=False)
fig1.savefig(f"P-a-size.svg", format="svg")
plt.close(fig1)

ax2.legend(loc='best', frameon=False)
fig2.savefig(f"Gc_DCB-a-size.svg", format="svg")
plt.close(fig2)

fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
Gc_DCB = np.array(Gc_DCB)
ax1.bar(geo_labels, Gc_DCB[:, 2])
ax1.legend(loc='best', frameon=False)
fig1.savefig(f"Gc_DCB-size.svg", format="svg")
plt.close(fig1)
