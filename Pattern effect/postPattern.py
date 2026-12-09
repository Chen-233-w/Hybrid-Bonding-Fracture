import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from matplotlib.patches import Patch, Polygon
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection
matplotlib.use("Agg")


sigma_ii = 100
sigma_miRange = [10, 50]

deltaYRange = [0.0, 0.5]
radRange = [0.4, 0.8]

for iSigma_mi in range(len(sigma_miRange)):
    sigma_mi = sigma_miRange[iSigma_mi]
    print(f"sigma_mi = {sigma_mi:d}")
    fig1 = plt.figure(1, figsize=(8, 6))
    ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))

    fig2 = plt.figure(2, figsize=(8, 6))
    ax2 = fig2.add_axes((0.15, 0.1, 0.8, 0.8))

    Gc_DCB_rad = []
    for iRad in range(len(radRange)):
        rad = radRange[iRad]
        Gc_DCB_deltaY = []
        for iDeltaY in range(len(deltaYRange)):
            deltaY = deltaYRange[iDeltaY]

            a = np.loadtxt(f"crackfront-main-load-{sigma_ii:d}-{sigma_mi:d}-deltaY{deltaY:.1f}-rad{rad:.1f}.txt", skiprows=5)
            # a = a[a[:, 0] <= dispCut, :]
            P = np.loadtxt(f"RFz-load-{sigma_ii:d}-{sigma_mi:d}-deltaY{deltaY:.1f}-rad{rad:.1f}.txt", skiprows=5)
            # P = P[P[:, 0] <= dispCut, :]
            tb = P[:, 0] * 2

            condition = (a[:, 1] <= 80)

            ax2.plot(tb[condition], P[condition, 1], label=f"deltaY{deltaY:.1f}-rad{rad:.1f}")

            P = P[:, 1]
            B = 20  # um
            tw = 10  # um
            Gc_SBT = 3 * P * tb / (2 * B * 1e-6 * a[:, 1])
            condition = (a[:, 1] >= 20) & (a[:, 1] <= 80)
            # ax2.plot(tb[condition], P[condition], label="deltaY{deltaY:.1f}-rad{rad:.1f}")
            # Gc_DCB_deltaY.append([np.mean(Gc_SBT), np.std(Gc_SBT)])
            Gc_DCB_deltaY.append(np.mean(Gc_SBT[condition]))
        Gc_DCB_rad.append(Gc_DCB_deltaY)

    ax2.legend(loc='best', frameon=False)
    fig2.savefig(f"P-tb-pattern-{sigma_ii:d}-{sigma_mi:d}-bar.svg", format="svg")
    plt.close(fig2)

    Gc_DCB_rad = np.array(Gc_DCB_rad)
    tempx = np.arange(len(radRange))
    for i in range(len(deltaYRange)):
        ax1.bar(tempx+0.4*(i-0.5), Gc_DCB_rad[:, i], width=0.4, label=f"deltaY = {deltaYRange[i]:.1f}")
    ax1.legend(loc='best', frameon=False)
    fig1.savefig(f"Gc_DCB-pattern-{sigma_ii:d}-{sigma_mi:d}-bar.svg", format="svg")
    plt.close(fig1)
    print((Gc_DCB_rad[:, 1]/Gc_DCB_rad[:, 0]-1)*100)
