import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")

sigma_miRange = [10, 50]
sigma_iiRange = [100]
tags = ["Inner", "EMCdefect"]
lines = [["-", "-o"], ["--", "-s"]]

D = 20e-6  # m
d = 8e-6  # m
h = 10e-6  # m
S_mm = D*D-np.pi*d*d/4
S_mi = np.pi*d*h

for iSigma_ii in range(len(sigma_iiRange)):
    sigma_ii = sigma_iiRange[iSigma_ii]
    for iSigma_mi in range(len(sigma_miRange)):
        sigma_mi = sigma_miRange[iSigma_mi]

        fig1 = plt.figure(1, figsize=(8, 6))
        ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))

        for iTag in range(len(tags)):
            tag = tags[iTag]
            area_mm = np.loadtxt(f"crackarea-dmgScan-{sigma_ii:d}-{sigma_mi:d}-{tag:s}-mm.txt", skiprows=5)
            area_side = np.loadtxt(f"crackarea-dmgScan-{sigma_ii:d}-{sigma_mi:d}-{tag:s}-side.txt", skiprows=5)

            # ax1.plot(area_mm[:, 0], area_mm[:, 1]/S_mm, lines[0][0], color=f"C{iTag:d}", label=f"dmg0.01-{tag:s}-mm")
            # ax1.plot(area_mm[:, 0], area_mm[:, -1]/S_mm, lines[0][1], color=f"C{iTag:d}", label=f"dmg0.999-{tag:s}-mm")
            #
            # ax1.plot(area_side[:, 0], area_side[:, 1]/S_mi, lines[1][0], color=f"C{iTag:d}", label=f"dmg0.01-{tag:s}-side")
            # ax1.plot(area_side[:, 0], area_side[:, -1]/S_mi, lines[1][1], color=f"C{iTag:d}", label=f"dmg0.999-{tag:s}-side")

            ax1.plot(area_mm[:, 0], area_mm[:, -1] / S_mm, lines[0][0], color=f"C{iTag:d}",
                     label=f"dmg0.999-{tag:s}-mm")

            ax1.plot(area_side[:, 0], area_side[:, -1] / S_mi, lines[1][0], color=f"C{iTag:d}",
                     label=f"dmg0.999-{tag:s}-side")

        ax1.legend(loc='best', frameon=False)
        # ax1.set_ylim(-0.0003, 0.0083)
        fig1.savefig(f"area_service-{sigma_ii:d}-{sigma_mi:d}.svg", format="svg")
        plt.close(fig1)
