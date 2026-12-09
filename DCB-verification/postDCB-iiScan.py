import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")

fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))

fig2 = plt.figure(2, figsize=(8, 6))
ax2 = fig2.add_axes((0.15, 0.1, 0.8, 0.8))

# dRange = [0.01, 0.1, 0.9, 0.99]
sigma_miRange = [10]
sigma_iiRange = [10]
E_m = 73  # GPa

for iSigma_mi in range(len(sigma_miRange)):
    sigma_mi = sigma_miRange[iSigma_mi]
    Gc_DCBs = []
    for iSigma_ii in range(len(sigma_iiRange)):
        sigma_ii = sigma_iiRange[iSigma_ii]
        a = np.loadtxt(f"ModeI-{sigma_ii:d}-{sigma_mi:d}-crackfront-main.txt", skiprows=5)
        sep = np.loadtxt(f"ModeI-{sigma_ii:d}-{sigma_mi:d}-sep-load.txt", skiprows=5)
        P = np.loadtxt(f"ModeI-{sigma_ii:d}-{sigma_mi:d}-RFz-load.txt", skiprows=5)
        d = P[:, 0] * 2
        # d = sep[:, 1]
        P = P[:, 1]
        B = 20  # um
        tb = sep[:, 1]  # um
        tw = 10  # um
        Gc_SBT = 3 * P * d / (2 * B * 1e-6 * a[:, 1])
        condition = (a[:, 1] >= 20) & (a[:, 1] <= 80)
        Gc_DCBs.append([np.mean(Gc_SBT[condition]), np.std(Gc_SBT[condition])])
    Gc_DCBs = np.array(Gc_DCBs)
    ax1.errorbar(sigma_iiRange, Gc_DCBs[:, 0], Gc_DCBs[:, 1], capsize=5, label=f"sigma_mi={sigma_mi:d}GPa")

ax1.legend(loc='best', frameon=False)
# ax1.set_ylim(0, 250)
fig1.savefig("Gc_DCB-iiScan.svg", format="svg")
plt.close(fig1)

# ax2.plot([0, 100], [1.3, 1.3], "--")
# ax2.legend(loc='best', frameon=False)
# # ax1.set_xlim(-0.5, len(Gc_blades)-0.5)
# ax2.set_ylim(0.1, 1.5)
# fig2.savefig("Gc_DCB-a-10-miScan.svg", format="svg")
# plt.close(fig2)
#
# Gc_DCBs = np.array(Gc_DCBs)
# fig1 = plt.figure(1, figsize=(8, 6))
# ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
# ax1.errorbar(sigma_miRange, Gc_DCBs[:, 0], Gc_DCBs[:, 1], capsize=5)
# ax1.plot([0, 60], [1.3, 1.3], "--")
# ax1.legend(loc='best', frameon=False)
# fig1.savefig("Gc_DCB-10-miScan-errbar.svg", format="svg")
# plt.close(fig1)
