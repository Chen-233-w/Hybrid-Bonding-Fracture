import numpy as np
import matplotlib
import matplotlib.pyplot as plt
matplotlib.use("Agg")

sigma_miRange = [10, 50]
sigma_iiRange = [100]
tags = ["intact", "defect", "defect2"]
lines = ["-", "--", "-."]

fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))

fig2 = plt.figure(2, figsize=(8, 6))
ax2 = fig2.add_axes((0.15, 0.1, 0.8, 0.8))

Gc_ii = []
for iSigma_ii in range(len(sigma_iiRange)):
    sigma_ii = sigma_iiRange[iSigma_ii]
    Gc_mi = []
    for iSigma_mi in range(len(sigma_miRange)):
        sigma_mi = sigma_miRange[iSigma_mi]
        Gc_tag = []
        for iTag in range(len(tags)):
            tag = tags[iTag]
            a = np.loadtxt(f"crackfront-main-load-{sigma_ii:d}-{sigma_mi:d}-{tag:s}.txt", skiprows=5)
            a = a[a[:, 0] <= 1.5, :]
            sep = np.loadtxt(f"sep-load-{sigma_ii:d}-{sigma_mi:d}-{tag:s}.txt", skiprows=5)
            sep = sep[sep[:, 0] <= 1.5, :]
            P = np.loadtxt(f"RFz-load-{sigma_ii:d}-{sigma_mi:d}-{tag:s}.txt", skiprows=5)
            P = P[P[:, 0] <= 1.5, :]
            d = P[:, 0] * 2
            # d = sep[:, 1]
            P = P[:, 1]
            B = 20  # um
            tb = sep[:, 1]  # um
            tw = 10  # um
            Gc_SBT = 3 * P * d / (2 * B * 1e-6 * a[:, 1])
            condition = (a[:, 1] >= 20) & (a[:, 1] <= 80)
            Gc_tag.append([np.mean(Gc_SBT[condition]), np.std(Gc_SBT[condition])])

            ax1.plot(d, P, lines[iTag], color=f"C{(iSigma_mi):d}", label=f"{sigma_ii:d}-{sigma_mi:d}-{tag:s}")
            ax2.plot(a[:, 1], P, lines[iTag], color=f"C{(iSigma_mi):d}", label=f"{sigma_ii:d}-{sigma_mi:d}-{tag:s}")
        Gc_mi.append(np.array(Gc_tag))
    Gc_ii.append(Gc_mi)

    fig = plt.figure(99, figsize=(8, 6))
    ax = fig.add_axes((0.15, 0.1, 0.8, 0.8))
    x = np.arange(len(sigma_miRange))
    for i in range(len(tags)):
        ax.bar(x+(i-1)*0.3, [Gc_mi[temp][i, 0] for temp in range(len(sigma_miRange))], 0.3, label=f"{tags[i]:s}")

    ax.legend(loc='best', frameon=False)
    # ax1.set_ylim(0, 250)
    fig.savefig("Gc-defect-bar.svg", format="svg")
    plt.close(fig)

ax1.legend(loc='best', frameon=False)
ax1.set_ylim(-0.0003, 0.0083)
fig1.savefig("P-d-defect.svg", format="svg")
plt.close(fig1)

ax2.legend(loc='best', frameon=False)
# ax1.set_ylim(0, 250)
fig2.savefig("P-a-defect.svg", format="svg")
plt.close(fig2)


