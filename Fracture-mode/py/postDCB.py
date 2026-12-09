import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from tqdm import tqdm
from scipy.optimize import curve_fit
from scipy.stats import linregress
from scipy.signal import find_peaks, detrend, savgol_filter
matplotlib.use("Agg")


sigma_ii = 100
sigma_mi = 10

data = np.loadtxt(f"../cracklength/crackfront-main-load-{sigma_ii:d}-{sigma_mi:d}.txt", skiprows=5)
a = data[:, 1]  # um
d = data[:, 0]*2  # um

data = np.loadtxt(f"../RFz/RFz-load-{sigma_ii:d}-{sigma_mi:d}.txt", skiprows=5)
P = data[:, 1]  # N

# oneTime
E_m = 73e9  # GPa
E_i = 130e9  # GPa
D = 20e-6  # m
d_i = 8e-6  # m
H_m = 20e-6  # m
h_i = 10e-6  # m
vRate = (h_i*np.pi*d_i*d_i/4)/(D*D*H_m)
E = E_i*vRate+E_m*(1-vRate)  # Pa  杨氏模量
tw = H_m / 2  # m  模型厚度（单边）
B = D  # m  模型宽度
I = B*(tw**3)/12  # 单边机型惯性矩
C = (3/2)**(2/3) / (B * (E*I)**(1/3))  # 比例系数

tb = d * 1e-6  # m

ind_maxP = np.argmax(P)
condition = tb > tb[ind_maxP]  # 基于峰值载荷截断数据
# condition = tb > 0.00027
P = P[condition]
tb = tb[condition]

lr = linregress(1/P**2, tb)
c_lin = lr.intercept
K = lr.slope
G_oneTime = (K * C**(3/2))**(2/3)
print(lr.rvalue**2)

tc = tb-c_lin

# UC method

fig1 = plt.figure(num=1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.plot(tc, P, color="C0")
ax1.plot(tc, np.sqrt(K/tc), "--", color="C2")

res = []
for nSamplePoint in range(1, 10):
    rateRange = np.arange(1, nSamplePoint+1)*0.1
    indRange = tc.shape[0]*rateRange
    indRange = indRange.astype(np.int64)
    ax1.plot([0, tc[indRange[-1]]], [0, P[indRange[-1]]], "--", color="C1")
    res_Gc_SBT = []
    for i in range(indRange.shape[0]):
        ind = indRange[i]
        compliance = tc[ind]/P[ind]
        a = (compliance*E*B*(tw**3)/8)**(1/3)
        Gc_SBT_p = 3*P[ind]*tc[ind]/(2*B*a)
        res_Gc_SBT.append(Gc_SBT_p)
    res.append([np.mean(res_Gc_SBT), np.std(res_Gc_SBT)])

ax1.legend(loc="best", frameon=False)
fig1.savefig(f"DCB-P-tb-{sigma_ii:d}-{sigma_mi:d}.svg", format="svg")
plt.close(fig1)

fig1 = plt.figure(num=1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
condition = (tc > tc[-1]*0.09) & (tc < tc[-1]*0.91)
ax1.plot(tc[condition], (np.sqrt(K/tc[condition])-P[condition])/np.sqrt(K/tc[condition]), color="C0")
ax1.plot(tc[indRange], (np.sqrt(K/tc[indRange])-P[indRange])/np.sqrt(K/tc[indRange]), "o", color="C1")
ax1.plot(tc[condition], np.zeros_like(tc[condition]), "--", color="gray")
ax1.legend(loc="best", frameon=False)
fig1.savefig(f"DCB-P_err-tb-{sigma_ii:d}-{sigma_mi:d}.svg", format="svg")
plt.close(fig1)

res = np.array(res)
fig1 = plt.figure(num=1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.errorbar(np.arange(1, 10), res[:, 0], res[:, 1], capsize=5, label=f"CC")
ax1.plot(np.arange(1, 10), res_Gc_SBT, "o", label="Gc at point")
ax1.plot(np.arange(1, 10), G_oneTime*np.ones_like(np.arange(1, 10)), "--", label=f"BTF")
# ax1.plot(np.arange(1, 10), 1.3*np.ones_like(np.arange(1, 10)), "--", label=f"SiO2/SiO2")
Gc_Range = [np.min(res_Gc_SBT), np.max(res_Gc_SBT)]
Gc_scale = Gc_Range[1] - Gc_Range[0]
ax1.set_ylim(top=G_oneTime+0.5*5*Gc_scale, bottom=G_oneTime-0.5*5*Gc_scale)
ax1.legend(loc="best", frameon=False)
fig1.savefig(f"DCB-Gc-{sigma_ii:d}-{sigma_mi:d}.svg", format="svg")
plt.close(fig1)

