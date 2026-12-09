import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from scipy.stats import linregress
from scipy.signal import find_peaks, detrend, savgol_filter
matplotlib.use("Agg")


def fft_aP(a, P, filename, a_peak, P_peak, da_peak):
    '''
    分析DCB结果中锯齿状特征的特征波长
    :param a: 裂纹长度
    :param P: 载荷
    :param filename: 图片文件前缀
    :param a_peak: 裂纹长度局部最大值
    :param P_peak: 载荷局部最大值
    :param da_peak: 忘了
    :return:
    '''
    # ---------- 1. 保证 a 均匀采样 ----------
    da = np.median(np.diff(a))
    if not np.allclose(np.diff(a), da, rtol=1e-3, atol=1e-12 * da):
        a_u = np.arange(a.min(), a.max(), da)
        P_u = np.interp(a_u, a, P)  # 线性插值到均匀网格
        a, P = a_u, P_u

    N = len(P)
    L = N * da  # 总长度（a 单位）
    print(f"N={N}, da={da:.4g}, L={L:.4g}")

    # ---------- 2. 去趋势 + 去均值（关键！） ----------
    # P_d = detrend(P - P.mean())  # 去掉 DC 和线性漂移
    # 若漂移复杂，可 detrend(type='linear') 后再手动去二次趋势
    def sg_baseline(P, win, poly=2):
        if win % 2 == 0: win += 1
        return savgol_filter(P, win, poly)

    # 关键：win 要 > 3~5 × 目标周期对应的点数
    lam_pts = 5e-4 / da  # 目标波长对应的采样点数
    win = int(5 * lam_pts) | 1  # 取奇数
    P_d = P - sg_baseline(P, win)

    # ---------- 3. 加窗，减少频谱泄漏 ----------
    win = np.hanning(N)
    P_w = P_d * win

    # ---------- 4. FFT ----------
    P_fft = np.fft.rfft(P_w)
    freq = np.fft.rfftfreq(N, d=da)  # 单位 1/a，freq[0]=0
    amp = np.abs(P_fft) * 2 / win.sum()  # 归一化幅度
    amp[0] /= 2  # DC 修正

    # ---------- 5. 找主频峰 ----------
    pk, _ = find_peaks(amp, prominence=0.1 * amp.max())  # 抗噪
    i_main = pk[np.argmax(amp[pk])]
    f_main = freq[i_main]
    lam = 1.0 / f_main
    print(f"主波长 λ ≈ {lam:.6g}  (f={f_main:.6g})")

    # ---------- 6. 抛物线插值精化（亚 bin 精度） ----------
    if 0 < i_main < len(amp) - 1:
        y0, y1, y2 = amp[i_main - 1], amp[i_main], amp[i_main + 1]
        d_bin = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
        df = freq[1] - freq[0]
        f_ref = freq[i_main] + d_bin * df
        print(f"插值精化 λ = {1 / f_ref:.6g}")

    # ---------- 7. 零填充（细化频率网格，不提高真实分辨率） ----------
    N_pad = 2 ** int(np.ceil(np.log2(N))) * 8
    freq2 = np.fft.rfftfreq(N_pad, d=da)
    amp2 = np.abs(np.fft.rfft(P_w, n=N_pad)) * 2 / win.sum()
    i2 = np.argmax(amp2[1:]) + 1
    print(f"零填充 λ   = {1 / freq2[i2]:.6g}")

    # ---------- 8. 画图（以波长为横轴更直观） ----------
    fig, ax = plt.subplots(2, 1, figsize=(9, 7))
    ax[0].plot(a, P_w, lw=1)
    # ax[0].plot(a_peak, P_peak, "o", markersize=0.2)
    ax[0].set_xlabel('a (m)')
    ax[0].set_ylabel('P_bar (N)')
    ax[0].set_title('P_bar(a)')

    mask = freq > 0
    lambda_a = 1 / freq[mask]
    amp_a = amp[mask]
    condition = lambda_a < 0.01
    ax[1].plot(lambda_a[condition], amp_a[condition], '-')
    # ax[1].axvline(da_peak, color='r', ls='--', label=f'λ={da_peak:.6g}')
    ax[1].axvline(lam, color='r', ls='--', label=f'λ={lam:.4g}')
    ax[1].set_xscale('log')
    ax[1].set_xlabel('wavelength (m)')
    ax[1].set_ylabel('amplitude')
    ax[1].legend()
    ax[1].grid(alpha=.3)
    plt.tight_layout()
    plt.show()
    fig.savefig(filename + "-fft.svg", format="svg")
    plt.close(fig)


# given variables
E = 169e9  # Pa  杨氏模量
tw = 1.55e-3 / 2  # m  模型厚度（单边）
B = 4e-3  # m  模型宽度
I = B*(tw**3)/12  # 单边机型惯性矩
C = (3/2)**(2/3) / (B * (E*I)**(1/3))  # 比例系数

filename = "2#03-fusion"  # 数据文件名前缀
data = np.loadtxt(filename+".csv", skiprows=2, delimiter=",")
P = data[:, 2]  # N  载荷
tb = data[:, 1]*1e-6  # m  开口位移
ind_maxP = np.argmax(P)
condition = tb > tb[ind_maxP]  # 基于峰值载荷截断数据
# condition = tb > 0.00027
P = P[condition]
tb = tb[condition]

# 寻找锯齿状尖端位置 （可忽略）
idx_max, props_max = find_peaks(
    P,
    prominence=None,   # 可设最小显著性，过滤噪声小峰
    distance=2,     # 可设相邻峰最小间隔（采样点数）
    height=None,       # 可设最小峰高
    plateau_size=None  # 平台处理（见下）
)
# 画载荷-位移图
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.plot(tb, P)
# ax1.plot(tb[idx_max], P[idx_max], "o")
ax1.legend(loc='best', frameon=False)
fig1.savefig(filename+"-load.svg", format="svg")
plt.close(fig1)

# 全局拟合
lr = linregress(1/P**2, tb)
c_lin = lr.intercept
K = lr.slope
G_oneTime = (K * C**(3/2))**(2/3)
print(lr.rvalue**2)

tc = tb - c_lin
Gc = C * P**(4/3) * tc**(2/3)
G = np.mean(Gc)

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
fig1.savefig(f"DCB-P-tb-{filename:s}.svg", format="svg")
plt.close(fig1)

fig1 = plt.figure(num=1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
condition = (tc > tc[-1]*0.09) & (tc < tc[-1]*0.91)
ax1.plot(tc[condition], (np.sqrt(K/tc[condition])-P[condition])/np.sqrt(K/tc[condition]), color="C0")
ax1.plot(tc[indRange], (np.sqrt(K/tc[indRange])-P[indRange])/np.sqrt(K/tc[indRange]), "o", color="C1")
ax1.plot(tc[condition], np.zeros_like(tc[condition]), "--", color="gray")
ax1.legend(loc="best", frameon=False)
fig1.savefig(f"DCB-P_err-tb-{filename:s}.svg", format="svg")
plt.close(fig1)

res = np.array(res)
fig1 = plt.figure(num=1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.errorbar(np.arange(1, 10), res[:, 0], res[:, 1], capsize=5, label=f"CC")
ax1.plot(np.arange(1, 10), res_Gc_SBT, "o", label="Gc at point")
ax1.plot(np.arange(1, 10), G_oneTime*np.ones_like(np.arange(1, 10)), "--", label=f"BTF")
Gc_Range = [np.min(res_Gc_SBT), np.max(res_Gc_SBT)]
Gc_scale = Gc_Range[1] - Gc_Range[0]
ax1.set_ylim(top=G_oneTime+0.5*5*Gc_scale, bottom=G_oneTime-0.5*5*Gc_scale)
ax1.legend(loc="best", frameon=False)
fig1.savefig(f"DCB-Gc-{filename:s}.svg", format="svg")
plt.close(fig1)

#  基于SBT计算Gc曲线 vs 基于全部数据一次拟合计算值G_oneTime
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.plot(tb, Gc)
ax1.plot(tb, G_oneTime*np.ones_like(tb), "--")
ax1.legend(loc='best', frameon=False)
fig1.savefig(filename+"-Gc.svg", format="svg")
plt.close(fig1)

# 画裂纹长度-开口位移关系
a_SBT = (3*E*I*tc/(2*P))**(1/3)
a_blade = (3/2)**(1/2) * B**(-1/4) * (E*I)**(1/4) * G**(-1/4) * tc**(1/2)
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.plot(tb, a_SBT, label="SBT")
# ax1.plot(tb[idx_max], a_SBT[idx_max], 'o', label="SBT-peak")
ax1.plot(tb, a_blade, label="BLADE")
# ax1.plot(tb[idx_max], a_blade[idx_max], 'o', label="BLADE-peak")
ax1.legend(loc='best', frameon=False)
fig1.savefig(filename+"-a.svg", format="svg")
plt.close(fig1)

# 画载荷-裂纹长度关系
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.plot(a_SBT, P, label="SBT")
P_a_SBT = B**(1/2) * (E*I)**(1/2) * G**(1/2) / a_SBT
ax1.plot(a_SBT, P_a_SBT, label="SBT-fit")
ax1.plot(a_blade, P, label="BLADE")
P_a_blade = B**(1/2) * (E*I)**(1/2) * G**(1/2) / a_blade
ax1.plot(a_blade, P_a_blade, label="BLADE-fit")
ax1.legend(loc='best', frameon=False)
fig1.savefig(filename+"-P-a.svg", format="svg")
plt.close(fig1)

# one time fitting

cutInds = np.arange(0, P.shape[0], 1)
res = []
r2s = []
for i in range(len(cutInds)):
    cutInd = cutInds[i]
    lr = linregress(1 / P[cutInd:] ** 2, tb[cutInd:])
    c_lin = lr.intercept
    K = lr.slope
    G_oneTime = (K * C ** (3 / 2)) ** (2 / 3)
    r2 = lr.rvalue**2
    res.append(G_oneTime)
    r2s.append(r2)
fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.plot(cutInds/np.max(cutInds), P)
ax2 = ax1.twinx()
ax2.plot(cutInds/np.max(cutInds), res, color="C1")
ax1.legend(loc='best', frameon=False)
fig1.savefig(filename+"-G_one_time-cut.svg", format="svg")
plt.close(fig1)

fig1 = plt.figure(1, figsize=(8, 6))
ax1 = fig1.add_axes((0.15, 0.1, 0.8, 0.8))
ax1.plot((cutInds/np.max(cutInds))[:500], res[:500])
ax2 = ax1.twinx()
ax2.plot((cutInds/np.max(cutInds))[:500], r2s[:500], color="C1")
ax1.legend(loc='best', frameon=False)
fig1.savefig(filename+"-G_one_time-r2-cut.svg", format="svg")
plt.close(fig1)


# condition_a = a_SBT > 0
# dP_a_SBT = P-P_a_SBT
# idx_max, props_max = find_peaks(
#     P,
#     prominence=None,   # 可设最小显著性，过滤噪声小峰
#     distance=None,     # 可设相邻峰最小间隔（采样点数）
#     height=0.1,       # 可设最小峰高
#     plateau_size=None  # 平台处理（见下）
# )
# x = a_SBT[idx_max]
# da_SBT_peak = (x[-1] - x[0]) / (len(x) - 1)
# print(f"SBT, da_peak: {da_SBT_peak:.6f}")
# fft_aP(a_SBT[condition_a], P[condition_a], filename+"-P-SBT", x, dP_a_SBT[idx_max], da_SBT_peak)
#
# condition_a = a_blade > 0
# dP_a_blade = P-P_a_blade
# # fft_aP(a_blade[condition_a], dP_a_blade[condition_a], filename+"-P-BLADE")
# x = a_blade[idx_max]
# da_blade_peak = (x[-1] - x[0]) / (len(x) - 1)
# print(f"BLADE, da_peak: {da_blade_peak:.6f}")
# fft_aP(a_blade[condition_a], P[condition_a], filename+"-P-BLADE", x, dP_a_blade[idx_max], da_blade_peak)

