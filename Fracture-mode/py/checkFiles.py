import numpy as np
import os


def line_contains(path, n, substrings, mode="all"):
    if n < 1:
        return False

    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f, start=1):
            if i == n:
                if mode == "all":
                    return all(s in line for s in substrings)
                else:
                    return any(s in line for s in substrings)
        return False  # 文件不足 n 行


def check_crack_area(sigma_ii, sigma_mi, interface):
    filename = f"../crackarea/crackarea-dmgScan-{sigma_ii:d}-{sigma_mi:d}-{interface:s}.txt"
    if os.path.exists(filename):
        print(f"----crack area {interface:s} exists")

    if line_contains(filename, 1, [f"{sigma_ii:d}", f"{sigma_mi:d}"]):
        print(f"--------line 1 ok")
    else:
        print(f"--------line 1 bad")
        raise ValueError("incorrect mph")

    if line_contains(filename, 4, [f"{interface:s}"]):
        print(f"--------line 4 ok")
    else:
        print(f"--------line 4 bad")
        raise ValueError("incorrect interface")

    if line_contains(filename, 5, [f"0.01", "0.5", "0.99", "0.999"]):
        print(f"--------line 5 ok")
    else:
        print(f"--------line 5 bad")
        raise ValueError("incorrect calculation")

    data = np.loadtxt(filename, skiprows=5)
    if data.shape[1] == 5:
        print(f"--------# column ok")
    else:
        print(f"--------# column bad")
        raise ValueError("incorrect column number")


def check_crack_length(sigma_ii, sigma_mi):
    filename = f"../cracklength/crackfront-main-load-{sigma_ii:d}-{sigma_mi:d}.txt"
    if os.path.exists(filename):
        print(f"----crack length exists")

    if line_contains(filename, 1, [f"{sigma_ii:d}", f"{sigma_mi:d}"]):
        print(f"--------line 1 ok")
    else:
        print(f"--------line 1 bad")
        raise ValueError("incorrect mph")

    if line_contains(filename, 5, [f"0.01", "X"]):
        print(f"--------line 5 ok")
    else:
        print(f"--------line 5 bad")
        raise ValueError("incorrect calculation")

    data = np.loadtxt(filename, skiprows=5)
    if data.shape[1] == 2:
        print(f"--------# column ok")
    else:
        print(f"--------# column bad")
        raise ValueError("incorrect column number")


def check_RFz(sigma_ii, sigma_mi):
    filename = f"../RFz/RFz-load-{sigma_ii:d}-{sigma_mi:d}.txt"
    if os.path.exists(filename):
        print(f"----RFz exists")

    if line_contains(filename, 1, [f"{sigma_ii:d}", f"{sigma_mi:d}"]):
        print(f"--------line 1 ok")
    else:
        print(f"--------line 1 bad")
        raise ValueError("incorrect mph")

    if line_contains(filename, 5, ["RFz"]):
        print(f"--------line 5 ok")
    else:
        print(f"--------line 5 bad")
        raise ValueError("incorrect calculation")

    data = np.loadtxt(filename, skiprows=5)
    if data.shape[1] == 2 or data.shape[1] == 4:
        print(f"--------# column ok")
    else:
        print(f"--------# column bad")
        raise ValueError("incorrect column number")


def check_sep(sigma_ii, sigma_mi):
    filename = f"../sep/sep-load-{sigma_ii:d}-{sigma_mi:d}.txt"
    if os.path.exists(filename):
        print(f"----RFz exists")

    if line_contains(filename, 1, [f"{sigma_ii:d}", f"{sigma_mi:d}"]):
        print(f"--------line 1 ok")
    else:
        print(f"--------line 1 bad")
        raise ValueError("incorrect mph")

    if line_contains(filename, 5, ["sep"]):
        print(f"--------line 5 ok")
    else:
        print(f"--------line 5 bad")
        raise ValueError("incorrect calculation")

    data = np.loadtxt(filename, skiprows=5)
    if data.shape[1] == 2:
        print(f"--------# column ok")
    else:
        print(f"--------# column bad")
        raise ValueError("incorrect column number")


sigma_iiRange = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
sigma_miRange = [1, 5, 10, 20, 30, 40, 50]
interfaces = ["mm", "ii", "side", "top", "bot"]

for iSigma_ii in range(len(sigma_iiRange)):
    sigma_ii = sigma_iiRange[iSigma_ii]
    for iSigma_mi in range(len(sigma_miRange)):
        sigma_mi = sigma_miRange[iSigma_mi]
        print(f"checking ii-{sigma_ii:d} mi-{sigma_mi}")

        # check crack area files
        for iInter in range(len(interfaces)):
            interface = interfaces[iInter]
            check_crack_area(sigma_ii, sigma_mi, interface)

        # check crack length files
        check_crack_length(sigma_ii, sigma_mi)

        # check RFz files
        check_RFz(sigma_ii, sigma_mi)

        # check sep files
        check_sep(sigma_ii, sigma_mi)

