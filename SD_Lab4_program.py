import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def expm_custom(M, n_terms=40):
    norm = np.linalg.norm(M, ord=np.inf)
    s = 0
    if norm > 0.5:
        s = max(0, int(np.ceil(np.log2(norm))) + 1)
    A_scaled = M / (2 ** s)

    n = M.shape[0]
    result = np.eye(n)
    term = np.eye(n)
    for k in range(1, n_terms):
        term = term @ A_scaled / k
        result = result + term

    for _ in range(s):
        result = result @ result
    return result


def ss_bez_zer(b0, a1, a0):
    # G(s) = b0 / (s^2 + a1 s + a0)
    A = np.array([[0, 1], [-a0, -a1]])
    B = np.array([[0],[b0]])
    C = np.array([[1, 0]])
    D = np.array([[0]])
    return A, B, C, D


def ss_z_zerami(b2, b1, b0, a1, a0):
    # G(s) = (b2 s^2 + b1 s + b0) / (s^2 + a1 s + a0)
    A = np.array([[0, 1],[-a0, -a1]])
    B = np.array([[0],[1]])
    C = np.array([[b0 - b2 * a0, b1 - b2 * a1]])
    D = np.array([[b2]])
    return A, B, C, D


def hurwitz(a1, a0):
    # s^2 + a1*s + a0 = 0
    delta1 = a1
    delta2 = a1 * a0
    print("Delta1 =", delta1, " Delta2 =", delta2)
    if a1 > 0 and a0 > 0:
        return "uklad stabilny asymptotycznie"
    elif a1 >= 0 and a0 >= 0:
        return "uklad na granicy stabilnosci"
    else:
        return "uklad niestabilny"


def odpowiedz_skokowa(A, B, C, D, t):
    n = A.shape[0]
    dt = t[1] - t[0]
    Mext = np.zeros((n + 1, n + 1))
    Mext[:n, :n] = A * dt
    Mext[:n, n:] = B * dt
    Med = expm_custom(Mext)
    Ad = Med[:n, :n]
    Bd = Med[:n, n:]

    x = np.zeros((n, 1))
    h = np.zeros(len(t))
    h[0] = (C @ x + D).item()
    for i in range(1, len(t)):
        x = Ad @ x + Bd
        h[i] = (C @ x + D).item()
    return h


def odpowiedz_impulsowa(A, B, C, D, t):
    g = np.zeros(len(t))
    for i, ti in enumerate(t):
        eAt = expm_custom(A * ti)
        g[i] = (C @ eAt @ B).item()
    return g


def rysuj(A, B, C, D, tytul, t_end=12, plik=None):
    t = np.linspace(0, t_end, 1000)
    h = odpowiedz_skokowa(A, B, C, D, t)
    g = odpowiedz_impulsowa(A, B, C, D, t)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(t, h)
    ax[0].set_title("Odpowiedz skokowa h(t)")
    ax[0].set_xlabel("t [s]"); ax[0].grid(True, alpha=0.3)
    ax[1].plot(t, g, color="firebrick")
    ax[1].set_title("Odpowiedz impulsowa g(t)")
    ax[1].set_xlabel("t [s]"); ax[1].grid(True, alpha=0.3)
    fig.suptitle(tytul)
    fig.tight_layout()
    if plik is None:
        plik = "wykres_odpowiedzi.png"
    fig.savefig(plik, dpi=150, bbox_inches="tight")
    print(f"Wykres zapisany do: {plik}")
    plt.close(fig)


if __name__ == "__main__":
    print("Wybierz wariant transmitancji:")
    print("  1 - bez zer:   G(s) = b0 / (s^2 + a1 s + a0)")
    print("  2 - z zerami:  G(s) = (b2 s^2 + b1 s + b0) / (s^2 + a1 s + a0)")
    wariant = input("Twoj wybor (1/2): ")

    if wariant == "1":
        b0 = float(input("b0 = "))
        a1 = float(input("a1 = "))
        a0 = float(input("a0 = "))
        A, B, C, D = ss_bez_zer(b0, a1, a0)
    else:
        b2 = float(input("b2 = "))
        b1 = float(input("b1 = "))
        b0 = float(input("b0 = "))
        a1 = float(input("a1 = "))
        a0 = float(input("a0 = "))
        A, B, C, D = ss_z_zerami(b2, b1, b0, a1, a0)

    print("\nMacierze przestrzeni stanow:")
    print("A =\n", A)
    print("B =", B.ravel())
    print("C =", C.ravel())
    print("D =", D.ravel())
    print("Bieguny ukladu:", np.linalg.eigvals(A))

    print("\nBadanie stabilnosci (kryterium Hurwitza):")
    print(hurwitz(a1, a0))

    rysuj(A, B, C, D, "Odpowiedzi czasowe ukladu")
    print("  2 - z zerami:  G(s) = (b2 s^2 + b1 s + b0) / (s^2 + a1 s + a0)")
    wariant = input("Twoj wybor (1/2): ")

    if wariant == "1":
        b0 = float(input("b0 = "))
        a1 = float(input("a1 = "))
        a0 = float(input("a0 = "))
        A, B, C, D = ss_bez_zer(b0, a1, a0)
    else:
        b2 = float(input("b2 = "))
        b1 = float(input("b1 = "))
        b0 = float(input("b0 = "))
        a1 = float(input("a1 = "))
        a0 = float(input("a0 = "))
        A, B, C, D = ss_z_zerami(b2, b1, b0, a1, a0)

    print("\nMacierze przestrzeni stanow:")
    print("A =\n", A)
    print("B =", B.ravel())
    print("C =", C.ravel())
    print("D =", D.ravel())
    print("Bieguny ukladu:", np.linalg.eigvals(A))

    print("\nBadanie stabilnosci (kryterium Hurwitza):")
    print(hurwitz(a1, a0))

    rysuj(A, B, C, D, "Odpowiedzi czasowe ukladu")
