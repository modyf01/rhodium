import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import time
import psutil
import os
from rhodium import RhodiumV40  # Importujemy Twoją architekturę

# --- KONFIGURACJA EKSPERYMENTU ---
VOCAB_SIZE = 128  # Mały słownik (liczby 0-127)
DIM = 256  # Mały wymiar dla szybkości demo
HEADS = 8
DEPTH = 4  # Płytki model do demo
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Specjalne tokeny
NEEDLE_MARKER = 100  # Token oznaczający "Tu jest igła"
QUERY_MARKER = 101  # Token oznaczający "Pytanie"
THINK_START = 126
THINK_END = 127


def get_vram_usage():
    if torch.cuda.is_available():
        return torch.cuda.memory_allocated() / 1024 ** 2  # MB
    else:
        return psutil.Process(os.getpid()).memory_info().rss / 1024 ** 2


def generate_data(batch_size, seq_len, needle_val=None):
    """
    Generuje siano (losowe liczby) z ukrytą igłą.
    Format: [Szum...] [MARKER] [IGŁA] [Szum...] [QUERY]
    """
    # 1. Generujemy szum
    data = torch.randint(0, 99, (batch_size, seq_len)).to(DEVICE)

    # 2. Wstawiamy igłę w losowe miejsce (w pierwszej połowie)
    if needle_val is None:
        needle_val = torch.randint(0, 99, (batch_size, 1)).to(DEVICE)
    else:
        needle_val = torch.tensor([[needle_val]] * batch_size).to(DEVICE)

    insert_idx = torch.randint(0, seq_len // 2, (1,)).item()

    # Wstawiamy znacznik i igłę
    data[:, insert_idx] = NEEDLE_MARKER
    data[:, insert_idx + 1] = needle_val.squeeze()

    # 3. Na końcu dodajemy zapytanie
    # Pytanie to: [QUERY_MARKER] -> Oczekiwana odpowiedź: [IGŁA]
    query = torch.tensor([[QUERY_MARKER]] * batch_size).to(DEVICE)

    # Budujemy input (bez odpowiedzi na końcu, model ma ją zgadnąć)
    x = torch.cat([data, query], dim=1)

    # Target to to samo, przesunięte o 1
    y = torch.cat([data[:, 1:], query, needle_val], dim=1)  # Ostatni element to igła

    return x, y, needle_val


def train_model(model, steps=500):
    """
    Szybki trening, żeby model zrozumiał zadanie.
    Uczymy go używać <think> do zapamiętywania.
    """
    print(f"\n--- Rozpoczynanie Mikro-Treningu ({steps} kroków) ---")
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    model.train()

    # W treningu wymuszamy sekwencję z myśleniem:
    # Input: ... MARKER VAL ... QUERY <think> (myśl) </think> VAL
    # Dla uproszczenia demo uczymy go standardowo next-token prediction
    # Architektura V40 sama powinna nauczyć się używać pamięci.

    losses = []

    for i in range(steps):
        # Krótki kontekst do nauki mechaniki (np. 128 tokenów)
        x, y, _ = generate_data(batch_size=16, seq_len=64)

        # Forward
        logits = model(x)

        # Loss tylko na ostatnim tokenie (czy zgadł igłę?)
        # Albo na całości. Dla stabilności uczymy na całości.
        loss = F.cross_entropy(logits.view(-1, VOCAB_SIZE), y.view(-1))

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if i % 50 == 0:
            print(f"Step {i}: Loss {loss.item():.4f}")
            losses.append(loss.item())

    return losses


def run_needle_test(model):
    print("\n--- Rozpoczynanie Testu 'Needle in a Haystack' ---")
    model.eval()

    lengths = [100, 500, 1000, 2000, 4000]  # Długości sekwencji do przetestowania
    # Uwaga: na CPU/małym GPU zmniejsz te wartości jeśli będzie wolno

    vram_usage = []
    accuracies = []
    times = []

    # Aby V40 działało, musimy wymusić użycie generate() z logiką myślenia
    # Symulujemy input: [Siano...] [Pytanie]
    # Model powinien wygenerować: <think>...COMMIT...</think> [Odpowiedź]

    for seq_len in lengths:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        base_mem = get_vram_usage()

        # 1. Przygotuj dane (1 próbka)
        needle = 42
        # Generujemy sam kontekst bez targetu
        data, _, _ = generate_data(batch_size=1, seq_len=seq_len, needle_val=needle)

        # Ucinamy target z końca, zostawiamy [QUERY]
        input_ids = data  # data ma już query na końcu

        start_time = time.time()

        # 2. Uruchom Generowanie (z mechanizmem V40)
        # Generujemy np. 50 tokenów (żeby miał czas pomyśleć)
        try:
            output = model.generate(input_ids, max_new_tokens=30)
        except Exception as e:
            print(f"Błąd przy len={seq_len}: {e}")
            break

        end_time = time.time()

        # 3. Analiza
        peak_mem = torch.cuda.max_memory_allocated() / 1024 ** 2 if torch.cuda.is_available() else 0
        added_mem = peak_mem - base_mem

        # Sprawdź czy igła (42) jest w wygenerowanej odpowiedzi
        # Odpowiedź jest po input_ids
        generated_part = output[0, input_ids.shape[1]:]

        # Szukamy liczby 42 w wygenerowanych tokenach
        found = (generated_part == needle).any().item()

        print(f"Len: {seq_len} | Found: {found} | Time: {end_time - start_time:.2f}s | VRAM Delta: {added_mem:.2f} MB")

        vram_usage.append(added_mem)
        accuracies.append(1 if found else 0)
        times.append(end_time - start_time)

    return lengths, vram_usage, accuracies


def plot_results(lengths, vram, acc):
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color = 'tab:red'
    ax1.set_xlabel('Sequence Length (Tokens)')
    ax1.set_ylabel('VRAM Usage (MB)', color=color)
    ax1.plot(lengths, vram, color=color, marker='o', label='Rhodium V40 VRAM')
    ax1.tick_params(axis='y', labelcolor=color)
    ax1.grid(True)

    ax2 = ax1.twinx()
    color = 'tab:blue'
    ax2.set_ylabel('Retrieval Accuracy (0-1)', color=color)
    ax2.plot(lengths, acc, color=color, marker='x', linestyle='--', label='Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)

    plt.title('Rhodium V40: Infinite Context Experiment')
    plt.tight_layout()
    plt.show()  # Lub plt.savefig('results.png')


if __name__ == "__main__":
    # 1. Inicjalizacja
    print(f"Initializing V40 (Dim={DIM}, Heads={HEADS})...")
    model = RhodiumV40(
        vocab_size=VOCAB_SIZE,
        dim=DIM,
        num_heads=HEADS,
        max_depth=DEPTH,
        min_depth=1  # Szybkie gadanie
    ).to(DEVICE)

    # Ustawienie tokenów specjalnych
    model.think_start = THINK_START
    model.think_end = THINK_END

    # 2. Trening (Bootstrapping)
    train_model(model, steps=200)  # Krótki trening dla demo

    # 3. Eksperyment
    lengths, vram, acc = run_needle_test(model)

    # 4. Wyniki
    plot_results(lengths, vram, acc)