import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader
import os

# Импортируем нашу модель и датасет
from src.model.slai_model import SLAIModel
# from src.engine.dataset import ConversationDataset # Если используешь наш старый датасет

# --- НАСТРОЙКИ ---
CONFIG = {
    "vocab_size": 12000,      # Размер словаря (должен совпадать с токенизатором!)
    "d_model": 256,           # Размер эмбеддингов (мы увеличили с 128 до 256)
    "n_heads": 8,             # Количество голов внимания
    "n_layers": 6,            # Количество слоев
    "max_seq_len": 128,       # Максимальная длина текста
    "batch_size": 2,          # Маленький батч для экономии памяти
    "grad_accum_steps": 8,    # Градиентная аккумуляция (эффективный батч = 16)
    "epochs": 50,             # Количество эпох обучения
    "lr": 3e-4,               # Скорость обучения
    "device": "cuda" if torch.cuda.is_available() else "cpu"
}

print(f"Обучение будет проходить на: {CONFIG['device'].upper()}")

# --- ПОДГОТОВКА ДАННЫХ (Заглушка для теста) ---
# В реальности ты загружаешь свои диалоги из JSONL
# Здесь мы создаем фейковые данные, чтобы проверить, что цикл работает
class DummyDataset(torch.utils.data.Dataset):
    def __len__(self): return 100 # 100 примеров
    def __getitem__(self, i):
        # Случайные токены от 0 до vocab_size
        input_ids = torch.randint(0, CONFIG["vocab_size"], (CONFIG["max_seq_len"],))
        # Для авторегрессии labels — это сдвинутые input_ids
        labels = input_ids.clone()
        labels[:-1] = input_ids[1:]
        labels[-1] = -100 # Последний токен не предсказываем
        return {"input_ids": input_ids, "labels": labels, "padding_mask": torch.zeros(CONFIG["max_seq_len"], dtype=torch.bool)}

train_dataset = DummyDataset()
train_loader = DataLoader(train_dataset, batch_size=CONFIG["batch_size"], shuffle=True)

# --- ИНИЦИАЛИЗАЦИЯ МОДЕЛИ ---
model = SLAIModel(
    vocab_size=CONFIG["vocab_size"],
    d_model=CONFIG["d_model"],
    n_heads=CONFIG["n_heads"],
    n_layers=CONFIG["n_layers"],
    max_seq_len=CONFIG["max_seq_len"]
).to(CONFIG["device"])

optimizer = AdamW(model.parameters(), lr=CONFIG["lr"])
criterion = nn.CrossEntropyLoss(ignore_index=-100) # Игнорируем паддинги

# --- ЦИКЛ ОБУЧЕНИЯ ---
model.train()
for epoch in range(CONFIG["epochs"]):
    total_loss = 0
    optimizer.zero_grad()
    
    for step, batch in enumerate(train_loader):
        input_ids = batch["input_ids"].to(CONFIG["device"])
        labels = batch["labels"].to(CONFIG["device"])
        padding_mask = batch["padding_mask"].to(CONFIG["device"])
        
        # Прямой проход
        logits = model(input_ids, padding_mask)
        
        # Считаем ошибку (Loss)
        # logits: [B, T, vocab] -> [B*T, vocab]
        # labels: [B, T] -> [B*T]
        loss = criterion(logits.view(-1, logits.size(-1)), labels.view(-1))
        loss = loss / CONFIG["grad_accum_steps"]
        
        # Обратный проход
        loss.backward()
        total_loss += loss.item() * CONFIG["grad_accum_steps"]
        
        # Обновляем веса (каждые N шагов)
        if (step + 1) % CONFIG["grad_accum_steps"] == 0:
            optimizer.step()
            optimizer.zero_grad()
            
    avg_loss = total_loss / len(train_loader)
    print(f"Эпоха {epoch+1}/{CONFIG['epochs']} | Ошибка (Loss): {avg_loss:.4f}")
    
    # Сохраняем модель каждые 10 эпох
    if (epoch + 1) % 10 == 0:
        os.makedirs("checkpoints", exist_ok=True)
        torch.save(model.state_dict(), f"checkpoints/slai_epoch_{epoch+1}.pt")
        print(f"Модель сохранена в checkpoints/slai_epoch_{epoch+1}.pt")

print("Обучение завершено!")
