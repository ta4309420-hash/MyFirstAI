import torch
import torch.nn as nn
import torch.optim as optim

print("Начинаем обучение нейросети...")

# Данные (числа от 1 до 100)
X = torch.tensor([[i] for i in range(1, 101)], dtype=torch.float32)
Y = torch.tensor([[i % 2] for i in range(1, 101)], dtype=torch.float32) # 0 = четное, 1 = нечетное

# Модель
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(1, 10)
        self.fc2 = nn.Linear(10, 1)

    def forward(self, x):
        x = torch.relu(self.fc1(x))
        x = torch.sigmoid(self.fc2(x))
        return x

model = SimpleNet()
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Обучение
for epoch in range(500): # 500 эпох, чтобы не ждать долго
    optimizer.zero_grad()
    output = model(X)
    loss = criterion(output, Y)
    loss.backward()
    optimizer.step()
    
    if epoch % 100 == 0:
        print(f"Эпоха {epoch}, Ошибка: {loss.item():.4f}")

# Тест
print("\nПроверка:")
test_num = torch.tensor([[7]], dtype=torch.float32)
prediction = model(test_num).item()
print(f"Число 7: {'Нечетное' if prediction > 0.5 else 'Четное'} (уверенность: {prediction:.2f})")

# Сохраняем модель
torch.save(model.state_dict(), "my_ai_model.pth")
print("Модель сохранена в my_ai_model.pth")
