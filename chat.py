from transformers import pipeline

print("Загрузка модели (это может занять пару минут)...")
# Загружаем компактную модель, которая умеет говорить
chatbot = pipeline("text-generation", model="Qwen/Qwen2.5-0.5B-Instruct")

# Твой вопрос
prompt = "Привет! Расскажи мне короткий анекдот про программистов."

print(f"Ты: {prompt}")
print("ИИ думает...")

# Генерируем ответ
response = chatbot(prompt, max_length=150, num_return_sequences=1)

print(f"ИИ: {response[0]['generated_text']}")
