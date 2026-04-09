import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from scraper import scrape_listings
import requests
import os
from dotenv import load_dotenv

load_dotenv()

print("Загрузка модели эмбеддингов...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

print("Парсинг данных...")
listings = scrape_listings()
df = pd.DataFrame(listings)


def create_description(row):
    text = f"Адрес: {row['address']}. Цена: {row['price']} рублей. Площадь: {row['area']} кв.м. Этаж: {row['floor']} из {row['total_floors']}."
    return text


df['description'] = df.apply(create_description, axis=1)

print("Создание эмбеддингов...")
embeddings = model.encode(df['description'].tolist())

print("Создание векторной базы ChromaDB...")
client = chromadb.PersistentClient(path="./chroma_db")
try:
    client.delete_collection("apartments")
except:
    pass
collection = client.create_collection("apartments")

print("Добавление данных в базу...")
for i, row in df.iterrows():
    collection.add(
        embeddings=[embeddings[i].tolist()],
        metadatas=[{
            "id": row['id'],
            "price": row['price'],
            "area": row['area'],
            "address": row['address']
        }],
        documents=[row['description']],
        ids=[str(row['id'])]
    )

print(f"Готово. Добавлено {len(df)} квартир")


def search_similar(query_text, top_k=3):
    query_embedding = model.encode([query_text])
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k
    )
    return results


def call_huggingface_llm(prompt):
    api_url = "https://router.huggingface.co/hf-inference/models/mistralai/Mistral-7B-Instruct-v0.1"
    headers = {"Authorization": f"Bearer {os.getenv('HF_TOKEN')}"}
    payload = {
        "inputs": f"<s>[INST] {prompt} [/INST]",
        "parameters": {"max_new_tokens": 300, "temperature": 0.7}
    }

    print("Отправка запроса к LLM (Hugging Face)...")
    response = requests.post(api_url, headers=headers, json=payload)

    if response.status_code == 200:
        result = response.json()
        full_text = result[0]['generated_text']
        answer = full_text.split("[/INST]")[-1].strip()
        return answer
    else:
        print(f"Ошибка API: {response.status_code}")
        print(response.text)
        return None


def generate_report(apartment_id):
    apartment = df[df['id'] == apartment_id].iloc[0]

    query = f"квартира похожая на {apartment['address']} с ценой {apartment['price']}"
    similar = search_similar(query, top_k=2)

    prompt = f"""
Ты эксперт по недвижимости. Оцени сделку.

Квартира для оценки:
- Адрес: {apartment['address']}
- Цена: {apartment['price']} рублей
- Площадь: {apartment['area']} кв.м.
- Этаж: {apartment['floor']} из {apartment['total_floors']}

Похожие квартиры на рынке:
{similar['documents'][0][0]}
{similar['documents'][0][1] if len(similar['documents'][0]) > 1 else ''}

Ответь на русском языке кратко (3-4 предложения):
1. Выгодная ли эта сделка?
2. Какие плюсы?
3. Какие минусы?
"""

    print("\n" + "=" * 50)
    print(f"ОТЧЁТ ПО КВАРТИРЕ {apartment_id}")
    print("=" * 50)
    print(f"Адрес: {apartment['address']}")
    print(f"Цена: {apartment['price']} руб.")
    print(f"Площадь: {apartment['area']} кв.м.")

    llm_answer = call_huggingface_llm(prompt)

    if llm_answer:
        print("\nОЦЕНКА LLM:")
        print(llm_answer)
    else:
        print("\nLLM недоступен. Использую простую оценку.")
        avg_price = df['price'].mean()
        if apartment['price'] < avg_price:
            print("Сделка выгодная. Цена ниже средней.")
        else:
            print("Цена выше средней. Рекомендуется торг.")


if __name__ == "__main__":
    generate_report(1)