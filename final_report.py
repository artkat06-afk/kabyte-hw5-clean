import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from scraper import scrape_listings
import requests
import os
from dotenv import load_dotenv


load_dotenv()
print("DEBUG: YC_API_KEY =", os.getenv("YC_API_KEY"))
print("DEBUG: YC_FOLDER_ID =", os.getenv("YC_FOLDER_ID"))


YC_FOLDER_ID = "b1grbupmjg8mofois6i0"
YC_API_KEY = os.getenv("YC_API_KEY")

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


def call_yandex_gpt(prompt):
    url = "https://llm.api.cloud.yandex.net/foundationModels/v1/completion"
    headers = {
        "Authorization": f"Api-Key {YC_API_KEY}",
        "Content-Type": "application/json"
    }

    data = {
        "modelUri": f"gpt://{YC_FOLDER_ID}/yandexgpt-lite",
        "completionOptions": {
            "stream": False,
            "temperature": 0.7,
            "maxTokens": 300
        },
        "messages": [
            {
                "role": "user",
                "text": prompt
            }
        ]
    }

    print("Отправка запроса к Yandex GPT...")
    response = requests.post(url, headers=headers, json=data)

    if response.status_code == 200:
        result = response.json()
        return result['result']['alternatives'][0]['message']['text']
    else:
        print(f"Ошибка: {response.status_code}")
        print(response.text)
        return None


def generate_report(apartment_id):
    apartment = df[df['id'] == apartment_id].iloc[0]

    query = f"квартира похожая на {apartment['address']} с ценой {apartment['price']}"
    similar = search_similar(query, top_k=2)

    prompt = f"""
Ты эксперт по недвижимости. Оцени сделку.

Квартира:
- Адрес: {apartment['address']}
- Цена: {apartment['price']} рублей
- Площадь: {apartment['area']} кв.м.
- Этаж: {apartment['floor']} из {apartment['total_floors']}

Похожие квартиры:
{similar['documents'][0][0]}

Ответь на русском кратко (3-4 предложения):
1. Выгодная ли сделка?
2. Какие плюсы?
3. Какие минусы?
"""

    print("\n" + "=" * 50)
    print(f"ОТЧЁТ ПО КВАРТИРЕ {apartment_id}")
    print("=" * 50)
    print(f"Адрес: {apartment['address']}")
    print(f"Цена: {apartment['price']} руб.")
    print(f"Площадь: {apartment['area']} кв.м.")
    print(f"Этаж: {apartment['floor']} из {apartment['total_floors']}")

    llm_answer = call_yandex_gpt(prompt)

    if llm_answer:
        print("\nОЦЕНКА YANDEX GPT:")
        print("-" * 40)
        print(llm_answer)
        print("-" * 40)
    else:
        print("\nОЦЕНКА (простая):")
        avg_price = df['price'].mean()
        if apartment['price'] < avg_price:
            print("Сделка выгодная. Цена ниже средней.")
        else:
            print("Цена выше средней. Рекомендуется торг.")


if __name__ == "__main__":
    generate_report(1)