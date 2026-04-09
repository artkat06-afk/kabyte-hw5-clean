import pandas as pd
import chromadb
from sentence_transformers import SentenceTransformer
from scraper import scrape_listings

print("Загрузка модели эмбеддингов...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')

print("Парсинг данных...")
listings = scrape_listings()
df = pd.DataFrame(listings)

print("Создание текстовых описаний...")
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

print(f"Готово. Добавлено {len(df)} квартир в ChromaDB")

def search_similar(query_text, top_k=3):
    query_embedding = model.encode([query_text])
    results = collection.query(
        query_embeddings=query_embedding.tolist(),
        n_results=top_k
    )
    return results

print("\nТест поиска:")
test_query = "недорогая квартира в центре"
results = search_similar(test_query)
print(f"Результаты по запросу: {test_query}")
for i, doc in enumerate(results['documents'][0]):
    print(f"{i+1}. {doc}")

print("\nГотово. База сохранена в папке chroma_db")