from embeddings_search import search_similar, df


def generate_report(apartment_id, api_key=None):
    # Находим квартиру по id
    apartment = df[df['id'] == apartment_id].iloc[0]

    # Формируем запрос для поиска похожих
    query = f"квартира похожая на адрес {apartment['address']} с ценой {apartment['price']}"

    # Ищем похожие
    similar = search_similar(query, top_k=3)

    # Выводим отчёт
    print("=" * 50)
    print(f"ОТЧЁТ ПО КВАРТИРЕ №{apartment_id}")
    print("=" * 50)
    print(f"Адрес: {apartment['address']}")
    print(f"Цена: {apartment['price']} руб.")
    print(f"Площадь: {apartment['area']} кв.м.")
    print(f"Этаж: {apartment['floor']} из {apartment['total_floors']}")
    print("\nПОХОЖИЕ ВАРИАНТЫ:")
    for i, doc in enumerate(similar['documents'][0]):
        print(f"{i + 1}. {doc}")

    # Простая оценка сделки
    avg_price = df['price'].mean()
    print("\nОЦЕНКА СДЕЛКИ:")
    if apartment['price'] < avg_price:
        print("Цена ниже средней - выгодная сделка")
    else:
        print("Цена выше или равна средней - проверьте состояние квартиры")

    return {"apartment": apartment, "similar": similar}


if __name__ == "__main__":
    generate_report(1)