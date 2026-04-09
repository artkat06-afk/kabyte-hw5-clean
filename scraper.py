import requests
import boto3
import os
from dotenv import load_dotenv

load_dotenv()

s3_client = boto3.client(
    "s3",
    endpoint_url=os.getenv("S3_ENDPOINT_URL"),
    aws_access_key_id=os.getenv("S3_ACCESS_KEY"),
    aws_secret_access_key=os.getenv("S3_SECRET_KEY"),
)

BUCKET_NAME = os.getenv("BUCKET_NAME")


def upload_photo_to_s3(image_url, object_id, photo_index):
    """Загружает фото в S3 и возвращает S3 URI"""
    try:
        response = requests.get(image_url, timeout=10)
        if response.status_code != 200:
            return None

        key = f"photos/{object_id}/{photo_index}.jpg"

        s3_client.put_object(
            Bucket=BUCKET_NAME,
            Key=key,
            Body=response.content,
            ContentType="image/jpeg",
        )

        return f"s3://{BUCKET_NAME}/{key}"
    except Exception as e:
        print(f"Ошибка загрузки {image_url}: {e}")
        return None


def scrape_listings():
    """Парсинг данных о недвижимости"""
    # ВРЕМЕННЫЕ ТЕСТОВЫЕ ДАННЫЕ
    listings = [
        {
            "id": 1,
            "price": 5000000,
            "area": 45.5,
            "floor": 3,
            "total_floors": 9,
            "address": "ул. Ленина, 10",
            "photo_urls": [
                "https://images.unsplash.com/photo-1560448204-e02f11c3d0e2",
                "https://images.unsplash.com/photo-1560185008-5a0f5e2c6f2d"
            ]
        },
        {
            "id": 2,
            "price": 8500000,
            "area": 67.2,
            "floor": 5,
            "total_floors": 12,
            "address": "пр. Мира, 25",
            "photo_urls": [
                "https://images.unsplash.com/photo-1560185008-5a0f5e2c6f2e"
            ]
        },
        {
            "id": 3,
            "price": 12500000,
            "area": 89.3,
            "floor": 7,
            "total_floors": 10,
            "address": "ул. Пушкина, 15",
            "photo_urls": []
        }
    ]
    return listings