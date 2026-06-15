# Multi-Agent LangGraph (Supervisor Deseni) — Öğrenme Projesi

LangGraph ile **çok-ajanlı (multi-agent)** bir sistemin nasıl kurulduğunu öğreten,
bol Türkçe yorumlu örnek bir proje. OpenAI modelleri (`gpt-4o-mini`) kullanır.

## Sistem ne yapıyor?

**Supervisor (Yönetici)** deseni uygulanmıştır:

- **Supervisor**: Gelen soruyu okur, hangi uzmanın çalışacağına karar verir.
- **Araştırmacı**: Bilgi/araştırma gerektiren işleri yapar (`web_arama` aracı).
- **Matematikçi**: Hesaplama gerektiren işleri yapar (`hesapla` aracı).

```
        START
          |
          v
     +------------+   "arastirmaci"
     | SUPERVISOR | ----------------> [ ARAŞTIRMACI ] --+
     | (yönetici) | ----------------> [ MATEMATİKÇİ ] --+
     +------------+   "matematikci"                     |
          ^   |                                         |
          |   | "FINISH"                                |
          |   v                                         |
          |  END                                        |
          +---------------------------------------------+
            (uzmanlar işi bitince supervisor'a döner)
```

## Dosya yapısı

| Dosya | Açıklama |
|-------|----------|
| `src/tools.py` | Ajanların kullandığı araçlar (hesap makinesi, web arama) |
| `src/graph.py` | State, uzman ajanlar, supervisor ve graph kurulumu |
| `src/main.py`  | Çalıştırma: hazır örnekler + interaktif sohbet |

## Kurulum

1. Sanal ortam zaten oluşturuldu (`venv/`). Paketler kuruludur.

2. API anahtarını ayarla:

```powershell
Copy-Item .env.example .env
```

Sonra `.env` dosyasını açıp `OPENAI_API_KEY` değerine kendi anahtarını yaz.
(Anahtarı buradan alabilirsin: https://platform.openai.com/api-keys)

## Çalıştırma

```powershell
.\venv\Scripts\python.exe src\main.py
```

Önce iki hazır örnek çalışır (biri araştırmacıya, biri matematikçiye gider),
sonra kendi sorularını yazabileceğin interaktif mod açılır. Çıkmak için `q` yaz.

## Temel Kavramlar (özet)

- **State (Durum)**: Tüm düğümler arasında gezen ortak hafıza. Burada konuşma
  geçmişini (`messages`) ve supervisor kararını (`next`) tutar.
- **Node (Düğüm)**: İş yapan fonksiyon. State'i alır, günceller, döndürür.
- **Edge (Kenar)**: Düğümler arası geçiş. **Conditional edge** (koşullu kenar)
  bir fonksiyonun çıktısına göre yönü belirler — supervisor'ın yönlendirmesi böyle çalışır.
- **Reducer**: `add_messages`, yeni mesajları listenin üstüne yazmaz, **ekler**.
- **create_react_agent**: LLM + araç listesinden hazır bir ReAct ajanı üretir.

## Sırada ne var? (denemeler)

- `src/tools.py` içine yeni bir araç ekle (örn. hava durumu) ve yeni bir uzman ajan oluştur.
- Supervisor talimatını değiştirip yönlendirme davranışını gözlemle.
- Gerçek web araması için `web_arama` aracını Tavily/DuckDuckGo ile değiştir.
